# ================================================
# Nanolang Makefile with TRUE 3-Stage Bootstrap Support
# ================================================
#
# This Makefile supports building nanolang through multiple stages:
#
# BUILD TARGETS (Component Testing):
# - Stage 1: C Reference Compiler (from C sources)
# - Stage 2: Self-Hosted Components (compiled with stage1, tested individually)  
# - Stage 3: Component Validation (test components)
#
# BOOTSTRAP TARGETS (Classic GCC-style):
# - Stage 0: C Reference Compiler (bin/nanoc from C sources)
# - Stage 1: Self-Hosted Compiler (nanoc_v06.nano compiled by stage 0)
# - Stage 2: Recompiled Compiler (nanoc_v06.nano compiled by stage 1)
# - Stage 3: Verify stage1 == stage2, auto-install nanoc_stage2 as bin/nanoc
#
# Sentinel files track build progress (.stage*.built) to avoid rebuilds.
# Use "make clean" to remove all build artifacts and start fresh.
#
# ================================================
# IMPORTANT: This Makefile requires GNU make
# ================================================
#
# On Linux/macOS: 'make' is GNU make (works as-is)
# On BSD systems (FreeBSD/OpenBSD/NetBSD): use 'gmake' instead of 'make'
#
# Install GNU make on BSD:
#   FreeBSD:  pkg install gmake
#   OpenBSD:  pkg_add gmake
#   NetBSD:   pkgin install gmake
#
# This Makefile uses GNU make features:
#   - $(shell ...) for command execution
#   - $(patsubst ...) for path transformations
#   - ifeq/ifneq conditionals
#
# If you see syntax errors, you're using BSD make. Use 'gmake' instead.
#
# ================================================

#Human: we cannot easily detect bsd make because it doesn't understand $(shell), ifeq, etc.
# The documentation at the top of this file is sufficient - BSD users will see
# clear syntax errors and can read the instructions at the top.

SHELL := /usr/bin/env bash
.SHELLFLAGS := -e -o pipefail -c

CC = cc
# Schema generation needs PyYAML. Prefer the active python3 when it provides
# it, then use the system interpreter when a version manager shadows it with
# an environment that does not. Callers may still override this explicitly.
PYTHON_WITH_YAML ?= $(shell if python3 -c 'import yaml' >/dev/null 2>&1; then command -v python3; elif [ -x /usr/bin/python3 ] && /usr/bin/python3 -c 'import yaml' >/dev/null 2>&1; then printf '%s' /usr/bin/python3; else command -v python3; fi)
# -fPIC is required on Linux: module .so files and libnano_session.so link
# COMMON_OBJECTS, and transpiler.o carries TLS that ld rejects without PIC
# (R_X86_64_TPOFF32). Darwin dylibs hid this until Ubuntu CI built examples.
CFLAGS = -Wall -Wextra -Werror -std=c99 -g -O3 -ftree-vectorize -fPIC -Isrc -D_GNU_SOURCE
# Every object records the headers it actually consumed. Pattern-specific
# flags keep dependency generation away from one-shot compile-and-link tests,
# where it would leave stray .d files beside test binaries.
DEPFLAGS ?= -MMD -MP
# Enable with: make CFLAGS="$(CFLAGS) $(VECTORIZE_FLAGS)" to inspect missed vectorizations
VECTORIZE_FLAGS = -fopt-info-vec-missed
LDFLAGS = -lm -lcrypto
# I pass effective link flags to native harnesses after my override additions.
export LDFLAGS
# I need libcrypto for cache namespace identity, including sanitizer overrides.
ifneq ($(filter command line override,$(origin LDFLAGS)),)
override LDFLAGS += -lcrypto
endif
# I use libffi for typed native calls in my interpreter, including doubles.
UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
# Homebrew chooses its libffi.pc by the running macOS release. That can name an
# older SDK than the compiler selected through DEVELOPER_DIR or SDKROOT. I use
# the active SDK's matching system-libffi headers when they are present. The
# public LIBFFI_CFLAGS override still wins unchanged.
DARWIN_SDKROOT ?= $(if $(SDKROOT),$(SDKROOT),$(shell xcrun --sdk macosx --show-sdk-path 2>/dev/null))
DARWIN_LIBFFI_INCLUDE := $(DARWIN_SDKROOT)/usr/include/ffi
DARWIN_LIBFFI_CFLAGS := $(if $(wildcard $(DARWIN_LIBFFI_INCLUDE)/ffi.h),-I'$(DARWIN_LIBFFI_INCLUDE)')
endif
LIBFFI_CFLAGS ?= $(if $(DARWIN_LIBFFI_CFLAGS),$(DARWIN_LIBFFI_CFLAGS),$(shell pkg-config --cflags libffi 2>/dev/null))
LIBFFI_LIBS ?= $(shell pkg-config --libs libffi 2>/dev/null || printf '%s' '-lffi')
override CFLAGS += $(LIBFFI_CFLAGS)
override LDFLAGS += $(LIBFFI_LIBS)

# On Linux, dlopened module shared libraries rely on host-exported runtime symbols
# (e.g. dyn_array_new). Ensure the main binaries export their symbols.
#
# `override` is deliberate: this is a platform requirement, not a preference. A
# plain `+=` is silently discarded when LDFLAGS is set on the command line, and
# that is exactly what the sanitizer and coverage jobs do -- they pass their own
# LDFLAGS and were losing -rdynamic, so every dlsym of a host symbol failed and
# the FFI tests broke in those builds only.
ifeq ($(UNAME_S),Linux)
EXPORT_DYNAMIC_LDFLAGS = -rdynamic
override LDFLAGS += $(EXPORT_DYNAMIC_LDFLAGS)
endif
ifeq ($(UNAME_S),FreeBSD)
EXPORT_DYNAMIC_LDFLAGS = -Wl,-E
override LDFLAGS += $(EXPORT_DYNAMIC_LDFLAGS)
endif
ifeq ($(UNAME_S),Darwin)
# I prefer the installed pkg-config package over Homebrew's current formula,
# whose reported prefix may name a version that has not been installed yet.
OPENSSL_PREFIX := $(shell prefix=$$(pkg-config --variable=prefix openssl 2>/dev/null) || prefix=; \
	if [ -n "$$prefix" ] && [ -f "$$prefix/include/openssl/sha.h" ]; then \
		printf '%s' "$$prefix"; \
	else \
		for formula in openssl openssl@3; do \
			prefix=$$(brew --prefix $$formula 2>/dev/null) || prefix=; \
			if [ -n "$$prefix" ] && [ -f "$$prefix/include/openssl/sha.h" ]; then \
				printf '%s' "$$prefix"; break; \
			fi; \
		done; \
	fi)
ifneq ($(OPENSSL_PREFIX),)
ifneq ($(filter command line override,$(origin CFLAGS)),)
override CFLAGS += -I$(OPENSSL_PREFIX)/include
else
CFLAGS += -I$(OPENSSL_PREFIX)/include
endif
ifneq ($(filter command line override,$(origin LDFLAGS)),)
override LDFLAGS += -L$(OPENSSL_PREFIX)/lib
else
LDFLAGS += -L$(OPENSSL_PREFIX)/lib
endif
endif
endif
# Note: -fblocks/-ldispatch/-lBlocksRuntime are only needed when compiling programs
# that use nanolang's `let mut` concurrency feature (nano_dispatch.h). They are NOT
# needed for building the compiler tools themselves.
SANITIZE_FLAGS = -fsanitize=address,undefined -fno-omit-frame-pointer
COVERAGE_FLAGS = -fprofile-arcs -ftest-coverage

SRC_DIR = src
SRC_NANO_DIR = src_nano
OBJ_DIR = obj
BIN_DIR = bin
BUILD_DIR = $(OBJ_DIR)/build_bootstrap

# Existing dependency files participate in the next make invocation. -MP gives
# deleted headers empty rules, so make reaches the compiler and reports the real
# missing include instead of failing while it reads a stale dependency file.
DEPENDENCY_FILES := $(shell find $(OBJ_DIR) -type f -name '*.d' 2>/dev/null)
-include $(DEPENDENCY_FILES)

$(OBJ_DIR)/%.o: override CFLAGS += $(DEPFLAGS)
# I retain the module FFI cache across ordinary clean: bytecode may still
# reference immutable generations here after its source build is removed.
MODULE_BUILD_CACHE ?= $(OBJ_DIR)/module_cache
export NANO_BUILD_CACHE ?= $(abspath $(MODULE_BUILD_CACHE))
COV_DIR = coverage
RUNTIME_DIR = $(SRC_DIR)/runtime
USERGUIDE_DIR = build/userguide
USERGUIDE_CHECK_TOOL_SRC = scripts/userguide_snippets_check.nano
USERGUIDE_CHECK_TOOL = $(USERGUIDE_DIR)/userguide_snippets_check

# Binaries
COMPILER = $(BIN_DIR)/nanoc
COMPILER_C = $(BIN_DIR)/nanoc_c
HYBRID_COMPILER = $(BIN_DIR)/nanoc_stage1_5
FFI_BINDGEN = $(BIN_DIR)/nanoc-ffi

# Sentinel files for 3-stage build (component testing)
SENTINEL_STAGE1 = .stage1.built
SENTINEL_STAGE2 = .stage2.built
SENTINEL_STAGE3 = .stage3.built

# Sentinel files for TRUE bootstrap
SENTINEL_BOOTSTRAP0 = .bootstrap0.built
SENTINEL_BOOTSTRAP1 = .bootstrap1.built
SENTINEL_BOOTSTRAP2 = .bootstrap2.built
SENTINEL_BOOTSTRAP3 = .bootstrap3.built

# Bootstrap binaries
NANOC_SOURCE = $(SRC_NANO_DIR)/nanoc_v06.nano
# I conservatively track compiler/runtime/library inputs, not just Nano imports.
# Directory mtimes notice source additions/removals, including old-dated files.
# Wildcards exclude hidden build caches; their payloads are not source inputs.
bootstrap_input_tree = $(if $(wildcard $(1)/.),$(1)/. $(wildcard $(addprefix $(1)/,*.nano *.c *.h *.inc *.json)) $(foreach child,$(wildcard $(1)/*),$(call bootstrap_input_tree,$(child))))
SELFHOST_SOURCES := $(sort $(foreach root,$(SRC_NANO_DIR) $(SRC_DIR) modules std stdlib,$(call bootstrap_input_tree,$(root))))
NANOC_STAGE1 = $(BIN_DIR)/nanoc_stage1
NANOC_STAGE2 = $(BIN_DIR)/nanoc_stage2
VERIFY_SCRIPT = scripts/verify_no_nanoc_c.sh
VERIFY_SMOKE_SOURCE = examples/language/nl_hello.nano

# I always require raw module equality. This option only controls native metadata.
BOOTSTRAP_DETERMINISTIC ?= 0
# TMPDIR-aware temp directory for bootstrap test artifacts
BOOTSTRAP_TMPDIR := $(or $(TMPDIR),/tmp)
COMPONENT_LOG_DIR := $(OBJ_DIR)/component-logs
BOOTSTRAP_ENV := NANO_MODULE_PATH=modules NANO_BUILD_CACHE=$(NANO_BUILD_CACHE)
# Absolute path to repo modules; passed to examples build so module resolution works from any cwd
NANO_MODULES_ABS := $(abspath $(CURDIR)/modules)
ifeq ($(BOOTSTRAP_DETERMINISTIC),1)
BOOTSTRAP_ENV += NANO_DETERMINISTIC=1
endif
BOOTSTRAP_VERBOSE ?= 0
ifeq ($(BOOTSTRAP_VERBOSE),1)
BOOTSTRAP_ENV += NANO_VERBOSE_BUILD=1
endif
BOOTSTRAP_VERBOSE_FLAG :=
ifeq ($(BOOTSTRAP_VERBOSE),1)
BOOTSTRAP_VERBOSE_FLAG := -v
endif

# Example builds default to the C reference compiler and one backend.
# Bootstrap compilers are opt-in through EXAMPLES_COMPILER_STAGE or explicit
# stage targets below.
EXAMPLES_BACKEND ?= c
EXAMPLES_COMPILER_STAGE ?= c
EXAMPLES_BIN_SUFFIX ?=
EXAMPLES_IS_NANOISA = $(filter $(EXAMPLES_BACKEND),nanoisa vm)
EXAMPLES_COMPILER_PREREQS = $(if $(EXAMPLES_IS_NANOISA),nano_virt nano_vm,$(if $(filter $(EXAMPLES_COMPILER_STAGE),stage2),bootstrap1,$(if $(filter $(EXAMPLES_COMPILER_STAGE),stage3),bootstrap3,$(COMPILER_C))))
EXAMPLES_COMPILER_PATH = $(if $(EXAMPLES_IS_NANOISA),../bin/nano_virt,$(if $(filter $(EXAMPLES_COMPILER_STAGE),stage2),../bin/nanoc_stage1,$(if $(filter $(EXAMPLES_COMPILER_STAGE),stage3),../bin/nanoc_stage2,../bin/nanoc_c)))
EXAMPLES_STAGE_SUFFIX = $(if $(EXAMPLES_IS_NANOISA),_nanoisa,$(if $(filter $(EXAMPLES_COMPILER_STAGE),stage2),_stage2,$(if $(filter $(EXAMPLES_COMPILER_STAGE),stage3),_stage3,)))
EXAMPLES_EFFECTIVE_BIN_SUFFIX = $(if $(EXAMPLES_BIN_SUFFIX),$(EXAMPLES_BIN_SUFFIX),$(EXAMPLES_STAGE_SUFFIX))

# Source files
COMMON_SOURCES = $(SRC_DIR)/lexer.c $(SRC_DIR)/parser.c $(SRC_DIR)/typechecker.c $(SRC_DIR)/transpiler.c $(SRC_DIR)/stdlib_runtime.c $(SRC_DIR)/env.c $(SRC_DIR)/builtins_registry.c $(SRC_DIR)/module.c $(SRC_DIR)/module_metadata.c $(SRC_DIR)/cJSON.c $(SRC_DIR)/toon_output.c $(SRC_DIR)/module_builder.c $(SRC_DIR)/resource_tracking.c $(SRC_DIR)/eval.c $(SRC_DIR)/eval/eval_hashmap.c $(SRC_DIR)/eval/eval_math.c $(SRC_DIR)/eval/eval_string.c $(SRC_DIR)/eval/eval_io.c $(SRC_DIR)/interpreter_ffi.c $(SRC_DIR)/json_diagnostics.c $(SRC_DIR)/reflection.c $(SRC_DIR)/nanocore_subset.c $(SRC_DIR)/nanocore_export.c $(SRC_DIR)/emit_typed_ast.c $(SRC_DIR)/type_infer.c $(SRC_DIR)/effects.c $(SRC_DIR)/fold_constants.c $(SRC_DIR)/dce_pass.c $(SRC_DIR)/par_let_pass.c $(SRC_DIR)/ptx_backend.c $(SRC_DIR)/opencl_backend.c $(SRC_DIR)/tco_pass.c $(SRC_DIR)/cps_pass.c $(SRC_DIR)/coroutine.c $(SRC_DIR)/pgo_pass.c $(SRC_DIR)/c_backend.c $(SRC_DIR)/bench.c $(SRC_DIR)/bench_native.c $(SRC_DIR)/riscv_backend.c $(SRC_DIR)/dwarf_info.c $(SRC_DIR)/docgen_md.c $(SRC_DIR)/docgen.c $(SRC_DIR)/fmt.c $(SRC_DIR)/channel.c $(SRC_DIR)/bcp47.c $(SRC_DIR)/locale.c $(SRC_DIR)/utf8.c $(SRC_DIR)/diag_id.c $(SRC_DIR)/catalog.c $(SRC_DIR)/tracing.c $(SRC_DIR)/eval/carrier_heap.c $(SRC_DIR)/eval/carrier_values.c $(SRC_DIR)/eval/carrier_runtime.c
COMMON_SOURCES += $(SRC_DIR)/checked_borrow_facts.c $(SRC_DIR)/resource_flow.c $(SRC_DIR)/nominal_types.c $(SRC_DIR)/service_namespace.c $(SRC_DIR)/service_bodies.c $(SRC_DIR)/service_ownership.c
COMPILER_INPUT_OBJECTS = $(OBJ_DIR)/nanoisa/websocket_flow.o $(OBJ_DIR)/nanoisa/websocket_codec.o $(OBJ_DIR)/nanoisa/service_websocket_nominal.o $(OBJ_DIR)/nanoisa/service_websocket_nominal_plan.o $(OBJ_DIR)/nsi_websocket_binding.o $(OBJ_DIR)/nsi_websocket_plan.o $(OBJ_DIR)/nanoisa/service_multi_nominal.o $(OBJ_DIR)/nanoisa/service_multi_nominal_plan.o $(OBJ_DIR)/nanoisa/service_socket_nominal.o $(OBJ_DIR)/nanoisa/service_socket_nominal_plan.o $(OBJ_DIR)/nsi_socket_binding.o $(OBJ_DIR)/nsi_socket_plan.o $(OBJ_DIR)/nanoisa/file_source_snapshot.o $(OBJ_DIR)/nanoisa/file_source_plan.o $(OBJ_DIR)/nanoisa/file_source_catalog.o $(OBJ_DIR)/nsi_file_binding.o $(OBJ_DIR)/nsi.o $(OBJ_DIR)/nsi_file_plan.o
COMPILER_INPUT_ARCHIVE = lib/libnano_compiler_inputs.a
COMMON_OBJECTS = $(patsubst $(SRC_DIR)/%.c,$(OBJ_DIR)/%.o,$(COMMON_SOURCES)) $(COMPILER_INPUT_ARCHIVE)
RUNTIME_SOURCES = $(RUNTIME_DIR)/list_int.c $(RUNTIME_DIR)/list_bool.c $(RUNTIME_DIR)/list_string.c \
	$(RUNTIME_DIR)/list_LexerToken.c $(RUNTIME_DIR)/list_token.c \
	$(RUNTIME_DIR)/list_CompilerDiagnostic.c $(RUNTIME_DIR)/list_CompilerSourceLocation.c \
	$(RUNTIME_DIR)/list_ASTNumber.c $(RUNTIME_DIR)/list_ASTFloat.c \
	$(RUNTIME_DIR)/list_ASTString.c $(RUNTIME_DIR)/list_ASTBool.c \
	$(RUNTIME_DIR)/list_ASTIdentifier.c \
	$(RUNTIME_DIR)/list_ASTBinaryOp.c $(RUNTIME_DIR)/list_ASTCall.c \
	$(RUNTIME_DIR)/list_ASTModuleQualifiedCall.c \
	$(RUNTIME_DIR)/list_ASTArrayLiteral.c $(RUNTIME_DIR)/list_ASTLet.c \
	$(RUNTIME_DIR)/list_ASTSet.c $(RUNTIME_DIR)/list_ASTStmtRef.c \
	$(RUNTIME_DIR)/list_ASTIf.c $(RUNTIME_DIR)/list_ASTWhile.c \
	$(RUNTIME_DIR)/list_ASTFor.c $(RUNTIME_DIR)/list_ASTReturn.c \
	$(RUNTIME_DIR)/list_ASTBlock.c $(RUNTIME_DIR)/list_ASTUnsafeBlock.c \
	$(RUNTIME_DIR)/list_ASTPrint.c $(RUNTIME_DIR)/list_ASTAssert.c \
	$(RUNTIME_DIR)/list_ASTFunction.c $(RUNTIME_DIR)/list_ASTShadow.c \
	$(RUNTIME_DIR)/list_ASTStruct.c $(RUNTIME_DIR)/list_ASTStructLiteral.c \
	$(RUNTIME_DIR)/list_ASTFieldAccess.c $(RUNTIME_DIR)/list_ASTEnum.c \
	$(RUNTIME_DIR)/list_ASTUnion.c $(RUNTIME_DIR)/list_ASTUnionConstruct.c \
	$(RUNTIME_DIR)/list_ASTMatch.c $(RUNTIME_DIR)/list_ASTImport.c \
	$(RUNTIME_DIR)/list_ASTOpaqueType.c $(RUNTIME_DIR)/list_ASTServiceDecl.c $(RUNTIME_DIR)/list_ASTTupleLiteral.c \
	$(RUNTIME_DIR)/list_ASTTupleIndex.c \
	$(RUNTIME_DIR)/token_helpers.c $(RUNTIME_DIR)/gc.c $(RUNTIME_DIR)/effect_runtime.c $(RUNTIME_DIR)/dyn_array.c \
	$(RUNTIME_DIR)/gc_struct.c $(RUNTIME_DIR)/nl_string.c $(RUNTIME_DIR)/ffi_loader.c \
	$(RUNTIME_DIR)/module_build_dir.c \
	$(RUNTIME_DIR)/cli.c $(RUNTIME_DIR)/regex.c
RUNTIME_OBJECTS = $(patsubst $(RUNTIME_DIR)/%.c,$(OBJ_DIR)/runtime/%.o,$(RUNTIME_SOURCES))
COMPILER_OBJECTS = $(filter-out $(COMPILER_INPUT_ARCHIVE),$(sort $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(OBJ_DIR)/main.o $(NANOVIRT_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS))) $(COMPILER_INPUT_ARCHIVE)
INTERPRETER = $(BIN_DIR)/nano
INTERPRETER_OBJECTS = $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(OBJ_DIR)/nano_main.o $(OBJ_DIR)/proptest.o

# Self-hosted components
SELFHOST_COMPONENTS = \
	parser \
	typecheck \
	nanoisa_emitter

# Header dependencies
SCHEMA_JSON = schema/compiler_schema.json
SCHEMA_OUTPUTS = $(SRC_NANO_DIR)/generated/compiler_schema.nano $(SRC_NANO_DIR)/generated/compiler_ast.nano $(SRC_DIR)/generated/compiler_schema.h src/nanoisa/generated_schema.h
SCHEMA_STAMP = $(BUILD_DIR)/schema.stamp

HEADERS = $(SRC_DIR)/nanolang.h $(SRC_DIR)/generated/compiler_schema.h $(SRC_DIR)/builtins_registry.h $(RUNTIME_DIR)/list_int.h $(RUNTIME_DIR)/list_string.h $(RUNTIME_DIR)/list_LexerToken.h $(RUNTIME_DIR)/token_helpers.h $(RUNTIME_DIR)/gc.h $(RUNTIME_DIR)/dyn_array.h $(RUNTIME_DIR)/gc_struct.h $(RUNTIME_DIR)/nl_string.h $(RUNTIME_DIR)/ffi_loader.h $(RUNTIME_DIR)/module_build_dir.h $(SRC_DIR)/module_builder.h $(SRC_DIR)/bcp47.h $(SRC_DIR)/locale.h $(SRC_DIR)/utf8.h $(SRC_DIR)/diag_id.h
HEADERS += $(RUNTIME_DIR)/native_array_abi.h $(SRC_DIR)/native_local_names.h

.PHONY: schema schema-check
schema: $(SCHEMA_STAMP)

schema-check:
	@$(TIMEOUT_CMD) ./scripts/check_compiler_schema.sh
	@$(TIMEOUT_CMD) $(PYTHON_WITH_YAML) scripts/gen_nanoisa_schema.py --check
	@$(TIMEOUT_CMD) $(PYTHON_WITH_YAML) -m unittest tests.test_nanoisa_schema

# Schema generation: Use NanoLang if compiler exists, fallback to Python for bootstrap
bin/gen_compiler_schema: scripts/gen_compiler_schema.nano
	@if [ -f ./bin/nanoc ]; then \
		echo "[schema] Compiling schema generator (NanoLang)..."; \
		$(TIMEOUT_CMD) ./bin/nanoc scripts/gen_compiler_schema.nano -o bin/gen_compiler_schema; \
	else \
		echo "[schema] Compiler not built yet, will use Python for bootstrap"; \
		touch bin/gen_compiler_schema; \
	fi

$(SCHEMA_STAMP): $(SCHEMA_JSON) scripts/gen_compiler_schema.py scripts/gen_compiler_schema.nano | $(BUILD_DIR)
	@echo "[schema] Generating compiler schema artifacts..."
	@if [ -f ./bin/gen_compiler_schema ] && [ -x ./bin/gen_compiler_schema ]; then \
		echo "[schema] Using NanoLang version..."; \
		./bin/gen_compiler_schema; \
	else \
		echo "[schema] Using Python version (bootstrap)..."; \
		$(TIMEOUT_CMD) python3 scripts/gen_compiler_schema.py; \
	fi
	@touch $(SCHEMA_STAMP)

src/nanoisa/generated_schema.h: spec/nanoisa.yaml scripts/gen_nanoisa_schema.py
	@$(PYTHON_WITH_YAML) scripts/gen_nanoisa_schema.py

src/nanovm/ffi_dispatch_generated.h: scripts/gen_ffi_dispatch.py
	@python3 scripts/gen_ffi_dispatch.py

.PHONY: ffi-dispatch-check
ffi-dispatch-check:
	@$(TIMEOUT_CMD) python3 scripts/gen_ffi_dispatch.py --check

# Ensure generated schema headers are created before compilation
$(SRC_DIR)/generated/compiler_schema.h: $(SCHEMA_STAMP)

# ================================================
# Module Index Generation
# ================================================
# Build C tool for generating module index
GENERATE_MODULE_INDEX = bin/generate_module_index
MODULE_INDEX = modules/index.json
MODULE_MANIFESTS := $(shell find modules -name module.manifest.json 2>/dev/null)
$(GENERATE_MODULE_INDEX): tools/generate_module_index.c modules/std/fs.c src/cJSON.c src/runtime/dyn_array.c src/runtime/gc.c src/runtime/gc_struct.c
	@echo "[tool] Building module index generator (C)..."
	@mkdir -p bin
	@$(CC) $(CFLAGS) -Isrc -Isrc/runtime -Imodules/std \
		tools/generate_module_index.c \
		modules/std/fs.c \
		src/cJSON.c \
		src/runtime/dyn_array.c \
		src/runtime/gc.c \
		src/runtime/gc_struct.c \
		-o $(GENERATE_MODULE_INDEX)

modules-index: $(MODULE_INDEX)

$(MODULE_INDEX): $(GENERATE_MODULE_INDEX) $(MODULE_MANIFESTS)
	@echo "[modules] Generating module index from manifests..."
	@./$(GENERATE_MODULE_INDEX)

# Validate module dependencies (always run, don't cache)
modules: $(MODULE_INDEX)
	@./scripts/validate-modules.sh

# Install all missing module dependencies (requires sudo)
install-deps:
	@./scripts/install-deps.sh

# ================================================
# Package Manager
# ================================================

.PHONY: pkg-install pkg-publish pkg-update pkg-init pkg-list

pkg-install:
	@./scripts/nano-pkg.sh install

pkg-publish:
	@./scripts/nano-pkg.sh publish

pkg-update:
	@./scripts/nano-pkg.sh update

pkg-init:
	@./scripts/nano-pkg.sh init

pkg-list:
	@./scripts/nano-pkg.sh list

# Hybrid compiler objects
HYBRID_OBJECTS = $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(OBJ_DIR)/lexer_bridge.o $(OBJ_DIR)/lexer_nano.o $(OBJ_DIR)/main_stage1_5.o

PREFIX ?= $(HOME)/.local

# ================================================
# Main Targets
# ================================================

.DEFAULT_GOAL := build


# Build: 3-stage bootstrap (uses sentinels to skip completed stages)
build: schema modules-index $(SENTINEL_STAGE3) $(INTERPRETER) $(REPL_BINARY) $(BIN_DIR)/nano-resolver
	@echo ""
	@echo "=========================================="
	@echo "✅ Build Complete (3-Stage Bootstrap)"
	@echo "=========================================="
	@$(MAKE) status
	@echo ""

# Alias for build
all: build

# Build NanoISA virtual machine backend (nano_virt compiler, nano_vm executor, co-process, daemon)
vm: nano_virt nano_vm nano_cop nano_vmd nanoisa_dump nvm2c
	@echo ""
	@echo "✅ VM backend built: bin/nano_virt bin/nano_vm bin/nano_cop bin/nano_vmd bin/nanoisa bin/nvm2c"

# ================================================
# Test Targets (Meta-Rule Pattern for Stage-Specific Testing)
# ================================================
# In a fully self-bootstrapping system, tests should use the most evolved
# compiler by default. These targets allow testing at specific bootstrap stages:
#
# - test: Uses best available (nanoc_stage2 if bootstrapped, else nanoc_c)
# - test-stage1: Forces C reference compiler only
# - test-stage2: Forces nanoc_stage1 (first self-compilation)
# - test-bootstrap: Forces full bootstrap + nanoc_stage2
# ================================================

# ================================================
# NanoISA - Virtual Machine ISA, Assembler, and Disassembler
# ================================================

NANOISA_DIR = $(SRC_DIR)/nanoisa
NANOISA_MODULE_DIR = modules/nanoisa
NANOISA_SOURCES = $(NANOISA_DIR)/file_flow.c $(NANOISA_DIR)/service_file_nominal.c $(NANOISA_DIR)/service_file_nominal_plan.c $(NANOISA_DIR)/service_bindings.c $(NANOISA_DIR)/service_bindings_module.c $(NANOISA_DIR)/mixed_float_proof.c $(NANOISA_DIR)/managed_array_shapes.c $(NANOISA_DIR)/local_bindings.c $(NANOISA_DIR)/affine_bytecode.c $(NANOISA_DIR)/affine_state.c $(NANOISA_DIR)/ownership_contracts.c $(NANOISA_DIR)/retained_layouts.c $(NANOISA_DIR)/reference_places.c $(NANOISA_DIR)/passive.c $(NANOISA_DIR)/isa.c $(NANOISA_DIR)/verifier_types.c $(NANOISA_DIR)/nvm_format.c $(NANOISA_DIR)/nvm_format_v2.c $(NANOISA_DIR)/nvm_v2_cursor.c $(NANOISA_DIR)/nvm_v2_constants.c $(NANOISA_DIR)/nvm_v2_signatures.c $(NANOISA_DIR)/nvm_v2_layouts.c $(NANOISA_DIR)/nvm_v2_functions.c $(NANOISA_DIR)/nvm_v2_imports.c $(NANOISA_DIR)/nvm_v2_module.c $(NANOISA_DIR)/nvm_v2_convert.c \
	$(NANOISA_DIR)/assembler.c $(NANOISA_DIR)/disassembler.c \
	$(NANOISA_DIR)/verifier.c $(NANOISA_DIR)/nvm2c.c $(NANOISA_DIR)/nvm2c_shape.c $(NANOISA_DIR)/nvm2c_callables.c \
	$(NANOISA_DIR)/frontend.c
VM_DECODE_OBJECT = $(OBJ_DIR)/nanovm/vm_decode.o
VM_DISPATCH_OBJECT = $(OBJ_DIR)/nanovm/vm_dispatch.o
NANOISA_FACADE_OBJECT = $(OBJ_DIR)/nanoisa/nanoisa_facade.o
NANOISA_OBJECTS = $(patsubst $(NANOISA_DIR)/%.c,$(OBJ_DIR)/nanoisa/%.o,$(NANOISA_SOURCES)) \
	$(NANOISA_FACADE_OBJECT) $(VM_DECODE_OBJECT) $(VM_DISPATCH_OBJECT) $(COMPILER_INPUT_ARCHIVE)
NANOISA_UTF8 = $(OBJ_DIR)/utf8.o

# I link exactly one explicit File runtime owner; generic consumers still refuse.
FILE_PUBLIC_LIBRARY = lib/libnano_file_runtime.a
SERVICE_DRIVER_OBJECTS = $(OBJ_DIR)/service_driver.o $(OBJ_DIR)/service_lowering.o $(OBJ_DIR)/runtime/service_product.o $(OBJ_DIR)/runtime/service_shadows.o
COMPILER_OBJECTS += $(SERVICE_DRIVER_OBJECTS) $(FILE_PUBLIC_LIBRARY) lib/libnano_socket_runtime.a lib/libnano_services_runtime.a lib/libnano_websocket_runtime.a
$(SERVICE_DRIVER_OBJECTS): src/runtime/service_policy.h src/service_driver.h src/service_lowering.h src/runtime/service_product.h src/runtime/service_shadows.h
FILE_PUBLIC_QUERY_STEMS = nanoisa/affine_bytecode nanoisa/affine_state nanoisa/file_flow nanoisa/socket_flow nanoisa/services_flow nanoisa/services_nominal nanoisa/isa \
	nanoisa/managed_array_shapes nanoisa/mixed_float_proof nanoisa/nvm_format \
	nanoisa/nvm_format_v2 nanoisa/nvm_v2_constants nanoisa/nvm_v2_convert \
	nanoisa/nvm_v2_cursor nanoisa/nvm_v2_functions nanoisa/nvm_v2_imports \
	nanoisa/nvm_v2_layouts nanoisa/nvm_v2_module nanoisa/nvm_v2_signatures \
	nanoisa/ownership_contracts nanoisa/passive nanoisa/reference_places \
	nanoisa/retained_layouts nanoisa/service_bindings nanoisa/service_bindings_module \
	nanoisa/service_file_nominal nanoisa/service_file_nominal_plan \
	nanoisa/service_multi_nominal nanoisa/service_multi_nominal_plan nanoisa/service_socket_nominal nanoisa/service_socket_nominal_plan nsi_socket_plan nsi_websocket_plan \
	nanoisa/verifier nanoisa/verifier_types nanovm/vm_decode nsi_file_plan
FILE_PUBLIC_OBJECTS = $(addprefix $(OBJ_DIR)/,$(addsuffix .o,$(FILE_PUBLIC_QUERY_STEMS))) \
	$(OBJ_DIR)/nanoisa/file_host_grant.o $(OBJ_DIR)/nanoisa/file_runtime_public.o \
	$(OBJ_DIR)/nanoisa/file_public_native.o $(OBJ_DIR)/nanovm/file_public_vm.o \
	$(OBJ_DIR)/nanoisa/file_cyclic_public_native.o $(OBJ_DIR)/nanovm/file_cyclic_public_vm.o \
	$(OBJ_DIR)/nanoisa/file_cyclic_public_abi.o \
	$(OBJ_DIR)/nanoisa/file_indirect_public_native.o $(OBJ_DIR)/nanovm/file_indirect_public_vm.o \
	$(OBJ_DIR)/nanoisa/file_indirect_public_abi.o \
	$(OBJ_DIR)/nsi_cap.o $(OBJ_DIR)/nsi_file.o $(OBJ_DIR)/nsi_file_values.o
FILE_PUBLIC_HEADERS = nanoisa/file_indirect_public.h nanoisa/file_indirect_public_internal.h \
	nanoisa/file_indirect_report.h nanoisa/file_indirect_native_public.h nanoisa/file_indirect_native_abi.h \
	nanoisa/file_indirect_runtime.h nanoisa/file_indirect_hosted.h nanoisa/file_indirect_flow.h nanoisa/file_indirect_targets.h \
	nanoisa/file_public.h nanoisa/file_public_internal.h \
	nanoisa/file_cyclic_public.h nanoisa/file_cyclic_report.h nanoisa/file_cyclic_public_internal.h \
	nanoisa/file_cyclic_native_public.h nanoisa/file_cyclic_native_abi.h \
	nanoisa/file_cyclic_runtime.h nanoisa/file_cyclic_hosted.h nanoisa/file_cyclic.h \
	nanoisa/file_native_public.h nanoisa/file_native_abi.h \
	nanoisa/file_host_grant.h nanoisa/file_host_grant_internal.h \
	nanoisa/file_body.h nanoisa/file_code.h nanoisa/file_flow.h nanoisa/file_hosted.h \
	nanoisa/file_runtime.h nanoisa/file_runtime_frames.h nanoisa/generated_schema.h \
	nanoisa/isa.h nanoisa/nvm_format.h nanoisa/nvm_format_v2.h nanoisa/nvm_v2_sections.h \
	nanoisa/service_bindings.h nanoisa/service_file_nominal.h \
	nsi_cap.h nsi_file.h nsi_file_values.h
FILE_CLI_OBJECT = $(OBJ_DIR)/nanoisa/file_cli.o
.PHONY: file-public-runtime
file-public-runtime: $(FILE_PUBLIC_LIBRARY) $(addprefix $(SRC_DIR)/,$(FILE_PUBLIC_HEADERS))
$(FILE_PUBLIC_OBJECTS): $(addprefix $(SRC_DIR)/,$(FILE_PUBLIC_HEADERS))
$(FILE_PUBLIC_LIBRARY): $(FILE_PUBLIC_OBJECTS) Makefile.gnu
	@mkdir -p "$(@D)"
	@set -e; file_archive_dir=$$(mktemp -d "$(@D)/.file-runtime.XXXXXX"); \
	trap 'rm -rf "$$file_archive_dir"' EXIT; \
	$(AR) rcs "$$file_archive_dir/runtime.a" $(FILE_PUBLIC_OBJECTS); \
	mv "$$file_archive_dir/runtime.a" "$@"
$(OBJ_DIR)/nanoisa/file_runtime_public.o: $(NANOISA_DIR)/file_runtime.c $(NANOISA_DIR)/file_runtime_frames.inc $(NANOISA_DIR)/file_native_abi.h | $(OBJ_DIR)/nanoisa
	$(CC) $(CPPFLAGS) $(CFLAGS) -DNVM_FILE_PUBLIC_ENGINE -c $(NANOISA_DIR)/file_runtime.c -o $@
# I keep private cyclic entrypoints macro-only; public selection is explicit.
FILE_CYCLIC_DISPATCH_HEADERS = $(NANOISA_DIR)/file_cyclic_report.h $(NANOISA_DIR)/file_cyclic_native_abi.h $(NANOISA_DIR)/file_cyclic_dispatch.inc $(NANOISA_DIR)/file_cyclic_runtime.h $(NANOISA_DIR)/file_cyclic_hosted.h $(NANOISA_DIR)/file_cyclic.h $(NANOISA_DIR)/file_runtime_frames.h
FILE_CYCLIC_PRIVATE_PROVIDERS = $(addprefix $(OBJ_DIR)/,$(addsuffix .o,$(FILE_PUBLIC_QUERY_STEMS))) $(OBJ_DIR)/nanoisa/file_runtime.o $(OBJ_DIR)/nsi_cap.o $(OBJ_DIR)/nsi_file.o $(OBJ_DIR)/nsi_file_values.o
# ELF archive scanning requires consumers before their static providers. File
# runners deduplicate inputs, so a repeated archive cannot supply a late scan.
FILE_RUNTIME_TEST_INPUTS = $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
FILE_RUNTIME_TEST_OBJECTS = $(filter-out %.a,$(FILE_RUNTIME_TEST_INPUTS)) $(filter %.a,$(FILE_RUNTIME_TEST_INPUTS))
FILE_CYCLIC_VM_OBJECT = $(OBJ_DIR)/nanovm/file_vm_cyclic_private.o
FILE_CYCLIC_NATIVE_OBJECT = $(OBJ_DIR)/nanoisa/nvm2c_file_cyclic_private.o
$(FILE_CYCLIC_VM_OBJECT): $(SRC_DIR)/nanovm/file_vm_cyclic_private.c $(SRC_DIR)/nanovm/file_vm_cyclic_private.h $(SRC_DIR)/nanovm/file_vm_cyclic_engine.inc $(FILE_CYCLIC_DISPATCH_HEADERS) | $(OBJ_DIR)/nanovm
	$(CC) $(CPPFLAGS) $(CFLAGS) -DNVM_FILE_CYCLIC_VM_PRIVATE -std=c11 -c $(SRC_DIR)/nanovm/file_vm_cyclic_private.c -o $@
$(FILE_CYCLIC_NATIVE_OBJECT): $(NANOISA_DIR)/nvm2c_file_cyclic_private.c $(NANOISA_DIR)/nvm2c_file_cyclic_private.h $(NANOISA_DIR)/file_cyclic_native_emit.inc $(FILE_CYCLIC_DISPATCH_HEADERS) | $(OBJ_DIR)/nanoisa
	$(CC) $(CPPFLAGS) $(CFLAGS) -DNVM_FILE_CYCLIC_NATIVE_PRIVATE -std=c11 -c $(NANOISA_DIR)/nvm2c_file_cyclic_private.c -o $@
$(OBJ_DIR)/nanovm/file_cyclic_public_vm.o: $(SRC_DIR)/nanovm/file_vm_cyclic_engine.inc $(FILE_CYCLIC_DISPATCH_HEADERS)
$(OBJ_DIR)/nanoisa/file_cyclic_public_native.o: $(NANOISA_DIR)/file_cyclic_native_emit.inc $(FILE_CYCLIC_DISPATCH_HEADERS)
# I rebuild both carrier owners for cyclic implementation changes.
$(OBJ_DIR)/nanoisa/file_runtime.o $(OBJ_DIR)/nanoisa/file_runtime_public.o: $(NANOISA_DIR)/file_cyclic_report.h $(NANOISA_DIR)/file_cyclic_runtime.h $(NANOISA_DIR)/file_cyclic_runtime_facts.inc $(NANOISA_DIR)/file_cyclic_runtime.inc $(NANOISA_DIR)/file_cyclic_hosted.h $(NANOISA_DIR)/file_cyclic.h $(NANOISA_DIR)/file_runtime_frames.inc $(SRC_DIR)/nsi_file_values_internal.h
$(OBJ_DIR)/nanoisa/file_runtime.o $(OBJ_DIR)/nanoisa/file_runtime_public.o: $(NANOISA_DIR)/file_indirect_runtime.h $(NANOISA_DIR)/file_indirect_runtime.inc $(NANOISA_DIR)/file_indirect_runtime_create.inc $(NANOISA_DIR)/file_indirect_hosted.h
$(OBJ_DIR)/nsi_file_values.o: $(SRC_DIR)/nsi_file_values_internal.h
$(OBJ_DIR)/nanovm/file_public_vm.o: $(SRC_DIR)/nanovm/file_vm_engine.inc $(NANOISA_DIR)/file_public_internal.h
$(OBJ_DIR)/nanoisa/file_public_native.o: $(NANOISA_DIR)/file_native_emit.inc $(NANOISA_DIR)/file_native_public.h
$(OBJ_DIR)/nanoisa/file_cli.o: $(NANOISA_DIR)/file_cli.h $(NANOISA_DIR)/file_hosted.h
$(OBJ_DIR)/nanoisa/nvm2c_main.o $(OBJ_DIR)/nanovm/main.o: $(NANOISA_DIR)/file_public.h $(NANOISA_DIR)/file_cyclic_public.h $(NANOISA_DIR)/file_cyclic_report.h $(NANOISA_DIR)/file_cli.h

# My retained service ABI and immutable catalog participate in incremental builds.
$(NANOISA_OBJECTS): $(NANOISA_DIR)/file_hosted.h $(NANOISA_DIR)/file_hosted.inc $(NANOISA_DIR)/file_body.h $(NANOISA_DIR)/file_body.inc $(NANOISA_DIR)/file_code.h $(NANOISA_DIR)/file_code.inc $(NANOISA_DIR)/file_flow.h $(NANOISA_DIR)/service_file_nominal.h $(NANOISA_DIR)/service_bindings_module.h $(NANOISA_DIR)/service_bindings.h $(NANOISA_DIR)/nvm_v2_sections.h $(NANOISA_DIR)/nvm_format_v2.h $(SRC_DIR)/nsi_file_plan.h $(SRC_DIR)/nsi_file_catalog.h
$(OBJ_DIR)/nanoisa/file_flow.o: $(NANOISA_DIR)/file_cyclic.h $(NANOISA_DIR)/file_cyclic.inc $(NANOISA_DIR)/file_cyclic_hosted.h $(NANOISA_DIR)/file_cyclic_hosted.inc
$(OBJ_DIR)/nsi_file_plan.o: $(SRC_DIR)/nsi.h $(SRC_DIR)/nsi_cap.h

$(OBJ_DIR)/nanoisa/%.o: $(NANOISA_DIR)/%.c $(NANOISA_DIR)/isa.h $(NANOISA_DIR)/nvm_format.h | $(OBJ_DIR)/nanoisa
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -c $< -o $@

$(OBJ_DIR)/eval.o: src/runtime/binary64_parse.h $(NANOISA_DIR)/binary64_parse.h
$(OBJ_DIR)/parser.o $(OBJ_DIR)/c_backend.o $(OBJ_DIR)/eval.o $(OBJ_DIR)/eval_clock_test.o: src/string_literal_decode.h
$(OBJ_DIR)/c_backend.o: src/binary64_format.h src/c_backend_values.inc
$(OBJ_DIR)/nanovm/vm.o: $(NANOISA_DIR)/binary64_parse.h
$(OBJ_DIR)/nanoisa/nvm2c.o: src/binary64_arithmetic_source.h $(NANOISA_DIR)/binary64_parse_source.h $(NANOISA_DIR)/nvm2c_owned.h $(NANOISA_DIR)/managed_native_source.h $(NANOISA_DIR)/nvm2c_map_private.h $(NANOISA_DIR)/nvm2c_map_private.inc

$(NANOISA_DIR)/managed_native_source.h: scripts/embed_managed_native.py $(NANOISA_DIR)/managed_strings.h $(NANOISA_DIR)/binary64_parse.h $(NANOISA_DIR)/managed_strings.c
	python3 scripts/embed_managed_native.py

$(NANOISA_FACADE_OBJECT): $(NANOISA_MODULE_DIR)/nanoisa.c $(NANOISA_MODULE_DIR)/nanoisa.h \
		$(NANOISA_DIR)/assembler.h $(NANOISA_DIR)/disassembler.h $(NANOISA_DIR)/record_map_admission.h $(NANOISA_DIR)/record_map_publication.h | $(OBJ_DIR)/nanoisa
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -I$(NANOISA_MODULE_DIR) -c $< -o $@

$(OBJ_DIR)/nanoisa:
	mkdir -p $(OBJ_DIR)/nanoisa

.PHONY: test-nanoisa
test-nanoisa: schema-check $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	@echo "Running NanoISA tests..."
	@$(CC) $(CFLAGS) -I$(NANOISA_DIR) -I$(NANOISA_MODULE_DIR) -o tests/nanoisa/test_nanoisa \
		tests/nanoisa/test_nanoisa.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS)
	@./tests/nanoisa/test_nanoisa
	@rm -f tests/nanoisa/test_nanoisa

.PHONY: test-assembler-subnormal test-owned-float-reconstruction
test-assembler-subnormal: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -I$(NANOISA_MODULE_DIR) -o $(OBJ_DIR)/test_assembler_subnormal tests/nanoisa/test_assembler_subnormal.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS)
	$(OBJ_DIR)/test_assembler_subnormal

test-nanoisa: test-assembler-subnormal

test-owned-float-reconstruction: nvm2hl nano_virt nano_vm nanoisa_dump nvm2c
	python3 -m unittest -v tests.test_owned_float_reconstruction

test-units: test-owned-float-reconstruction

.PHONY: test-nvm2c
.PHONY: test-verifier-cleanup
test-verifier-cleanup: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_verifier_cleanup tests/nanoisa/test_verifier_cleanup.c $(filter-out $(OBJ_DIR)/nanoisa/verifier.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8) $(LDFLAGS)
	@./obj/test_verifier_cleanup

test-verifier: test-verifier-cleanup

.PHONY: test-nvm2c-sanitizers
test-nvm2c-sanitizers:
	@python3 scripts/run_nvm2c_sanitizers.py --make "$(MAKE)" --cc "$(CC)"

# I provide the native host ABI required by artifact-backed array operations.
# A relocatable object retains exports even when only a dlopened module uses them.
AOT_RUNTIME_OBJECTS = $(OBJ_DIR)/runtime/dyn_array.o $(OBJ_DIR)/runtime/gc.o $(OBJ_DIR)/runtime/gc_struct.o $(OBJ_DIR)/runtime/regex.o $(OBJ_DIR)/utf8.o
.PHONY: nvm2c-runtime
nvm2c-runtime: $(BIN_DIR)/nano_aot_runtime.o

.PHONY: check-process-capture-source
check-process-capture-source:
	@python3 scripts/embed_process_capture.py --check

nvm2c: check-process-capture-source
check-fast: check-process-capture-source
$(BIN_DIR)/nano_aot_runtime.o: $(AOT_RUNTIME_OBJECTS) Makefile.gnu | $(BIN_DIR)
	$(CC) -r -nostdlib -o $@ $(AOT_RUNTIME_OBJECTS)

test-compiler-phases: $(COMPILER_C) nano_virt nano_vm nvm2c
	@python3 -m unittest tests.test_compiler_phases
.PHONY: test-compiler-phases

.PHONY: test-bootstrap-components
test-bootstrap-components: nano_virt nano_vm nvm2c nvm2c-runtime
	@python3 -m unittest tests.test_bootstrap_components

.PHONY: test-one-ir-compiler
test-one-ir-compiler: $(COMPILER_C) nano_virt nvm2c nanoisa_dump nano_vm nvm2c-runtime
	@python3 -m unittest tests.test_one_ir_compiler tests.test_native_root_scaling tests.test_native_collection_debt tests.test_native_map_byte_debt tests.test_native_string_retention tests.test_native_host_strings tests.test_native_aggregate_retention tests.test_native_record_growth tests.test_native_record_locals tests.test_native_map_lifetimes tests.test_native_map_globals tests.test_native_record_array_globals tests.test_native_string_joins tests.test_nanovm_guest_args tests.test_field_metadata_lookup tests.test_native_callables tests.test_native_closures tests.test_native_closure_arrays tests.test_selfhost_capture_scope tests.test_native_record_array_tagged_fields

.PHONY: test-field-metadata-lookup
test-field-metadata-lookup: nano_virt nano_vm nvm2c nvm2c-runtime
	@python3 -m unittest -v tests.test_field_metadata_lookup

test-quick: test-field-metadata-lookup

# I keep my existing scaling corpus and deadlines intact beside insertion controls.
.PHONY: test-native-root-insertion
test-native-root-insertion: $(BIN_DIR)/nanoisa nvm2c
	@python3 -m unittest -v tests.test_native_root_scaling tests.test_native_root_insertion

test-quick: test-native-root-insertion

.PHONY: test-native-callables
test-native-callables: nvm2c nanoisa_dump nano_vm
	@python3 -m unittest -v tests.test_native_callables tests.test_native_closures tests.test_native_closure_arrays

.PHONY: test-native-callable-arrays
test-native-callable-arrays: $(COMPILER_C)
	@NANO_CONTEXTUAL_NATIVE_COMPILER="$(CURDIR)/$(COMPILER_C)" python3 -m unittest tests.test_native_callable_arrays tests.test_native_callable_operations tests.test_generic_array_callbacks

test-one-ir-compiler: test-native-callable-arrays

.PHONY: test-callable-union-storage
test-callable-union-storage: $(COMPILER_C) nano_virt nano_vm $(BIN_DIR)/nanoisa nvm2c nvm2c-runtime
	@python3 -m unittest tests.test_callable_union_storage

test-one-ir-compiler: test-callable-union-storage

.PHONY: test-native-dead-callable-paths
test-native-dead-callable-paths: nano_virt nvm2c nanoisa_dump nano_vm
	@CC="$(CC)" python3 -m unittest tests.test_native_dead_callable_paths

test-nvm2c: test-native-dead-callable-paths test-native-functional-callbacks test-native-list-record-fields

.PHONY: test-native-list-record-fields
test-native-list-record-fields: nvm2c nanoisa_dump nano_vm
	@python3 -m unittest tests.test_native_list_record_fields

.PHONY: test-native-functional-callbacks
test-native-functional-callbacks: nano_virt nvm2c nanoisa_dump nano_vm
	@python3 -m unittest tests.test_native_functional_callbacks

.PHONY: test-native-product-pipeline
test-native-product-pipeline: nano_virt nano_vm nvm2c nvm2c-runtime
	@python3 -m unittest -v tests.test_native_product_pipeline

.PHONY: test-native-peg
test-native-peg: nano_virt nano_vm $(BIN_DIR)/nanoisa nvm2c nvm2c-runtime
	@python3 -m unittest -v tests.test_native_peg

test-units: test-native-peg

.PHONY: test-native-process-artifacts
test-native-process-artifacts: nano_virt nano_vm $(BIN_DIR)/nanoisa nvm2c nvm2c-runtime
	@python3 -m unittest -v tests.test_native_process_artifacts

test-units: test-native-process-artifacts

.PHONY: test-native-timing
test-native-timing: nano_virt nano_vm $(BIN_DIR)/nanoisa nvm2c nvm2c-runtime
	@python3 -m unittest -v tests.test_native_timing

test-units: test-native-timing

.PHONY: test-native-readline
test-native-readline: nano_virt nano_vm $(BIN_DIR)/nanoisa nvm2c nvm2c-runtime $(BIN_DIR)/nanoc_c
	@python3 -m unittest -v tests.test_native_readline

test-units: test-native-readline

.PHONY: test-native-stringbuilder
test-native-stringbuilder: nano_virt nano_vm $(BIN_DIR)/nanoisa nvm2c nvm2c-runtime
	@python3 -m unittest -v tests.test_native_stringbuilder

test-units: test-native-stringbuilder

.PHONY: test-native-process-capture
test-native-process-capture: nano_virt nano_vm $(BIN_DIR)/nanoisa nvm2c nvm2c-runtime
	@python3 -m unittest -v tests.test_native_process_capture

test-units: test-native-process-capture

.PHONY: test-native-unused-imports
test-native-unused-imports: nano_virt nano_vm $(BIN_DIR)/nanoisa nvm2c nvm2c-runtime
	@python3 -m unittest -v tests.test_native_unused_imports

test-units: test-native-unused-imports

.PHONY: test-native-record-variant
test-native-record-variant: nano_virt nano_vm nvm2c nvm2c-runtime
	@python3 -m unittest -v tests.test_native_record_variant

test-units: test-native-record-variant

.PHONY: test-native-projection-width
test-native-projection-width: nano_virt nano_vm $(BIN_DIR)/nanoisa nvm2c nvm2c-runtime
	@python3 -m unittest -v tests.test_native_projection_width

test-units: test-native-projection-width

.PHONY: test-junit-seed-aot-controls test-junit-seed-aot
test-junit-seed-aot-controls: nano_virt nano_vm nvm2c nvm2c-runtime
	@python3 -m unittest -v tests.test_junit_seed_aot tests.test_junit_seed_aot_prerequisites

test-units: test-junit-seed-aot-controls

# I preserve the original corpus and its 120/60 second defaults on this route.
test-junit-seed-aot: nano_virt nano_vm nvm2c nvm2c-runtime
	@python3 scripts/junit_seed_aot_audit.py

.PHONY: test-nvm2c-callables
test-nvm2c-callables: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o $(OBJ_DIR)/test_nvm2c_callables \
		tests/nanoisa/test_nvm2c_callables.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS)
	@$(OBJ_DIR)/test_nvm2c_callables

.PHONY: test-nvm2c-shapes
test-nvm2c-shapes: | $(OBJ_DIR)
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o $(OBJ_DIR)/test_nvm2c_shape \
		tests/nanoisa/test_nvm2c_shape.c $(NANOISA_DIR)/nvm2c_shape.c
	@$(OBJ_DIR)/test_nvm2c_shape

.PHONY: test-shape-flow-scaling
test-shape-flow-scaling:
	CC="$(CC)" python3 -m unittest -v tests.test_shape_flow_scaling

test-quick: test-shape-flow-scaling

NVM2C_TEST_BINARY ?= tests/nanoisa/test_nvm2c

.PHONY: test-native-array-pop
test-native-array-pop: nvm2c nanoisa_dump nano_vm
	CC="$(CC)" python3 -m unittest -v tests.test_native_array_pop

.PHONY: test-native-local-clear
test-native-local-clear: nvm2c nanoisa_dump nano_vm
	CC="$(CC)" python3 -m unittest -v tests.test_native_local_clear

.PHONY: test-nvm2c-sanitizer-driver
test-nvm2c-sanitizer-driver:
	@python3 -m unittest tests.test_nvm2c_sanitizer_driver

.PHONY: test-nvm2c-opcode-coverage
test-nvm2c-opcode-coverage:
	@python3 -m unittest tests.test_nvm2c_opcode_coverage

# I exercise raw activation and unwind boundaries independently of source producers.
.PHONY: test-native-effects
test-native-effects: nvm2c nanoisa_dump nano_vm
	@CC="$(CC)" NANOLANG_NVM2C="$(BIN_DIR)/nvm2c" NANOLANG_NANOISA="$(BIN_DIR)/nanoisa" NANOLANG_NANO_VM="$(BIN_DIR)/nano_vm" python3 -m unittest tests.test_native_effects

test-nvm2c: test-native-effects test-native-array-pop test-native-local-clear test-nvm2c-callables test-nvm2c-opcode-coverage test-nvm2c-sanitizer-driver test-nvm2c-shapes nvm2c $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	@echo "Running nvm2c structured-C tests..."
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -I$(NANOISA_MODULE_DIR) -o $(NVM2C_TEST_BINARY) \
		tests/nanoisa/test_nvm2c.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS)
	@CC="$(CC)" $(TIMEOUT_CMD) $(NVM2C_TEST_BINARY) $(BIN_DIR)/nvm2c
	@rm -f $(NVM2C_TEST_BINARY)

.PHONY: test-native-array-write-inference
test-native-array-write-inference: nano_vm $(BIN_DIR)/nanoisa nvm2c nvm2c-runtime
	@python3 -m unittest -v tests.test_native_array_write_inference

test-nvm2c: test-native-array-write-inference

.PHONY: test-native-record-pointer-storage
test-native-record-pointer-storage: nano_vm $(BIN_DIR)/nanoisa nvm2c nvm2c-runtime
	@python3 -m unittest -v tests.test_native_record_pointer_storage

test-nvm2c: test-native-record-pointer-storage

.PHONY: test-nvm2c371pass0fail
test-nvm2c371pass0fail: test-nvm2c

.PHONY: test-frontend-contract
test-frontend-contract: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	@echo "Running NanoISA frontend contract tests..."
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -I$(NANOISA_MODULE_DIR) -o tests/nanoisa/test_frontend_contract \
		tests/nanoisa/test_frontend_contract.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS)
	@$(TIMEOUT_CMD) ./tests/nanoisa/test_frontend_contract
	@rm -f tests/nanoisa/test_frontend_contract

.PHONY: test-nanoisa-module
# I compile this module with my C seed; legacy component entry binaries are
# separate build qualification and are not inputs to this module fixture.
test-nanoisa-module: schema modules-index $(COMPILER_C)
	@mkdir -p build/module_self_tests
	@$(TIMEOUT_CMD) ./bin/nanoc_c modules/nanoisa/mvp.nano \
		-o build/module_self_tests/nanoisa
	@build/module_self_tests/nanoisa

.PHONY: test-nanoisa-wrapper
test-nanoisa-wrapper: nano_virt
	@perl -e 'alarm 30; exec @ARGV; die "I cannot execute the requested command: $$!\n"' ./bin/nano_virt tests/test_minimal.nano \
		-o /tmp/nanolang_nanoisa_wrapper_test
	@/tmp/nanolang_nanoisa_wrapper_test
	@rm -f /tmp/nanolang_nanoisa_wrapper_test

NANOISA_DUMP_OBJECT = $(OBJ_DIR)/nanoisa/dump_main.o
NVM2C_MAIN_OBJECT = $(OBJ_DIR)/nanoisa/nvm2c_main.o

$(NANOISA_DUMP_OBJECT): $(NANOISA_MODULE_DIR)/dump_main.c $(NANOISA_MODULE_DIR)/nanoisa.h \
		| $(OBJ_DIR)/nanoisa
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -I$(NANOISA_MODULE_DIR) -c $< -o $@

$(NVM2C_MAIN_OBJECT): $(NANOISA_DIR)/nvm2c_main.c $(NANOISA_DIR)/nvm2c.h \
		$(NANOISA_MODULE_DIR)/nanoisa.h | $(OBJ_DIR)/nanoisa
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -I$(NANOISA_MODULE_DIR) -c $< -o $@

.PHONY: test-nominal-owner-context
test-nominal-owner-context: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_nominal_owner_context tests/test_nominal_owner_context.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(OBJ_DIR)/test_nominal_owner_context

# I retain my actual Stage1 optional-carrier counterexample without invoking its host imports.
.PHONY: test-native-late-scalar-joins
test-native-late-scalar-joins: nvm2c nano_vm
	python3 -m unittest -v tests.test_native_late_scalar_joins

test-native-scalar-joins test-nvm2c: test-native-late-scalar-joins

.PHONY: test-imported-constructor-identity test-native-record-join-values
test-imported-constructor-identity: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime
	python3 -m unittest -v tests.test_imported_constructor_identity

test-native-record-join-values: $(BIN_DIR)/nanoisa nano_vm nvm2c
	python3 -m unittest -v tests.test_native_record_join_values

test-quick: test-imported-constructor-identity
test-nvm2c: test-native-record-join-values

# I compare my NanoLang container decoder with the existing C boundary.
$(OBJ_DIR)/nvm2c_container_reference: tests/nvm2c_container_reference.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) | $(OBJ_DIR)
	$(CC) $(CFLAGS) -o $@ $< $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS)

$(OBJ_DIR)/nvm2c_payload_reference: tests/nvm2c_payload_reference.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) | $(OBJ_DIR)
	$(CC) $(CFLAGS) -o $@ $< $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS)

.PHONY: test-nanolang-translator-payloads
test-nanolang-translator-payloads: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime $(OBJ_DIR)/nvm2c_payload_reference
	python3 -m unittest -v tests.test_nanolang_translator_payloads

$(OBJ_DIR)/nvm2c_instruction_reference: tests/nvm2c_instruction_reference.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) | $(OBJ_DIR)
	$(CC) $(CFLAGS) -o $@ $< $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS)

.PHONY: test-nanolang-translator-instructions
test-nanolang-translator-instructions: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime $(OBJ_DIR)/nvm2c_instruction_reference
	python3 -m unittest -v tests.test_nanolang_translator_instructions

# I compare closed-profile height dataflow with the actual shared verifier.
$(OBJ_DIR)/nvm2c_record_stack_reference: tests/nvm2c_record_stack_reference.c tests/nvm2c_record_instructions_reference.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) | $(OBJ_DIR)
	$(CC) $(CFLAGS) -o $@ $< $(filter-out $(OBJ_DIR)/nanoisa/managed_array_shapes.o $(OBJ_DIR)/nanoisa/verifier.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8) $(LDFLAGS)

.PHONY: test-nanolang-translator-record-stack
test-nanolang-translator-record-stack: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime $(OBJ_DIR)/nvm2c_record_stack_reference
	NANOLANG_RECORD_STACK_REFERENCE="$(OBJ_DIR)/nvm2c_record_stack_reference" python3 -m unittest -v tests.test_nanolang_translator_record_stack

# I use the actual private copier as a descriptive test oracle.
$(OBJ_DIR)/nvm2c_record_instructions_reference: tests/nvm2c_record_instructions_reference.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) | $(OBJ_DIR)
	$(CC) $(CFLAGS) -o $@ $< $(filter-out $(OBJ_DIR)/nanoisa/managed_array_shapes.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8) $(LDFLAGS)

.PHONY: test-nanolang-translator-record-instructions
test-nanolang-translator-record-instructions: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime $(OBJ_DIR)/nvm2c_instruction_reference $(OBJ_DIR)/nvm2c_record_instructions_reference
	NANOLANG_RECORD_INSTRUCTIONS_REFERENCE="$(OBJ_DIR)/nvm2c_record_instructions_reference" NANOLANG_PRIMARY_REFERENCE="$(OBJ_DIR)/nvm2c_instruction_reference" python3 -m unittest -v tests.test_nanolang_translator_record_instructions

$(OBJ_DIR)/nvm2c_functions_reference: tests/nvm2c_functions_reference.c $(VM_DECODE_OBJECT) $(OBJ_DIR)/nanoisa/isa.o | $(OBJ_DIR)
	$(CC) $(CFLAGS) -o $@ $< $(VM_DECODE_OBJECT) $(OBJ_DIR)/nanoisa/isa.o $(LDFLAGS)

.PHONY: test-nanolang-translator-functions
test-nanolang-translator-functions: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime $(OBJ_DIR)/nvm2c_instruction_reference $(OBJ_DIR)/nvm2c_functions_reference
	python3 -m unittest -v tests.test_nanolang_translator_functions

$(OBJ_DIR)/nvm2c_passive_calls_reference: tests/nvm2c_passive_calls_reference.c $(NANOISA_DIR)/passive.c $(NANOISA_DIR)/passive_calls.inc $(OBJ_DIR)/nanoisa/isa.o | $(OBJ_DIR)
	$(CC) $(CFLAGS) -o $@ $< $(OBJ_DIR)/nanoisa/isa.o $(LDFLAGS)

.PHONY: test-nanolang-translator-passive-calls
test-nanolang-translator-passive-calls: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime $(OBJ_DIR)/nvm2c_passive_calls_reference $(OBJ_DIR)/nvm2c_module_reference
	python3 -m unittest -v tests.test_nanolang_translator_passive_calls

$(OBJ_DIR)/nvm2c_passive_reference: tests/nvm2c_passive_reference.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) | $(OBJ_DIR)
	$(CC) $(CFLAGS) -o $@ $< $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS)

.PHONY: test-nanolang-translator-passive
test-nanolang-translator-passive: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime $(OBJ_DIR)/nvm2c_passive_reference $(OBJ_DIR)/nvm2c_module_reference
	python3 -m unittest -v tests.test_nanolang_translator_passive

$(OBJ_DIR)/nvm2c_module_reference: tests/nvm2c_module_reference.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) | $(OBJ_DIR)
	$(CC) $(CFLAGS) -o $@ $< $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS)

.PHONY: test-nanolang-translator-module
test-nanolang-translator-module: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime $(OBJ_DIR)/nvm2c_module_reference test-nominal-owner-context
	python3 -m unittest -v tests.test_nanolang_translator_module

.PHONY: test-nanolang-translator-conversion
test-nanolang-translator-conversion: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime $(OBJ_DIR)/nvm2c_module_reference $(OBJ_DIR)/nvm2c_declaration_reference
	python3 -m unittest -v tests.test_nanolang_translator_conversion

test-units: test-nanolang-translator-conversion

.PHONY: test-nanolang-translator-service-modules
test-nanolang-translator-service-modules: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime $(OBJ_DIR)/nvm2c_module_reference $(OBJ_DIR)/nvm2c_service_nominal_reference
	python3 -m unittest -v tests.test_nanolang_translator_service_modules

.PHONY: test-nanolang-translator-ownership-module
test-nanolang-translator-ownership-module: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime $(OBJ_DIR)/nvm2c_module_reference $(OBJ_DIR)/nvm2c_declaration_reference
	python3 -m unittest -v tests.test_nanolang_translator_ownership_module

.PHONY: test-nanolang-translator-passive-module
test-nanolang-translator-passive-module: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime $(OBJ_DIR)/nvm2c_module_reference
	python3 -m unittest -v tests.test_nanolang_translator_passive_module

$(OBJ_DIR)/nvm2c_ownership_reference: tests/nvm2c_ownership_reference.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) | $(OBJ_DIR)
	$(CC) $(CFLAGS) -o $@ $< $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS)

.PHONY: test-nanolang-translator-ownership
test-nanolang-translator-ownership: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime $(OBJ_DIR)/nvm2c_ownership_reference
	python3 -m unittest -v tests.test_nanolang_translator_ownership

$(OBJ_DIR)/nvm2c_ownership_queries_reference: tests/nvm2c_ownership_queries_reference.c tests/nvm2c_affine_model_reader.h $(NANOISA_OBJECTS) $(NANOISA_UTF8) | $(OBJ_DIR)
	$(CC) $(CFLAGS) -o $@ $< $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS)

$(OBJ_DIR)/nvm2c_ownership_queries_reference_asan: tests/nvm2c_ownership_queries_reference.c tests/nvm2c_affine_model_reader.h $(NANOISA_OBJECTS) $(NANOISA_UTF8) | $(OBJ_DIR)
	$(CC) -std=c99 -D_GNU_SOURCE -Isrc -g -O1 -fsanitize=address,undefined -fno-sanitize-recover=all -o $@ $< $(addprefix $(NANOISA_DIR)/,ownership_contracts.c retained_layouts.c reference_places.c nvm_v2_layouts.c nvm_v2_cursor.c isa.c) $(filter-out $(addprefix $(OBJ_DIR)/nanoisa/,ownership_contracts.o retained_layouts.o reference_places.o nvm_v2_layouts.o nvm_v2_cursor.o isa.o),$(NANOISA_OBJECTS)) $(NANOISA_UTF8) $(LDFLAGS)

.PHONY: test-nanolang-translator-ownership-queries
test-nanolang-translator-ownership-queries: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime $(OBJ_DIR)/nvm2c_ownership_queries_reference $(OBJ_DIR)/nvm2c_ownership_queries_reference_asan
	python3 -m unittest -v tests.test_nanolang_translator_ownership_queries

test-units: test-nanolang-translator-ownership-queries

$(OBJ_DIR)/nvm2c_private_layout_reference: tests/nvm2c_private_layout_reference.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) | $(OBJ_DIR)
	$(CC) $(CFLAGS) -o $@ $< $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS)

.PHONY: test-nanolang-translator-private-layouts
test-nanolang-translator-private-layouts: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime $(OBJ_DIR)/nvm2c_private_layout_reference
	python3 -m unittest -v tests.test_nanolang_translator_private_layouts

$(OBJ_DIR)/nvm2c_declaration_reference: tests/nvm2c_declaration_reference.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) | $(OBJ_DIR)
	$(CC) $(CFLAGS) -o $@ $< $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS)

$(OBJ_DIR)/nvm2c_declaration_reference_asan: tests/nvm2c_declaration_reference.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) | $(OBJ_DIR)
	$(CC) -std=c99 -D_GNU_SOURCE -Isrc -g -O1 -fsanitize=address,undefined -fno-sanitize-recover=all -o $@ $< $(addprefix $(NANOISA_DIR)/,ownership_contracts.c retained_layouts.c reference_places.c nvm_v2_layouts.c nvm_v2_cursor.c isa.c) $(filter-out $(addprefix $(OBJ_DIR)/nanoisa/,ownership_contracts.o retained_layouts.o reference_places.o nvm_v2_layouts.o nvm_v2_cursor.o isa.o),$(NANOISA_OBJECTS)) $(NANOISA_UTF8) $(LDFLAGS)

.PHONY: test-nanolang-translator-declarations
test-nanolang-translator-declarations: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime $(OBJ_DIR)/nvm2c_declaration_reference $(OBJ_DIR)/nvm2c_declaration_reference_asan
	python3 -m unittest -v tests.test_nanolang_translator_declarations

.PHONY: test-nanolang-translator-routes
test-nanolang-translator-routes: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime $(OBJ_DIR)/nvm2c_declaration_reference
	python3 -m unittest -v tests.test_nanolang_translator_routes

$(OBJ_DIR)/nvm2c_service_nominal_reference: tests/nvm2c_service_nominal_reference.c $(NANOISA_DIR)/services_nominal.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) | $(OBJ_DIR)
	$(CC) $(CFLAGS) -o $@ $< $(NANOISA_DIR)/services_nominal.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS)

SERVICE_NOMINAL_UNITS = service_file_nominal service_socket_nominal service_websocket_nominal service_multi_nominal service_file_nominal_plan service_socket_nominal_plan service_websocket_nominal_plan service_multi_nominal_plan services_nominal nvm_v2_cursor
SERVICE_NOMINAL_SOURCES = $(addprefix $(NANOISA_DIR)/,$(addsuffix .c,$(SERVICE_NOMINAL_UNITS))) $(addprefix $(SRC_DIR)/,nsi_file_plan.c nsi_socket_plan.c nsi_websocket_plan.c)
SERVICE_NOMINAL_HEADERS = $(wildcard $(NANOISA_DIR)/service*nominal*.h) $(NANOISA_DIR)/service_nominal_plan.inc $(NANOISA_DIR)/service_nominal_codec.inc
$(OBJ_DIR)/nvm2c_service_nominal_reference_asan: tests/nvm2c_service_nominal_reference.c $(SERVICE_NOMINAL_SOURCES) $(SERVICE_NOMINAL_HEADERS) $(NANOISA_OBJECTS) $(NANOISA_UTF8) | $(OBJ_DIR)
	$(CC) -std=c11 -D_GNU_SOURCE -Isrc -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -o $@ $< $(SERVICE_NOMINAL_SOURCES) $(filter-out $(addprefix $(OBJ_DIR)/nanoisa/,$(addsuffix .o,$(SERVICE_NOMINAL_UNITS))),$(NANOISA_OBJECTS)) $(NANOISA_UTF8) $(LDFLAGS)

.PHONY: test-nanolang-translator-service-nominal
test-nanolang-translator-service-nominal: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime check-nvm2c-service-catalog $(OBJ_DIR)/nvm2c_service_nominal_reference $(OBJ_DIR)/nvm2c_service_nominal_reference_asan
	python3 -m unittest -v tests.test_nanolang_translator_service_nominal

SERVICE_MODULE_UNITS = $(SERVICE_NOMINAL_UNITS) service_bindings service_bindings_module nvm_format isa
SERVICE_MODULE_SOURCES = $(addprefix $(NANOISA_DIR)/,$(addsuffix .c,$(SERVICE_MODULE_UNITS))) $(addprefix $(SRC_DIR)/,nsi_file_plan.c nsi_socket_plan.c nsi_websocket_plan.c)
$(OBJ_DIR)/nvm2c_service_module_reference_asan: tests/nvm2c_service_nominal_reference.c $(SERVICE_MODULE_SOURCES) $(SERVICE_NOMINAL_HEADERS) $(NANOISA_OBJECTS) $(NANOISA_UTF8) | $(OBJ_DIR)
	$(CC) -std=c11 -D_GNU_SOURCE -Isrc -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -o $@ $< $(SERVICE_MODULE_SOURCES) $(filter-out $(addprefix $(OBJ_DIR)/nanoisa/,$(addsuffix .o,$(SERVICE_MODULE_UNITS))),$(NANOISA_OBJECTS)) $(NANOISA_UTF8) $(LDFLAGS)

.PHONY: test-nanolang-translator-service-module
test-nanolang-translator-service-module: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime check-nvm2c-service-catalog $(OBJ_DIR)/nvm2c_service_nominal_reference $(OBJ_DIR)/nvm2c_service_module_reference_asan
	python3 -m unittest -v tests.test_nanolang_translator_service_module

$(OBJ_DIR)/nvm2c_service_v2_reference: tests/nvm2c_service_v2_reference.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) | $(OBJ_DIR)
	$(CC) $(CFLAGS) -o $@ $< $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS)

$(OBJ_DIR)/nvm2c_service_v2_reference_asan: tests/nvm2c_service_v2_reference.c $(SERVICE_MODULE_SOURCES) $(SERVICE_NOMINAL_HEADERS) $(NANOISA_OBJECTS) $(NANOISA_UTF8) | $(OBJ_DIR)
	$(CC) -std=c11 -D_GNU_SOURCE -Isrc -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -o $@ $< $(SERVICE_MODULE_SOURCES) $(filter-out $(addprefix $(OBJ_DIR)/nanoisa/,$(addsuffix .o,$(SERVICE_MODULE_UNITS))),$(NANOISA_OBJECTS)) $(NANOISA_UTF8) $(LDFLAGS)

.PHONY: test-nanolang-translator-service-v2
test-nanolang-translator-service-v2: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime check-nvm2c-service-catalog $(OBJ_DIR)/nvm2c_service_nominal_reference $(OBJ_DIR)/nvm2c_service_v2_reference $(OBJ_DIR)/nvm2c_service_v2_reference_asan
	python3 -m unittest -v tests.test_nanolang_translator_service_v2

$(OBJ_DIR)/nvm2c_service_catalog_reference: tests/nvm2c_service_catalog_reference.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) | $(OBJ_DIR)
	$(CC) $(CFLAGS) -o $@ $< $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS)

.PHONY: check-nvm2c-service-catalog
check-nvm2c-service-catalog: $(OBJ_DIR)/nvm2c_service_catalog_reference
	python3 scripts/generate_nvm2c_service_catalog.py --check

SERVICE_WIRE_SOURCES = $(addprefix $(NANOISA_DIR)/,service_bindings.c service_file_nominal.c service_socket_nominal.c service_websocket_nominal.c service_multi_nominal.c)
SERVICE_WIRE_HEADERS = $(addprefix $(NANOISA_DIR)/,service_bindings.h service_file_nominal.h service_socket_nominal.h service_websocket_nominal.h service_multi_nominal.h service_nominal_codec.inc service_file_nominal_config.h service_socket_nominal_config.h service_websocket_nominal_config.h)
$(OBJ_DIR)/nvm2c_service_reference: tests/nvm2c_service_reference.c $(SERVICE_WIRE_SOURCES) $(SERVICE_WIRE_HEADERS) | $(OBJ_DIR)
	$(CC) $(CFLAGS) -std=c11 -Wall -Wextra -Werror -o $@ $< $(SERVICE_WIRE_SOURCES) $(LDFLAGS)

$(OBJ_DIR)/nvm2c_service_reference_asan: tests/nvm2c_service_reference.c $(SERVICE_WIRE_SOURCES) $(SERVICE_WIRE_HEADERS) | $(OBJ_DIR)
	$(CC) -std=c11 -D_GNU_SOURCE -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -o $@ $< $(SERVICE_WIRE_SOURCES) $(LDFLAGS)

.PHONY: test-native-byte-array-results
test-native-byte-array-results: $(COMPILER_C) nano_virt nano_vm nanoisa_dump nvm2c nvm2c-runtime
	python3 -m unittest -v tests.test_native_byte_array_results

test-nvm2c: test-native-byte-array-results

.PHONY: test-nanolang-translator-services
test-nanolang-translator-services: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime $(OBJ_DIR)/nvm2c_service_reference $(OBJ_DIR)/nvm2c_service_reference_asan
	python3 -m unittest -v tests.test_nanolang_translator_services

# I check C tokens with actual C execution before translator emission.
.PHONY: test-nanolang-translator-c-text
test-nanolang-translator-c-text: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime
	python3 -m unittest -v tests.test_nanolang_translator_c_text

test-units: test-nanolang-translator-c-text

.PHONY: test-nanolang-translator-scalar-c
test-nanolang-translator-scalar-c: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime
	python3 -m unittest -v tests.test_nanolang_translator_scalar_c

test-units: test-nanolang-translator-scalar-c

.PHONY: test-nanolang-translator-binary64-c
test-nanolang-translator-binary64-c: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime
	python3 -m unittest -v tests.test_nanolang_translator_binary64_c

test-units: test-nanolang-translator-binary64-c

.PHONY: test-nanolang-translator-parallel-c
test-nanolang-translator-parallel-c: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime
	python3 -m unittest -v tests.test_nanolang_translator_parallel_c

test-units: test-nanolang-translator-parallel-c

.PHONY: test-nanolang-translator-shape-graph
test-nanolang-translator-shape-graph: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime
	python3 -m unittest -v tests.test_nanolang_translator_shape_graph

test-units: test-nanolang-translator-shape-graph

.PHONY: test-nanolang-translator-shape-solver
test-nanolang-translator-shape-solver: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime
	python3 -m unittest -v tests.test_nanolang_translator_shape_solver

test-units: test-nanolang-translator-shape-solver

.PHONY: test-nanolang-translator-constant-reachability
test-nanolang-translator-constant-reachability: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime
	python3 -m unittest -v tests.test_nanolang_translator_constant_reachability

test-units: test-nanolang-translator-constant-reachability

.PHONY: test-nanolang-translator-effect-flow
test-nanolang-translator-effect-flow: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime
	python3 -m unittest -v tests.test_nanolang_translator_effect_flow

test-units: test-nanolang-translator-effect-flow

.PHONY: test-nanolang-translator-callables
test-nanolang-translator-callables: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	python3 -m unittest -v tests.test_nanolang_translator_callables

test-units: test-nanolang-translator-callables

.PHONY: test-lexer-snapshot
test-lexer-snapshot: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime
	python3 -m unittest -v tests.test_lexer_snapshot

test-units: test-lexer-snapshot

.PHONY: test-typecheck-scope-copy
test-typecheck-scope-copy: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime
	python3 -m unittest -v tests.test_typecheck_scope_copy

test-units: test-typecheck-scope-copy

.PHONY: test-nanolang-translator-container
test-nanolang-translator-container: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime $(OBJ_DIR)/nvm2c_container_reference
	python3 -m unittest -v tests.test_nanolang_translator_container

.PHONY: nvm2c
.PHONY: check-binary64-parser
check-binary64-parser:
	python3 scripts/embed_binary64_parser.py --check

nvm2c: check-binary64-parser $(BIN_DIR)/nvm2c

$(BIN_DIR)/nvm2c: $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(NVM2C_MAIN_OBJECT) $(FILE_CLI_OBJECT) $(FILE_PUBLIC_LIBRARY) lib/libnano_socket_runtime.a lib/libnano_services_runtime.a lib/libnano_websocket_runtime.a | $(BIN_DIR)
	$(CC) $(CFLAGS) -o $(BIN_DIR)/nvm2c $(NVM2C_MAIN_OBJECT) $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(FILE_CLI_OBJECT) $(FILE_PUBLIC_LIBRARY) lib/libnano_socket_runtime.a lib/libnano_services_runtime.a lib/libnano_websocket_runtime.a $(LDFLAGS)

# I optionally retain each complete reconstruction module in verified archives.
RECONSTRUCTION_UNITTEST ?= python3 -m unittest

.PHONY: nvm2hl test-scalar-reconstruction
nvm2hl: $(NANOISA_OBJECTS) $(NANOISA_UTF8) | $(BIN_DIR)
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -I$(NANOISA_MODULE_DIR) -o $(BIN_DIR)/nanoisa_hl_facts src/nanoisa/hl_facts_main.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS)
	cp scripts/nvm2hl.py $(BIN_DIR)/nvm2hl
	chmod +x $(BIN_DIR)/nvm2hl

.PHONY: test-binary64-arithmetic-backends
test-binary64-arithmetic-backends: nvm2c nvm2llvm nvm2wasm nanoisa_dump nano_vm
	python3 -m unittest -v tests.test_binary64_arithmetic_backends

.PHONY: test-binary64-arithmetic
test-binary64-arithmetic:
	python3 -m unittest -v tests.test_binary64_arithmetic

.PHONY: test-reconstruction-f64-arithmetic
test-reconstruction-f64-arithmetic: nvm2hl nanoisa_dump nano_vm nvm2c bootstrap
	NANO_HL_COMPILER_DIR=$(CURDIR)/bin $(RECONSTRUCTION_UNITTEST) -v tests.test_reconstruction_f64_arithmetic

.PHONY: test-reconstruction-f64-negation
test-reconstruction-f64-negation: nvm2hl nanoisa_dump nano_vm nvm2c
	$(RECONSTRUCTION_UNITTEST) -v tests.test_reconstruction_f64_negation

.PHONY: test-reconstruction-f64-comparisons
test-reconstruction-f64-comparisons: nvm2hl nanoisa_dump nano_vm nvm2c
	$(RECONSTRUCTION_UNITTEST) -v tests.test_reconstruction_f64_comparisons

.PHONY: test-reconstruction-f64-transport
test-reconstruction-f64-transport: nvm2hl nanoisa_dump nano_vm nvm2c
	$(RECONSTRUCTION_UNITTEST) -v tests.test_reconstruction_f64_transport

test-reconstruction-binary64-facts: nvm2hl nanoisa_dump
	$(RECONSTRUCTION_UNITTEST) -v tests.test_reconstruction_binary64_facts

test-units: test-reconstruction-binary64-facts

test-native-map-key-storage: nvm2c nanoisa_dump nano_vm
	python3 -m unittest -v tests.test_native_map_key_storage

test-units: test-native-map-key-storage
.PHONY: test-native-map-key-storage

test-canonical-f64-bits: nvm2hl nanoisa_dump
	python3 -m unittest -v tests.test_canonical_f64_bits tests.test_reconstruction_binary64_facts

test-units: test-canonical-f64-bits

.PHONY: test-canonical-f64-bits
.PHONY: test-reconstruction-binary64-facts
test-scalar-reconstruction: nvm2hl nanoisa_dump nano_virt nano_vm nvm2c nvm2c-runtime bootstrap
	$(RECONSTRUCTION_UNITTEST) -v tests.test_scalar_reconstruction tests.test_reconstructed_integer_addition tests.test_reconstructed_integer_multiplication tests.test_reconstructed_integer_division tests.test_reconstructed_integer_shifts tests.test_reconstructed_integer_bitwise tests.test_reconstructed_unsigned_comparisons tests.test_reconstructed_unsigned_division tests.test_reconstructed_indexed_stack tests.test_reconstruction_harness_diagnostics tests.test_reconstructed_truthiness tests.test_reconstructed_wide_multiply tests.test_reconstructed_generic_integer tests.test_reconstructed_rot3 tests.test_reconstructed_comparisons tests.test_reconstructed_carry_borrow tests.test_reconstructed_u8
test-units: test-scalar-reconstruction

.PHONY: nanoisa_emit
nanoisa_emit: $(COMPILER_C) | bin
	$(BOOTSTRAP_ENV) $(TIMEOUT_CMD) $(COMPILER_C) src_nano/nanoisa_emit.nano -o bin/nanoisa_emit

.PHONY: test-nanoisa-src-nano
test-nanoisa-src-nano: nanoisa_emit nano_virt nano_vm nvm2c nvm2c-runtime nanoisa_dump $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	@echo "Running src_nano NanoISA Cut A comparison..."
	$(TIMEOUT_CMD) ./bin/nano_virt tests/nanoisa/fixtures/cut_a_add.nano --emit-nvm --strip-debug \
		-o /tmp/nanolang_cut_a_c.nvm
	$(TIMEOUT_CMD) ./bin/nanoisa_emit tests/nanoisa/fixtures/cut_a_add.nano -o /tmp/nanolang_cut_a_src.nasm
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -I$(NANOISA_MODULE_DIR) -o tests/nanoisa/test_nanoisa_src_nano \
		tests/nanoisa/test_nanoisa_src_nano.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS)
	@$(TIMEOUT_CMD) ./tests/nanoisa/test_nanoisa_src_nano \
		/tmp/nanolang_cut_a_c.nvm /tmp/nanolang_cut_a_src.nasm
	@CC="$(CC)" LDFLAGS="$(LDFLAGS)" python3 -m unittest -v tests.test_nanoisa_flat_records tests.test_nanoisa_artifact_imports tests.test_nanoisa_shadow_emitter tests.test_nanoisa_tuple_values
	@rm -f tests/nanoisa/test_nanoisa_src_nano

.PHONY: nanoisa_dump
nanoisa_dump: $(BIN_DIR)/nanoisa

$(BIN_DIR)/nanoisa: $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(NANOISA_DUMP_OBJECT) | bin
	$(CC) $(CFLAGS) -o bin/nanoisa $(NANOISA_DUMP_OBJECT) $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS)

.PHONY: test-nanoisa-dump
test-nanoisa-dump: nanoisa_dump
	@echo "Running NanoISA dump CLI tests..."
	@$(CC) $(CFLAGS) -I$(NANOISA_DIR) -I$(NANOISA_MODULE_DIR) \
		-o tests/nanoisa/test_nanoisa_dump \
		tests/nanoisa/test_nanoisa_dump.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS)
	@./tests/nanoisa/test_nanoisa_dump bin/nanoisa
	@rm -f tests/nanoisa/test_nanoisa_dump

# ================================================
# NanoVM - Virtual Machine Execution Engine
# ================================================

NANOVM_DIR = $(SRC_DIR)/nanovm
NANOVM_SOURCES = $(NANOVM_DIR)/value.c $(NANOVM_DIR)/heap.c $(NANOVM_DIR)/heap_cycles.c $(NANOVM_DIR)/vm.c $(NANOVM_DIR)/vm_callback.c $(NANOVM_DIR)/vm_ffi.c $(NANOVM_DIR)/vm_builtins.c $(NANOVM_DIR)/cop_protocol.c
NANOVM_SOURCES += $(NANOVM_DIR)/vm_ffi_arrays.c
NANOVM_OBJECTS = $(patsubst $(NANOVM_DIR)/%.c,$(OBJ_DIR)/nanovm/%.o,$(NANOVM_SOURCES)) $(OBJ_DIR)/runtime/callback_runtime.o

$(VM_DECODE_OBJECT): $(NANOVM_DIR)/vm_decode.c $(NANOVM_DIR)/vm_decode.h \
		$(NANOISA_DIR)/isa.h $(NANOISA_DIR)/nvm_format.h | $(OBJ_DIR)/nanovm
	$(CC) $(CFLAGS) -c $< -o $@

$(VM_DISPATCH_OBJECT): $(NANOVM_DIR)/vm_dispatch.c $(NANOVM_DIR)/vm_dispatch.h \
		$(NANOVM_DIR)/vm_decode.h $(NANOISA_DIR)/isa.h \
		$(NANOISA_DIR)/nvm_format.h | $(OBJ_DIR)/nanovm
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJ_DIR)/nanovm/%.o: $(NANOVM_DIR)/%.c $(NANOISA_DIR)/nvm_format.h $(NANOISA_DIR)/service_bindings_module.h $(NANOVM_DIR)/vm.h $(NANOVM_DIR)/heap.h $(NANOVM_DIR)/value.h $(NANOVM_DIR)/ffi_dispatch_generated.h | $(OBJ_DIR)/nanovm
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJ_DIR)/nanovm:
	mkdir -p $(OBJ_DIR)/nanovm

.PHONY: test-nanovm
SAIL_VM_ORACLE ?= $(OBJ_DIR)/nanovm/sail_vm_oracle
.PHONY: sail-vm-oracle
sail-vm-oracle: $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -o "$(SAIL_VM_ORACLE)" tests/nanovm/sail_vm_oracle.c \
		$(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)

test-nanovm: test-vm-bstring-contracts test-vm-substring-contract test-vm-callback-allocation $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	@echo "Running NanoVM tests..."
	@$(CC) $(CFLAGS) -o tests/nanovm/test_vm \
		tests/nanovm/test_vm.c $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) \
		$(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@./tests/nanovm/test_vm
	@$(CC) $(CFLAGS) -UNDEBUG -o $(OBJ_DIR)/nanovm/test_heap_allocation_failure \
		tests/nanovm/test_heap_allocation_failure.c \
		$(filter-out $(OBJ_DIR)/nanovm/heap.o,$(NANOVM_OBJECTS)) \
		$(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(OBJ_DIR)/nanovm/test_heap_allocation_failure
	@$(CC) $(CFLAGS) -UNDEBUG -o $(OBJ_DIR)/nanovm/test_stack_allocation_failure \
		tests/nanovm/test_stack_allocation_failure.c \
		$(filter-out $(OBJ_DIR)/nanovm/vm.o,$(NANOVM_OBJECTS)) \
		$(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(OBJ_DIR)/nanovm/test_stack_allocation_failure
	@rm -f tests/nanovm/test_vm

.PHONY: test-vm-bstring-contracts
test-vm-bstring-contracts: $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -UNDEBUG -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -o $(OBJ_DIR)/nanovm/test_bstring_contracts \
		tests/nanovm/test_bstring_contracts.c src/nanovm/heap.c src/nanovm/heap_cycles.c src/nanovm/value.c src/nanovm/vm_ffi.c src/runtime/nl_string.c \
		$(filter-out $(OBJ_DIR)/nanovm/heap.o $(OBJ_DIR)/nanovm/heap_cycles.o $(OBJ_DIR)/nanovm/value.o $(OBJ_DIR)/nanovm/vm_ffi.o,$(NANOVM_OBJECTS)) \
		$(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(filter-out $(OBJ_DIR)/runtime/nl_string.o,$(RUNTIME_OBJECTS)) $(LDFLAGS)
	ASAN_OPTIONS=detect_leaks=$(if $(filter Darwin,$(UNAME_S)),0,1) $(OBJ_DIR)/nanovm/test_bstring_contracts

.PHONY: test-vm-substring-contract
test-vm-substring-contract: $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -UNDEBUG $(SUBSTRING_TEST_FLAGS) -o $(OBJ_DIR)/nanovm/test_substring_contract \
		tests/nanovm/test_substring_contract.c src/nanovm/vm.c src/nanovm/heap_cycles.c src/nanovm/value.c \
		$(filter-out $(OBJ_DIR)/nanovm/heap.o $(OBJ_DIR)/nanovm/vm.o $(OBJ_DIR)/nanovm/heap_cycles.o $(OBJ_DIR)/nanovm/value.o,$(NANOVM_OBJECTS)) \
		$(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	ASAN_OPTIONS=detect_leaks=$(if $(filter Darwin,$(UNAME_S)),0,1) $(OBJ_DIR)/nanovm/test_substring_contract

.PHONY: test-vm-heap-allocation-sanitizers
test-vm-heap-allocation-sanitizers: $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -UNDEBUG -fsanitize=address,undefined -fno-sanitize-recover=all -o $(OBJ_DIR)/nanovm/test_heap_allocation_sanitized \
		tests/nanovm/test_heap_allocation_failure.c src/nanovm/vm.c src/nanovm/heap_cycles.c src/nanovm/value.c \
		$(filter-out $(OBJ_DIR)/nanovm/heap.o $(OBJ_DIR)/nanovm/vm.o $(OBJ_DIR)/nanovm/heap_cycles.o $(OBJ_DIR)/nanovm/value.o,$(NANOVM_OBJECTS)) \
		$(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	ASAN_OPTIONS=detect_leaks=$(if $(filter Darwin,$(UNAME_S)),0,1) $(OBJ_DIR)/nanovm/test_heap_allocation_sanitized

.PHONY: test-vm-callback-allocation
test-vm-callback-allocation: $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -UNDEBUG -o $(OBJ_DIR)/nanovm/test_callback_allocation \
		tests/nanovm/test_callback_allocation.c \
		$(filter-out $(OBJ_DIR)/nanovm/vm_callback.o,$(NANOVM_OBJECTS)) \
		$(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(OBJ_DIR)/nanovm/test_callback_allocation

.PHONY: test-cop-protocol
test-cop-protocol: $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	@echo "Running cop_protocol unit tests..."
	$(CC) $(CFLAGS) -I$(NANOVM_DIR) -I$(NANOISA_DIR) -o tests/nanovm/test_cop_protocol \
		tests/nanovm/test_cop_protocol.c $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) \
		$(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@./tests/nanovm/test_cop_protocol
	@rm -f tests/nanovm/test_cop_protocol

.PHONY: test-cop-fuzz
test-cop-fuzz: $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	@echo "Running cop_protocol malformed-input / fuzz tests..."
	$(CC) $(CFLAGS) -I$(NANOVM_DIR) -I$(NANOISA_DIR) -o tests/nanovm/test_cop_fuzz \
		tests/nanovm/test_cop_fuzz.c $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) \
		$(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@./tests/nanovm/test_cop_fuzz
	@rm -f tests/nanovm/test_cop_fuzz

.PHONY: test-gc-struct
test-gc-struct: $(RUNTIME_OBJECTS) $(COMMON_OBJECTS)
	@echo "Running gc_struct unit tests..."
	$(CC) $(CFLAGS) -o tests/test_gc_struct \
		tests/test_gc_struct.c $(RUNTIME_OBJECTS) $(COMMON_OBJECTS) $(LDFLAGS)
	@./tests/test_gc_struct
	@rm -f tests/test_gc_struct
	$(CC) $(CFLAGS) -UNDEBUG tests/test_gc_shutdown_allocation.c src/runtime/dyn_array.c src/runtime/gc_struct.c -o $(OBJ_DIR)/test_gc_shutdown_allocation $(LDFLAGS)
	$(OBJ_DIR)/test_gc_shutdown_allocation
	$(CC) $(CFLAGS) -UNDEBUG tests/test_gc_shutdown_release.c src/runtime/dyn_array.c src/runtime/gc_struct.c -o $(OBJ_DIR)/test_gc_shutdown_release $(LDFLAGS)
	$(OBJ_DIR)/test_gc_shutdown_release

.PHONY: test-vm-ffi
.PHONY: test-collection-snapshot-release
test-collection-snapshot-release:
	python3 -m unittest tests.test_collection_snapshot_release tests.test_ffi_result_release

test-units: test-collection-snapshot-release

.PHONY: test-collection-aot
test-collection-aot: $(BIN_DIR)/nanoisa nano_vm nvm2c
	python3 -m unittest -v tests.test_collection_aot

test-units: test-collection-aot

.PHONY: test-collection-handles
test-collection-handles:
	python3 -m unittest tests.test_collection_handles tests.test_builder_handles

test-units: test-collection-handles

.PHONY: test-collection-array-exports
test-collection-array-exports:
	python3 -m unittest tests.test_collection_array_exports

test-units: test-native-call-argument-order test-collection-array-exports
.PHONY: test-filesystem-array-exports
test-filesystem-array-exports:
	python3 -m unittest tests.test_filesystem_array_exports

test-units: test-filesystem-array-exports
.PHONY: test-glew-array-boundary
test-glew-array-boundary:
	python3 -m unittest tests.test_glew_array_boundary

test-units: test-glew-array-boundary
.PHONY: test-peg-array-exports
test-peg-array-exports:
	python3 -m unittest tests.test_peg_array_exports

test-units: test-peg-array-exports
.PHONY: test-process-pipe-array
test-process-pipe-array:
	python3 -m unittest tests.test_process_pipe_array

test-units: test-process-pipe-array
.PHONY: test-process-run-array
test-process-run-array:
	python3 -m unittest tests.test_process_run_array

test-units: test-process-run-array

.PHONY: test-preferences-save
test-preferences-save:
	python3 -m unittest tests.test_preferences_save

test-units: test-preferences-save

.PHONY: test-ui-array-bounds
test-ui-array-bounds:
	python3 -m unittest tests.test_ui_array_bounds

test-units: test-ui-array-bounds

.PHONY: test-sdl-text-input-events
test-sdl-text-input-events:
	python3 -m unittest tests.test_sdl_text_input_events

test-units: test-sdl-text-input-events
.PHONY: test-ffi-array-copyback
test-ffi-array-copyback:
	python3 -m unittest tests.test_ffi_array_copyback

test-vm-ffi: test-ffi-array-copyback
test-vm-ffi: test-callback-runtime test-dispatch-retained

.PHONY: test-dispatch-retained
test-dispatch-retained:
	@mkdir -p $(OBJ_DIR)
	$(CC) $(CFLAGS) $(if $(filter Darwin,$(UNAME_S)),-fblocks,) -pthread tests/nanovm/test_dispatch_retained.c modules/dispatch/dispatch.c src/runtime/callback_runtime.c -o $(OBJ_DIR)/test_dispatch_retained $(LDFLAGS)
	@$(OBJ_DIR)/test_dispatch_retained
	$(CC) $(CFLAGS) $(if $(filter Darwin,$(UNAME_S)),-fblocks,) -pthread tests/nanovm/test_dispatch_allocation.c -o $(OBJ_DIR)/test_dispatch_allocation $(LDFLAGS)
	@$(OBJ_DIR)/test_dispatch_allocation

.PHONY: test-dispatch-callbacks
test-dispatch-callbacks: nano_virt nano_vm test-dispatch-retained
	@python3 -m unittest tests.test_dispatch_callbacks

.PHONY: test-mixer-callbacks
test-mixer-callbacks: nano_virt nano_vm
	@pkg-config --exists SDL2_mixer || { echo "I require SDL2_mixer development headers for this integration gate."; exit 1; }
	$(CC) $(CFLAGS) $$(pkg-config --cflags SDL2_mixer) -pthread tests/nanovm/test_mixer_callbacks.c src/runtime/callback_runtime.c modules/sdl_mixer/sdl_mixer_operations.c -o $(OBJ_DIR)/test_mixer_callbacks $(LDFLAGS) $$(pkg-config --libs SDL2_mixer)
	@$(OBJ_DIR)/test_mixer_callbacks
	@python3 -m unittest tests.test_mixer_callbacks

.PHONY: test-mixer-sanitizers
test-mixer-sanitizers:
	@NANO_MIXER_SANITIZER=address,undefined python3 -m unittest tests.test_mixer_callbacks.MixerCallbacks.test_native_operations
	@NANO_MIXER_SANITIZER=thread python3 -m unittest tests.test_mixer_callbacks.MixerCallbacks.test_native_operations

.PHONY: test-callback-runtime
test-callback-runtime:
	@mkdir -p $(OBJ_DIR)
	$(CC) $(CFLAGS) -pthread -o $(OBJ_DIR)/test_callback_runtime \
		tests/nanovm/test_callback_runtime.c src/runtime/callback_runtime.c $(LDFLAGS)
	@$(OBJ_DIR)/test_callback_runtime
	$(CC) $(CFLAGS) -pthread -o $(OBJ_DIR)/test_callback_failures \
		tests/nanovm/test_callback_failures.c $(LDFLAGS)
	@$(OBJ_DIR)/test_callback_failures

.PHONY: test-array-abi-loader
.PHONY: test-native-array-abi
test-native-array-abi: $(COMPILER_C)
	python3 -m unittest tests.test_native_array_abi

.PHONY: test-selfhost-array-abi
test-selfhost-array-abi: bootstrap3
	NANO_TEST_SELFHOST=1 NANO_TEST_NATIVE_COMPILER=$(NANOC_STAGE2) python3 -m unittest tests.test_native_array_abi

test-array-abi-loader:
	python3 -m unittest tests.test_array_abi_loader

test-vm-ffi: test-array-abi-loader $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -fPIC $(if $(filter Darwin,$(UNAME_S)),-dynamiclib,-shared) -pthread tests/nanovm/ffi_callback_fixture.c -o obj/ffi_callback_fixture.so $(LDFLAGS)
	$(CC) $(CFLAGS) -pthread tests/nanovm/test_retained_image_failure.c $(OBJ_DIR)/runtime/module_build_dir.o -o obj/test_retained_image_failure $(LDFLAGS)
	@obj/test_retained_image_failure
	$(CC) $(CFLAGS) -fPIC $(if $(filter Darwin,$(UNAME_S)),-dynamiclib,-shared) -DARTIFACT_ANSWER=42 tests/nanovm/ffi_artifact_fixture.c -o obj/ffi_artifact_first.so $(LDFLAGS)
	$(CC) $(CFLAGS) -fPIC $(if $(filter Darwin,$(UNAME_S)),-dynamiclib,-shared) -DARTIFACT_ANSWER=43 tests/nanovm/ffi_artifact_identity_fixture.c -o obj/ffi_artifact_second.so $(LDFLAGS)
	$(CC) $(CFLAGS) tests/nanovm/test_artifact_load.c -o obj/test_artifact_load $(LDFLAGS) $(if $(filter Linux,$(UNAME_S)),-ldl,)
	@obj/test_artifact_load obj/ffi_artifact_first.so obj/ffi_artifact_second.so
	@echo "Running vm_ffi unit tests..."
	$(CC) $(CFLAGS) -I$(NANOVM_DIR) -I$(NANOISA_DIR) -o tests/nanovm/test_vm_ffi \
		tests/nanovm/test_vm_ffi.c $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) \
		$(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@./tests/nanovm/test_vm_ffi
	@rm -f tests/nanovm/test_vm_ffi

.PHONY: test-vm-path-normalize-sanitizers
test-vm-path-normalize-sanitizers: $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -fsanitize=address,undefined -fno-sanitize-recover=all -I$(NANOVM_DIR) -I$(NANOISA_DIR) -o $(OBJ_DIR)/test_vm_path_normalize \
		tests/nanovm/test_vm_ffi.c src/nanovm/vm_ffi.c $(filter-out $(OBJ_DIR)/nanovm/vm_ffi.o,$(NANOVM_OBJECTS)) \
		$(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	NANO_TEST_PATH_ALIASES_ONLY=1 ASAN_OPTIONS=detect_leaks=$(if $(filter Darwin,$(UNAME_S)),0,1) $(OBJ_DIR)/test_vm_path_normalize

.PHONY: test-wrapper-gen
test-wrapper-gen: nano_virt $(NANOVIRT_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(OBJ_DIR)/nanovm/vmd_protocol.o $(OBJ_DIR)/nanovm/vmd_client.o
	@echo "Running wrapper_gen unit tests..."
	$(CC) $(CFLAGS) -I$(NANOVIRT_DIR) -I$(NANOVM_DIR) -I$(NANOISA_DIR) -o tests/nanovirt/test_wrapper_gen \
		tests/nanovirt/test_wrapper_gen.c $(NANOVIRT_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) \
		$(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@./tests/nanovirt/test_wrapper_gen
	@rm -f tests/nanovirt/test_wrapper_gen
	@python3 -m unittest tests.test_wrapper_publication

.PHONY: test-wrapper-packaged-interpreter
test-wrapper-packaged-interpreter: nano_virt
	@python3 -m unittest tests.test_wrapper_packaged_interpreter
test-units: test-wrapper-packaged-interpreter

# ── NanoVM Daemon (vmd) objects ───────────────────────────────────────────────
VMD_SOURCES = $(NANOVM_DIR)/vmd_protocol.c $(NANOVM_DIR)/vmd_client.c $(NANOVM_DIR)/vmd_server.c
VMD_OBJECTS = $(patsubst $(NANOVM_DIR)/%.c,$(OBJ_DIR)/nanovm/%.o,$(VMD_SOURCES))

nano_vm: $(BIN_DIR)/nano_vm

$(BIN_DIR)/nano_vm: $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(OBJ_DIR)/nanovm/vmd_protocol.o $(OBJ_DIR)/nanovm/vmd_client.o $(OBJ_DIR)/nanovm/main.o $(FILE_CLI_OBJECT) $(FILE_PUBLIC_LIBRARY) lib/libnano_socket_runtime.a lib/libnano_services_runtime.a lib/libnano_websocket_runtime.a | bin
	$(CC) $(CFLAGS) -o $@ $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) \
		$(OBJ_DIR)/nanovm/vmd_protocol.o $(OBJ_DIR)/nanovm/vmd_client.o \
		$(OBJ_DIR)/nanovm/main.o $(FILE_CLI_OBJECT) $(FILE_PUBLIC_LIBRARY) lib/libnano_socket_runtime.a lib/libnano_services_runtime.a lib/libnano_websocket_runtime.a $(LDFLAGS) $(EXPORT_DYNAMIC_LDFLAGS)

nano_vmd: $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(VMD_OBJECTS) $(OBJ_DIR)/nanovm/vmd_main.o | bin
	$(CC) $(CFLAGS) -o bin/$@ $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) \
		$(VMD_OBJECTS) $(OBJ_DIR)/nanovm/vmd_main.o $(LDFLAGS) -lpthread

$(OBJ_DIR)/nanovm/main.o: $(NANOVM_DIR)/main.c $(NANOVM_DIR)/vm.h $(NANOVM_DIR)/vm_ffi.h $(NANOVM_DIR)/vmd_client.h | $(OBJ_DIR)/nanovm
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJ_DIR)/nanovm/vmd_main.o: $(NANOVM_DIR)/vmd_main.c $(NANOVM_DIR)/vmd_server.h | $(OBJ_DIR)/nanovm
	$(CC) $(CFLAGS) -c $< -o $@

# ── Co-Process FFI (nano_cop) ────────────────────────────────────────────────
nano_cop: $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(OBJ_DIR)/nanovm/cop_main.o | bin
	$(CC) $(CFLAGS) -o bin/$@ $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) \
		$(OBJ_DIR)/nanovm/cop_main.o $(LDFLAGS)

$(OBJ_DIR)/nanovm/cop_main.o: $(NANOVM_DIR)/cop_main.c $(NANOVM_DIR)/cop_protocol.h $(NANOVM_DIR)/vm_ffi.h | $(OBJ_DIR)/nanovm
	$(CC) $(CFLAGS) -c $< -o $@

.PHONY: test-nanovm-daemon
.PHONY: test-vmd-socket-path
test-vmd-socket-path: $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(OBJ_DIR)/nanovm/vmd_protocol.o
	$(CC) $(CFLAGS) -UNDEBUG -o $(OBJ_DIR)/test_vmd_socket_path tests/nanovm/test_vmd_socket_path.c \
		$(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(OBJ_DIR)/nanovm/vmd_protocol.o $(LDFLAGS) -pthread
	@$(OBJ_DIR)/test_vmd_socket_path

test-nanovm-daemon: nano_virt nano_vm nano_vmd test-vmd-server test-daemon-gate
	@echo "Running NanoVM daemon integration tests..."
	@scripts/test_nanovm_daemon.sh

.PHONY: test-vmd-server
test-vmd-server: test-vmd-socket-path test-vmd-path-config

.PHONY: test-vmd-path-config
test-vmd-path-config:
	@mkdir -p $(OBJ_DIR)
	$(CC) $(CFLAGS) -UNDEBUG -o $(OBJ_DIR)/test_vmd_path_config \
		tests/nanovm/test_vmd_path_config.c $(SRC_DIR)/nanovm/vmd_protocol.c $(SRC_DIR)/nanovm/vmd_client.c
	@$(OBJ_DIR)/test_vmd_path_config

.PHONY: test-daemon-gate
test-daemon-gate:
	@python3 -m unittest tests.test_daemon_gate

.PHONY: test-selfhost-returned-calls
test-selfhost-returned-calls: bootstrap3
	@python3 -m unittest tests.test_selfhost_returned_calls tests.test_selfhost_function_values

.PHONY: test-selfhost-rejection-gate
test-selfhost-rejection-gate:
	@python3 -m unittest -v tests.test_selfhost_rejection_gate

.PHONY: test-selfhost-map-types
test-selfhost-map-types: bootstrap3
	@python3 -m unittest tests.test_selfhost_map_types

.PHONY: test-selfhost-array-compatibility
test-selfhost-array-compatibility: bootstrap3
	@python3 -m unittest tests.test_selfhost_array_compatibility

test-units: test-selfhost-array-compatibility test-selfhost-map-types test-selfhost-map-results test-selfhost-returned-calls test-selfhost-rejection-gate

.PHONY: test-selfhost-byte-array-identity
test-selfhost-byte-array-identity:
	@python3 -m unittest -v tests.test_selfhost_byte_array_identity

test-units: test-selfhost-byte-array-identity

.PHONY: test-nanovm-integration
test-nanovm-integration: nano_vm nano_virt nano_vmd nano_cop
	@echo "Running NanoVM end-to-end integration tests..."
	@scripts/test_nanovm_integration.sh

.PHONY: test-cop-lifecycle test-cop-lifecycle-harness
$(OBJ_DIR)/test_cop_lifecycle: tests/nanovm/test_cop_lifecycle.c $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	@mkdir -p $(OBJ_DIR)
	$(CC) $(CFLAGS) -I$(NANOVM_DIR) -I$(NANOISA_DIR) -o $@ \
		tests/nanovm/test_cop_lifecycle.c $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) \
		$(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)

test-cop-lifecycle-harness:
	@python3 -m unittest -v tests.test_cop_lifecycle_gate

test-units: test-cop-lifecycle-harness

test-cop-lifecycle: nano_vm nano_virt nano_vmd nano_cop $(OBJ_DIR)/test_cop_lifecycle
	@echo "Running co-process lifecycle tests..."
	@scripts/test_cop_lifecycle.sh

# Differential testing: Coq-extracted reference interpreter vs NanoVM
.PHONY: test-differential
test-differential: nano_virt
	@echo ""
	@echo "=========================================="
	@echo "Differential Testing: Coq Reference vs VM"
	@echo "=========================================="
	@scripts/test_differential.sh

# Backend-agnostic test suite: run all .nano tests through NanoVM
.PHONY: test-vm test-daemon
test-vm: nano_vm nano_virt
	@echo ""
	@echo "=========================================="
	@echo "Running Test Suite (NanoVM backend)"
	@echo "=========================================="
	@NANOLANG_BACKEND=vm ./tests/run_all_tests.sh

test-daemon: nano_vm nano_virt nano_vmd
	@echo ""
	@echo "=========================================="
	@echo "Running Test Suite (NanoVM daemon backend)"
	@echo "=========================================="
	@NANOLANG_BACKEND=daemon ./tests/run_all_tests.sh

# ── NanoVirt (Compiler Backend) ──────────────────────────────────────────────
NANOVIRT_DIR = $(SRC_DIR)/nanovirt
NANOVIRT_SOURCES = $(NANOVIRT_DIR)/codegen.c $(NANOVIRT_DIR)/wrapper_gen.c $(NANOVIRT_DIR)/shadow_runner.c
NANOVIRT_OBJECTS = $(patsubst $(NANOVIRT_DIR)/%.c,$(OBJ_DIR)/nanovirt/%.o,$(NANOVIRT_SOURCES))

$(OBJ_DIR)/nanovirt/codegen.o: $(NANOVIRT_DIR)/ordinary_authority.inc $(NANOISA_DIR)/record_map_publication.h

$(OBJ_DIR)/nanovirt/%.o: $(NANOVIRT_DIR)/%.c $(NANOVIRT_DIR)/codegen.h $(NANOVIRT_DIR)/wrapper_gen.h | $(OBJ_DIR)/nanovirt
	$(CC) $(CFLAGS) -c $< -o $@

# I retain the same optional OpenSSL library directory as my compiler link,
# including when callers override CFLAGS or LDFLAGS.
WRAPPER_INSTRUMENT_FLAGS = $(sort $(filter -fsanitize=% -fprofile-arcs -ftest-coverage --coverage,$(CFLAGS) $(LDFLAGS)))
$(OBJ_DIR)/nanovirt/wrapper_gen.o: $(NANOVIRT_DIR)/wrapper_gen.c $(NANOVIRT_DIR)/wrapper_gen.h $(SRC_DIR)/shell_path.h Makefile.gnu | $(OBJ_DIR)/nanovirt
	$(CC) $(CFLAGS) $(if $(OPENSSL_PREFIX),-DNANO_WRAPPER_CRYPTO_DIR='"$(OPENSSL_PREFIX)/lib"') -DNANO_WRAPPER_INSTRUMENT_FLAGS='"$(WRAPPER_INSTRUMENT_FLAGS)"' -c $< -o $@

$(OBJ_DIR)/nanovirt:
	mkdir -p $(OBJ_DIR)/nanovirt

# I check repeated VM effect unwinds separately from compiler allocation
# lifetimes, so the runtime harness can run with LeakSanitizer enabled.
.PHONY: test-vm-effect-ownership
test-vm-effect-ownership: nano_virt
	ASAN_OPTIONS=detect_leaks=0 ./bin/nano_virt tests/nanovirt/fixtures/effect_owned_strings.nano --emit-nvm -o $(OBJ_DIR)/effect_owned_strings.nvm
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_effect_ownership tests/nanovm/test_effect_ownership.c \
		$(NANOVIRT_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	$(OBJ_DIR)/test_effect_ownership $(OBJ_DIR)/effect_owned_strings.nvm

test-units: test-vm-effect-ownership

.PHONY: test-nanovirt
$(OBJ_DIR)/list_free_observer: tests/nanovm/list_free_observer.c $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

.PHONY: test-nanoisa-list-free
test-nanoisa-list-free: nano_virt nano_vm nanoisa_dump nvm2c $(BIN_DIR)/nanoc_c $(OBJ_DIR)/list_free_observer
	python3 -m unittest -v tests.test_nanoisa_list_free

test-units: test-nanoisa-list-free

test-nanovirt: $(NANOVIRT_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	@echo "Running NanoVirt codegen tests..."
	@$(CC) $(CFLAGS) -o tests/nanovirt/test_codegen \
		tests/nanovirt/test_codegen.c $(NANOVIRT_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) \
		$(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@./tests/nanovirt/test_codegen
	@rm -f tests/nanovirt/test_codegen

$(OBJ_DIR)/nanovirt/codegen_contract_allocation.o: $(NANOVIRT_DIR)/codegen.c $(NANOVIRT_DIR)/codegen.h $(NANOVIRT_DIR)/borrow_codegen.inc $(NANOVIRT_DIR)/borrow_effect_codegen.inc | $(OBJ_DIR)/nanovirt
	$(CC) $(CFLAGS) -DNANOVIRT_TEST_CONTRACT_REALLOC -c $< -o $@

.PHONY: test-borrow-contract-allocation
test-borrow-contract-allocation: $(OBJ_DIR)/nanovirt/codegen_contract_allocation.o $(filter-out $(OBJ_DIR)/nanovirt/codegen.o,$(NANOVIRT_OBJECTS)) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_borrow_contract_allocation \
		tests/nanovirt/test_borrow_contract_allocation.c $(OBJ_DIR)/nanovirt/codegen_contract_allocation.o \
		$(filter-out $(OBJ_DIR)/nanovirt/codegen.o,$(NANOVIRT_OBJECTS)) $(NANOVM_OBJECTS) \
		$(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	$(OBJ_DIR)/test_borrow_contract_allocation
	rm -f $(OBJ_DIR)/test_borrow_contract_allocation

test-units: test-borrow-contract-allocation

nano_virt: $(BIN_DIR)/nano_virt

$(BIN_DIR)/nano_virt: $(NANOVIRT_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(OBJ_DIR)/nanovirt/main.o $(SERVICE_DRIVER_OBJECTS) $(FILE_PUBLIC_LIBRARY) lib/libnano_socket_runtime.a lib/libnano_services_runtime.a lib/libnano_websocket_runtime.a | bin
	$(CC) $(CFLAGS) -o $@ $(NANOVIRT_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) \
		$(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(OBJ_DIR)/nanovirt/main.o $(SERVICE_DRIVER_OBJECTS) $(FILE_PUBLIC_LIBRARY) lib/libnano_socket_runtime.a lib/libnano_services_runtime.a lib/libnano_websocket_runtime.a $(LDFLAGS)

$(OBJ_DIR)/nanovirt/main.o: $(NANOVIRT_DIR)/main.c $(NANOVIRT_DIR)/codegen.h | $(OBJ_DIR)/nanovirt
	$(CC) $(CFLAGS) -c $< -o $@

# Unit tests for C components
.PHONY: test-optimizer
test-optimizer: stage1
	@echo "Running optimizer unit tests..."
	$(CC) $(CFLAGS) -o tests/test_optimizer tests/test_optimizer.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@./tests/test_optimizer
	@rm -f tests/test_optimizer

.PHONY: test-diagnostics
test-diagnostics: stage1
	@echo "Running diagnostics unit tests..."
	$(CC) $(CFLAGS) -o tests/test_diagnostics tests/test_diagnostics.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@./tests/test_diagnostics
	@rm -f tests/test_diagnostics

.PHONY: test-checker-metadata-ownership
test-checker-metadata-ownership: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_checker_metadata_ownership tests/test_checker_metadata_ownership.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(OBJ_DIR)/test_checker_metadata_ownership

.PHONY: test-module-metadata
test-module-metadata: stage1 nano_virt nano_vm $(OBJ_DIR)/test_module_generation_probe test-generated-list-metadata
	@echo "Running module metadata unit tests..."
	$(CC) $(CFLAGS) -o tests/test_module_builder_paths tests/test_module_builder_paths.c
	@./tests/test_module_builder_paths
	@rm -f tests/test_module_builder_paths
	@python3 -m unittest tests.test_module_signature_metadata
	@python3 -m unittest tests.test_module_cache_publication.ModuleCachePublication.test_foreign_compiler_paths_are_literal
	$(CC) $(CFLAGS) -o tests/test_module_metadata tests/test_module_metadata.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@./tests/test_module_metadata
	@rm -f tests/test_module_metadata

.PHONY: test-generated-list-metadata
test-generated-list-metadata: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -Dmalloc=nano_metadata_poison_malloc -c src/env.c -o $(OBJ_DIR)/env_metadata_poison.o
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_generated_list_metadata tests/test_generated_list_metadata.c $(filter-out $(OBJ_DIR)/env.o,$(COMMON_OBJECTS)) $(OBJ_DIR)/env_metadata_poison.o $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(OBJ_DIR)/test_generated_list_metadata

.PHONY: test-type-infer
test-type-infer: stage1
	@echo "Running type inference unit tests..."
	$(CC) $(CFLAGS) -o tests/test_type_infer tests/test_type_infer.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@./tests/test_type_infer
	@rm -f tests/test_type_infer

.PHONY: test-coroutine-scheduler
test-coroutine-scheduler: stage1
	@echo "Running coroutine scheduler unit tests..."
	$(CC) $(CFLAGS) -o tests/test_coroutine_scheduler tests/test_coroutine_scheduler.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@./tests/test_coroutine_scheduler
	@rm -f tests/test_coroutine_scheduler

.PHONY: test-eval
.PHONY: test-eval-callable-lifetimes
test-eval-callable-lifetimes: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(OBJ_DIR)/test_interpreter_ffi_native.so $(OBJ_DIR)/eval_io_faults.o $(OBJ_DIR)/eval_frame_metadata_test.o $(OBJ_DIR)/env_frame_metadata_test.o
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_eval_callable_lifetimes tests/test_eval_callable_lifetimes.c $(filter-out $(OBJ_DIR)/eval.o $(OBJ_DIR)/env.o $(OBJ_DIR)/eval/eval_io.o,$(COMMON_OBJECTS)) $(OBJ_DIR)/eval_frame_metadata_test.o $(OBJ_DIR)/env_frame_metadata_test.o $(OBJ_DIR)/eval_io_faults.o $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(OBJ_DIR)/test_eval_callable_lifetimes

test-units: test-eval-callable-lifetimes

.PHONY: test-eval-callable-record-escape
test-eval-callable-record-escape: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(OBJ_DIR)/test_interpreter_ffi_native.so $(OBJ_DIR)/eval_io_faults.o $(OBJ_DIR)/eval_frame_metadata_test.o $(OBJ_DIR)/env_frame_metadata_test.o
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_eval_callable_record_escape tests/test_eval_callable_record_escape.c $(filter-out $(OBJ_DIR)/eval.o $(OBJ_DIR)/env.o $(OBJ_DIR)/eval/eval_io.o,$(COMMON_OBJECTS)) $(OBJ_DIR)/eval_frame_metadata_test.o $(OBJ_DIR)/env_frame_metadata_test.o $(OBJ_DIR)/eval_io_faults.o $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(OBJ_DIR)/test_eval_callable_record_escape

test-units: test-eval-callable-record-escape

.PHONY: test-eval-callable-expression-ownership
test-eval-callable-expression-ownership: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(OBJ_DIR)/test_interpreter_ffi_native.so $(OBJ_DIR)/eval_io_faults.o $(OBJ_DIR)/eval_frame_metadata_test.o $(OBJ_DIR)/env_frame_metadata_test.o
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_eval_callable_expression_ownership tests/test_eval_callable_expression_ownership.c $(filter-out $(OBJ_DIR)/eval.o $(OBJ_DIR)/env.o $(OBJ_DIR)/eval/eval_io.o,$(COMMON_OBJECTS)) $(OBJ_DIR)/eval_frame_metadata_test.o $(OBJ_DIR)/env_frame_metadata_test.o $(OBJ_DIR)/eval_io_faults.o $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(OBJ_DIR)/test_eval_callable_expression_ownership

test-units: test-eval-callable-expression-ownership

.PHONY: test-env-borrowed-values
test-env-borrowed-values: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(OBJ_DIR)/test_interpreter_ffi_native.so $(OBJ_DIR)/eval_io_faults.o $(OBJ_DIR)/eval_frame_metadata_test.o $(OBJ_DIR)/env_frame_metadata_test.o
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_env_borrowed_values tests/test_env_borrowed_values.c $(filter-out $(OBJ_DIR)/eval.o $(OBJ_DIR)/env.o $(OBJ_DIR)/eval/eval_io.o,$(COMMON_OBJECTS)) $(OBJ_DIR)/eval_frame_metadata_test.o $(OBJ_DIR)/env_frame_metadata_test.o $(OBJ_DIR)/eval_io_faults.o $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(OBJ_DIR)/test_env_borrowed_values

test-units: test-env-borrowed-values

.PHONY: test-checker-record-parameters
test-checker-record-parameters: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_checker_record_parameters tests/test_checker_record_parameters.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(OBJ_DIR)/test_checker_record_parameters

test-units: test-checker-record-parameters

.PHONY: test-eval-record-binding-ownership
test-eval-record-binding-ownership: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(OBJ_DIR)/test_interpreter_ffi_native.so $(OBJ_DIR)/eval_io_faults.o $(OBJ_DIR)/eval_frame_metadata_test.o $(OBJ_DIR)/env_frame_metadata_test.o
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_eval_record_binding_ownership tests/test_eval_record_binding_ownership.c $(filter-out $(OBJ_DIR)/eval.o $(OBJ_DIR)/env.o $(OBJ_DIR)/eval/eval_io.o,$(COMMON_OBJECTS)) $(OBJ_DIR)/eval_frame_metadata_test.o $(OBJ_DIR)/env_frame_metadata_test.o $(OBJ_DIR)/eval_io_faults.o $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(OBJ_DIR)/test_eval_record_binding_ownership

test-units: test-eval-record-binding-ownership

.PHONY: test-eval-value-journal
test-eval-value-journal: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(OBJ_DIR)/test_interpreter_ffi_native.so $(OBJ_DIR)/eval_io_faults.o $(OBJ_DIR)/eval_frame_metadata_test.o $(OBJ_DIR)/env_frame_metadata_test.o
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_eval_value_journal tests/test_eval_value_journal.c $(filter-out $(OBJ_DIR)/eval.o $(OBJ_DIR)/env.o $(OBJ_DIR)/eval/eval_io.o,$(COMMON_OBJECTS)) $(OBJ_DIR)/eval_frame_metadata_test.o $(OBJ_DIR)/env_frame_metadata_test.o $(OBJ_DIR)/eval_io_faults.o $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(OBJ_DIR)/test_eval_value_journal

test-units: test-eval-value-journal

.PHONY: test-eval-hashmap-ownership
test-eval-hashmap-ownership: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(OBJ_DIR)/test_interpreter_ffi_native.so $(OBJ_DIR)/eval_io_faults.o $(OBJ_DIR)/eval_frame_metadata_test.o $(OBJ_DIR)/env_frame_metadata_test.o
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_eval_hashmap_ownership tests/test_eval_hashmap_ownership.c $(filter-out $(OBJ_DIR)/eval.o $(OBJ_DIR)/env.o $(OBJ_DIR)/eval/eval_io.o,$(COMMON_OBJECTS)) $(OBJ_DIR)/eval_frame_metadata_test.o $(OBJ_DIR)/env_frame_metadata_test.o $(OBJ_DIR)/eval_io_faults.o $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(OBJ_DIR)/test_eval_hashmap_ownership

test-units: test-eval-hashmap-ownership

.PHONY: test-env-shared-values
test-env-shared-values: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(OBJ_DIR)/test_interpreter_ffi_native.so $(OBJ_DIR)/eval_io_faults.o $(OBJ_DIR)/eval_frame_metadata_test.o $(OBJ_DIR)/env_frame_metadata_test.o
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_env_shared_values tests/test_env_shared_values.c $(filter-out $(OBJ_DIR)/eval.o $(OBJ_DIR)/env.o $(OBJ_DIR)/eval/eval_io.o,$(COMMON_OBJECTS)) $(OBJ_DIR)/eval_frame_metadata_test.o $(OBJ_DIR)/env_frame_metadata_test.o $(OBJ_DIR)/eval_io_faults.o $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(OBJ_DIR)/test_env_shared_values

test-units: test-env-shared-values

.PHONY: test-journal-resource-storage
test-journal-resource-storage: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_journal_resource_storage tests/test_journal_resource_storage.c $(filter-out $(OBJ_DIR)/env.o,$(COMMON_OBJECTS)) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(OBJ_DIR)/test_journal_resource_storage

test-units: test-journal-resource-storage

.PHONY: test-eval-result-lifetime
test-eval-result-lifetime: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(OBJ_DIR)/test_interpreter_ffi_native.so $(OBJ_DIR)/eval_io_faults.o $(OBJ_DIR)/eval_frame_metadata_test.o $(OBJ_DIR)/env_frame_metadata_test.o
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_eval_result_lifetime tests/test_eval_result_lifetime.c $(filter-out $(OBJ_DIR)/eval.o $(OBJ_DIR)/env.o $(OBJ_DIR)/eval/eval_io.o,$(COMMON_OBJECTS)) $(OBJ_DIR)/eval_frame_metadata_test.o $(OBJ_DIR)/env_frame_metadata_test.o $(OBJ_DIR)/eval_io_faults.o $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(OBJ_DIR)/test_eval_result_lifetime

test-units: test-eval-result-lifetime

.PHONY: test-eval-cross-environment-context test-eval-cross-environment-lifetime
test-eval-cross-environment-context: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(OBJ_DIR)/test_interpreter_ffi_native.so $(OBJ_DIR)/eval_io_faults.o $(OBJ_DIR)/eval_frame_metadata_test.o $(OBJ_DIR)/env_frame_metadata_test.o
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_eval_cross_environment tests/test_eval_cross_environment.c $(filter-out $(OBJ_DIR)/eval.o $(OBJ_DIR)/env.o $(OBJ_DIR)/eval/eval_io.o,$(COMMON_OBJECTS)) $(OBJ_DIR)/eval_frame_metadata_test.o $(OBJ_DIR)/env_frame_metadata_test.o $(OBJ_DIR)/eval_io_faults.o $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(OBJ_DIR)/test_eval_cross_environment 4
	@$(OBJ_DIR)/test_eval_cross_environment 5
	@$(OBJ_DIR)/test_eval_cross_environment 6
	@$(OBJ_DIR)/test_eval_cross_environment 8
	@$(OBJ_DIR)/test_eval_cross_environment 9

# I require the complete foreign-handler lifetime control alongside its
# context prerequisites, including public C returns and post-handler stores.
test-eval-cross-environment-lifetime: test-eval-cross-environment-context
	@$(OBJ_DIR)/test_eval_cross_environment

test-units: test-eval-cross-environment-lifetime

.PHONY: test-eval-carrier-heap
test-eval-carrier-heap:
	@mkdir -p $(OBJ_DIR)
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_eval_carrier_heap tests/test_eval_carrier_heap.c $(SRC_DIR)/eval/carrier_heap.c $(LDFLAGS)
	$(OBJ_DIR)/test_eval_carrier_heap
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_eval_carrier_heap_faults tests/test_eval_carrier_heap_faults.c $(LDFLAGS)
	$(OBJ_DIR)/test_eval_carrier_heap_faults
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_eval_carrier_heap_compaction tests/test_eval_carrier_heap_compaction.c $(LDFLAGS)
	$(OBJ_DIR)/test_eval_carrier_heap_compaction

test-units: test-eval-carrier-heap

.PHONY: test-env-generated-list-metadata
test-env-generated-list-metadata: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_env_generated_list_metadata tests/test_env_generated_list_metadata.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	$(OBJ_DIR)/test_env_generated_list_metadata

test-units: test-env-generated-list-metadata

.PHONY: test-cstr-substring-bounds
test-cstr-substring-bounds:
	python3 -m unittest -v tests.test_cstr_substring_bounds

test-units: test-cstr-substring-bounds

.PHONY: test-eval-string-buffer-failures
test-eval-string-buffer-failures: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(OBJ_DIR)/runtime_nl_string_faults.o
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_eval_string_buffer_failures tests/test_eval_string_buffer_failures.c $(COMMON_OBJECTS) $(filter-out $(OBJ_DIR)/runtime/nl_string.o,$(RUNTIME_OBJECTS)) $(OBJ_DIR)/runtime_nl_string_faults.o $(LDFLAGS)
	$(OBJ_DIR)/test_eval_string_buffer_failures

$(OBJ_DIR)/runtime_nl_string_faults.o: src/runtime/nl_string.c src/runtime/nl_string.h Makefile.gnu | $(OBJ_DIR)
	$(CC) $(CFLAGS) -Dmalloc=nano_string_buffer_malloc -c $< -o $@

test-units: test-eval-string-buffer-failures

.PHONY: test-checker-loop-metadata
test-checker-loop-metadata: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_checker_loop_metadata tests/test_checker_loop_metadata.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	$(OBJ_DIR)/test_checker_loop_metadata
	$(OBJ_DIR)/test_checker_loop_metadata --private-runtime

test-units: test-checker-loop-metadata

.PHONY: test-cseed-result-list-payloads
test-cseed-result-list-payloads: $(COMPILER_C)
	NANO_CSEED_PAYLOAD_COMPILER="$(abspath $(COMPILER_C))" python3 -m unittest tests.test_cseed_result_list_payloads -v

.PHONY: test-record-list-iteration
test-record-list-iteration: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(OBJ_DIR)/test_interpreter_ffi_native.so $(OBJ_DIR)/eval_io_faults.o $(OBJ_DIR)/eval_frame_metadata_test.o $(OBJ_DIR)/env_frame_metadata_test.o
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_record_list_iteration tests/test_record_list_iteration.c $(filter-out $(OBJ_DIR)/eval.o $(OBJ_DIR)/env.o $(OBJ_DIR)/eval/eval_io.o,$(COMMON_OBJECTS)) $(OBJ_DIR)/eval_frame_metadata_test.o $(OBJ_DIR)/env_frame_metadata_test.o $(OBJ_DIR)/eval_io_faults.o $(RUNTIME_OBJECTS) $(LDFLAGS)
	$(OBJ_DIR)/test_record_list_iteration
	$(OBJ_DIR)/test_record_list_iteration --runtime

test-units: test-record-list-iteration

.PHONY: test-eval-string-reference-mode
test-eval-string-reference-mode: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(OBJ_DIR)/test_interpreter_ffi_native.so $(OBJ_DIR)/eval_io_faults.o $(OBJ_DIR)/eval_frame_metadata_test.o $(OBJ_DIR)/env_frame_metadata_test.o
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_eval_string_reference_mode tests/test_eval_string_reference_mode.c $(filter-out $(OBJ_DIR)/eval.o $(OBJ_DIR)/env.o $(OBJ_DIR)/eval/eval_io.o,$(COMMON_OBJECTS)) $(OBJ_DIR)/eval_frame_metadata_test.o $(OBJ_DIR)/env_frame_metadata_test.o $(OBJ_DIR)/eval_io_faults.o $(RUNTIME_OBJECTS) $(LDFLAGS)
	$(OBJ_DIR)/test_eval_string_reference_mode
	$(OBJ_DIR)/test_eval_string_reference_mode --full

test-units: test-eval-string-reference-mode

.PHONY: test-eval-carrier-string-scopes
test-eval-carrier-string-scopes: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(OBJ_DIR)/test_interpreter_ffi_native.so $(OBJ_DIR)/eval_io_faults.o $(OBJ_DIR)/eval_frame_metadata_test.o $(OBJ_DIR)/env_frame_metadata_test.o
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_eval_carrier_string_scopes tests/test_eval_carrier_string_scopes.c $(filter-out $(OBJ_DIR)/eval.o $(OBJ_DIR)/env.o $(OBJ_DIR)/eval/eval_io.o,$(COMMON_OBJECTS)) $(OBJ_DIR)/eval_frame_metadata_test.o $(OBJ_DIR)/env_frame_metadata_test.o $(OBJ_DIR)/eval_io_faults.o $(RUNTIME_OBJECTS) $(LDFLAGS)
	$(OBJ_DIR)/test_eval_carrier_string_scopes

test-units: test-eval-carrier-string-scopes

.PHONY: test-eval-carrier-collection-scratch
test-eval-carrier-collection-scratch: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_eval_carrier_collection_scratch tests/test_eval_carrier_collection_scratch.c $(filter-out $(OBJ_DIR)/eval/carrier_runtime.o,$(COMMON_OBJECTS)) $(RUNTIME_OBJECTS) $(LDFLAGS)
	$(OBJ_DIR)/test_eval_carrier_collection_scratch

test-units: test-eval-carrier-collection-scratch

.PHONY: test-eval-carrier-native-bytes
test-eval-carrier-native-bytes: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(OBJ_DIR)/test_interpreter_ffi_native.so $(OBJ_DIR)/eval_io_faults.o $(OBJ_DIR)/eval_frame_metadata_test.o $(OBJ_DIR)/env_frame_metadata_test.o
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_eval_carrier_native_bytes tests/test_eval_carrier_native_bytes.c $(filter-out $(OBJ_DIR)/eval.o $(OBJ_DIR)/env.o $(OBJ_DIR)/eval/eval_io.o,$(COMMON_OBJECTS)) $(OBJ_DIR)/eval_frame_metadata_test.o $(OBJ_DIR)/env_frame_metadata_test.o $(OBJ_DIR)/eval_io_faults.o $(RUNTIME_OBJECTS) $(LDFLAGS)
	$(OBJ_DIR)/test_eval_carrier_native_bytes

test-units: test-eval-carrier-native-bytes

.PHONY: test-eval-carrier-active-roots
test-eval-carrier-active-roots: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(OBJ_DIR)/test_interpreter_ffi_native.so $(OBJ_DIR)/eval_io_faults.o $(OBJ_DIR)/eval_frame_metadata_test.o $(OBJ_DIR)/env_frame_metadata_test.o
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_eval_carrier_active_roots tests/test_eval_carrier_active_roots.c $(filter-out $(OBJ_DIR)/eval.o $(OBJ_DIR)/env.o $(OBJ_DIR)/eval/eval_io.o,$(COMMON_OBJECTS)) $(OBJ_DIR)/eval_frame_metadata_test.o $(OBJ_DIR)/env_frame_metadata_test.o $(OBJ_DIR)/eval_io_faults.o $(RUNTIME_OBJECTS) $(LDFLAGS)
	$(OBJ_DIR)/test_eval_carrier_active_roots

test-units: test-eval-carrier-active-roots

.PHONY: test-eval-carrier-values
test-eval-carrier-values: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(OBJ_DIR)/eval_carrier_heap_allocations.o $(OBJ_DIR)/eval_carrier_values_allocations.o
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_eval_carrier_values tests/test_eval_carrier_values.c $(filter-out $(OBJ_DIR)/eval/carrier_heap.o $(OBJ_DIR)/eval/carrier_values.o,$(COMMON_OBJECTS)) $(RUNTIME_OBJECTS) $(OBJ_DIR)/eval_carrier_heap_allocations.o $(OBJ_DIR)/eval_carrier_values_allocations.o $(LDFLAGS)
	$(OBJ_DIR)/test_eval_carrier_values

$(OBJ_DIR)/eval_carrier_heap_allocations.o: src/eval/carrier_heap.c src/eval/carrier_heap.h tests/support/carrier_value_allocations.h Makefile.gnu | $(OBJ_DIR)
	$(CC) $(CFLAGS) -include tests/support/carrier_value_allocations.h -c $< -o $@

$(OBJ_DIR)/eval_carrier_values_allocations.o: src/eval/carrier_values.c src/eval/carrier_values.h src/eval/carrier_heap.h tests/support/carrier_value_allocations.h $(HEADERS) Makefile.gnu | $(OBJ_DIR)
	$(CC) $(CFLAGS) -include tests/support/carrier_value_allocations.h -c $< -o $@

test-units: test-eval-carrier-values

.PHONY: test-eval-legacy-record-lists test-carrier-legacy-list-values
test-eval-legacy-record-lists: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_eval_legacy_record_lists tests/test_eval_legacy_record_lists.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(OBJ_DIR)/test_eval_legacy_record_lists

test-carrier-legacy-list-values: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_carrier_legacy_list_values tests/test_carrier_legacy_list_values.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(OBJ_DIR)/test_carrier_legacy_list_values

test-units: test-eval-legacy-record-lists test-carrier-legacy-list-values

.PHONY: test-eval-scalar-projection-ownership
test-eval-scalar-projection-ownership: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(OBJ_DIR)/test_interpreter_ffi_native.so $(OBJ_DIR)/eval_io_faults.o $(OBJ_DIR)/eval_frame_metadata_test.o $(OBJ_DIR)/env_frame_metadata_test.o
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_eval_scalar_projection_ownership tests/test_eval_scalar_projection_ownership.c $(filter-out $(OBJ_DIR)/eval.o $(OBJ_DIR)/env.o $(OBJ_DIR)/eval/eval_io.o,$(COMMON_OBJECTS)) $(OBJ_DIR)/eval_frame_metadata_test.o $(OBJ_DIR)/env_frame_metadata_test.o $(OBJ_DIR)/eval_io_faults.o $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(OBJ_DIR)/test_eval_scalar_projection_ownership

test-units: test-eval-scalar-projection-ownership

.PHONY: test-eval-scalar-projection-sources
test-eval-scalar-projection-sources: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(OBJ_DIR)/test_interpreter_ffi_native.so $(OBJ_DIR)/eval_io_faults.o $(OBJ_DIR)/eval_frame_metadata_test.o $(OBJ_DIR)/env_frame_metadata_test.o
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_eval_scalar_projection_sources tests/test_eval_scalar_projection_sources.c $(filter-out $(OBJ_DIR)/eval.o $(OBJ_DIR)/env.o $(OBJ_DIR)/eval/eval_io.o,$(COMMON_OBJECTS)) $(OBJ_DIR)/eval_frame_metadata_test.o $(OBJ_DIR)/env_frame_metadata_test.o $(OBJ_DIR)/eval_io_faults.o $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(OBJ_DIR)/test_eval_scalar_projection_sources

test-units: test-eval-scalar-projection-sources


# I observe callable retirement in the carrier destructor for this test only.
$(OBJ_DIR)/carrier_values_frame_metadata_test.o: src/eval/carrier_values.c src/eval/carrier_values.h src/eval/carrier_heap.h tests/support/eval_frame_metadata.h $(HEADERS) Makefile.gnu | $(OBJ_DIR)
	$(CC) $(CFLAGS) $(DEPFLAGS) -include tests/support/eval_frame_metadata.h -c $< -o $@

.PHONY: test-eval-fresh-record-returns
test-eval-fresh-record-returns: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(OBJ_DIR)/test_interpreter_ffi_native.so $(OBJ_DIR)/eval_io_faults.o $(OBJ_DIR)/eval_frame_metadata_test.o $(OBJ_DIR)/env_frame_metadata_test.o $(OBJ_DIR)/carrier_values_frame_metadata_test.o
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_eval_fresh_record_returns tests/test_eval_fresh_record_returns.c $(filter-out $(OBJ_DIR)/eval.o $(OBJ_DIR)/env.o $(OBJ_DIR)/eval/eval_io.o $(OBJ_DIR)/eval/carrier_values.o,$(COMMON_OBJECTS)) $(OBJ_DIR)/eval_frame_metadata_test.o $(OBJ_DIR)/env_frame_metadata_test.o $(OBJ_DIR)/eval_io_faults.o $(OBJ_DIR)/carrier_values_frame_metadata_test.o $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(OBJ_DIR)/test_eval_fresh_record_returns

test-units: test-eval-fresh-record-returns

.PHONY: test-eval-record-call-origins
test-eval-record-call-origins: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(OBJ_DIR)/test_interpreter_ffi_native.so $(OBJ_DIR)/eval_io_faults.o $(OBJ_DIR)/eval_frame_metadata_test.o $(OBJ_DIR)/env_frame_metadata_test.o $(OBJ_DIR)/carrier_values_frame_metadata_test.o
	$(CC) $(CFLAGS) -DNANO_TEST_RECORD_ORIGIN_API -o $(OBJ_DIR)/test_eval_record_call_origins tests/test_eval_record_call_origins.c $(filter-out $(OBJ_DIR)/eval.o $(OBJ_DIR)/env.o $(OBJ_DIR)/eval/eval_io.o $(OBJ_DIR)/eval/carrier_values.o,$(COMMON_OBJECTS)) $(OBJ_DIR)/eval_frame_metadata_test.o $(OBJ_DIR)/env_frame_metadata_test.o $(OBJ_DIR)/eval_io_faults.o $(OBJ_DIR)/carrier_values_frame_metadata_test.o $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(OBJ_DIR)/test_eval_record_call_origins

test-units: test-eval-record-call-origins

.PHONY: test-eval-io-features
test-eval-io-features:
	python3 -m unittest -v tests.test_eval_io_features

test-units: test-eval-io-features

NANO_FRESH_ARGUMENT_EXPECT ?= 1
.PHONY: test-eval-fresh-record-arguments
$(OBJ_DIR)/test_eval_fresh_record_arguments: tests/test_eval_fresh_record_arguments.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(OBJ_DIR)/test_interpreter_ffi_native.so $(OBJ_DIR)/eval_io_faults.o $(OBJ_DIR)/eval_fresh_arguments_test.o $(OBJ_DIR)/env_frame_metadata_test.o $(OBJ_DIR)/carrier_values_frame_metadata_test.o
	$(CC) $(CFLAGS) -DNANO_EXPECT_FRESH_ARGUMENT_ADOPTION=$(NANO_FRESH_ARGUMENT_EXPECT) -o $(OBJ_DIR)/test_eval_fresh_record_arguments tests/test_eval_fresh_record_arguments.c $(filter-out $(OBJ_DIR)/eval.o $(OBJ_DIR)/env.o $(OBJ_DIR)/eval/eval_io.o $(OBJ_DIR)/eval/carrier_values.o,$(COMMON_OBJECTS)) $(OBJ_DIR)/eval_fresh_arguments_test.o $(OBJ_DIR)/env_frame_metadata_test.o $(OBJ_DIR)/eval_io_faults.o $(OBJ_DIR)/carrier_values_frame_metadata_test.o $(RUNTIME_OBJECTS) $(LDFLAGS)

test-eval-fresh-record-arguments: $(OBJ_DIR)/test_eval_fresh_record_arguments
	@python3 -c 'import sys; from tests.native_process import run_captured; r=run_captured([sys.argv[1]],timeout=60); sys.stdout.buffer.write(r.stdout); sys.stderr.buffer.write(r.stderr); sys.exit(r.returncode)' $(OBJ_DIR)/test_eval_fresh_record_arguments

test-units: test-eval-fresh-record-arguments

$(OBJ_DIR)/eval_fresh_arguments_test.o: src/eval.c tests/support/eval_frame_metadata.h src/runtime/binary64_parse.h $(NANOISA_DIR)/binary64_parse.h $(HEADERS) Makefile.gnu | $(OBJ_DIR)
	$(CC) $(CFLAGS) $(DEPFLAGS) -DNANO_TEST_FRESH_RECORD_ARGUMENTS -Dclock_gettime=nano_test_clock_gettime -include tests/support/eval_frame_metadata.h -c $< -o $@

$(OBJ_DIR)/eval_io_faults.o: src/eval/eval_io.c src/eval/eval_io.h src/eval/carrier_runtime.h src/runtime/gc.h src/runtime/file_write.h tests/support/file_write_faults.h Makefile.gnu | $(OBJ_DIR)
	$(CC) $(CFLAGS) -include tests/support/file_write_faults.h -c $< -o $@

$(OBJ_DIR)/eval.o $(OBJ_DIR)/env.o $(OBJ_DIR)/eval_clock_test.o $(OBJ_DIR)/eval_frame_metadata_test.o $(OBJ_DIR)/env_frame_metadata_test.o $(OBJ_DIR)/eval_trace_metadata_test.o: src/eval/carrier_runtime.h src/eval/carrier_values.h src/eval/carrier_heap.h

$(OBJ_DIR)/eval.o $(OBJ_DIR)/eval_clock_test.o $(OBJ_DIR)/eval_frame_metadata_test.o: src/eval/call_arguments.h

# I enable actual tracing only in this observer's evaluator and tracer.
$(OBJ_DIR)/eval_trace_metadata_test.o: src/eval.c src/tracing.h tests/support/eval_frame_metadata.h src/runtime/binary64_parse.h $(NANOISA_DIR)/binary64_parse.h $(HEADERS) Makefile.gnu | $(OBJ_DIR)
	$(CC) $(CFLAGS) $(DEPFLAGS) -DNANO_INTERPRETER -Dtrace_var_set=nano_test_trace_var_set -Dclock_gettime=nano_test_clock_gettime -include tests/support/eval_frame_metadata.h -c $< -o $@

$(OBJ_DIR)/tracing_enabled_test.o: src/tracing.c src/tracing.h $(HEADERS) Makefile.gnu | $(OBJ_DIR)
	$(CC) $(CFLAGS) $(DEPFLAGS) -DNANO_INTERPRETER -c $< -o $@

.PHONY: test-eval-assignment-tracing
test-eval-assignment-tracing: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(OBJ_DIR)/test_interpreter_ffi_native.so $(OBJ_DIR)/eval_io_faults.o $(OBJ_DIR)/eval_trace_metadata_test.o $(OBJ_DIR)/env_frame_metadata_test.o $(OBJ_DIR)/tracing_enabled_test.o
	$(CC) $(CFLAGS) -DNANO_INTERPRETER -o $(OBJ_DIR)/test_eval_assignment_tracing tests/test_eval_assignment_tracing.c $(filter-out $(OBJ_DIR)/tracing.o $(OBJ_DIR)/eval.o $(OBJ_DIR)/env.o $(OBJ_DIR)/eval/eval_io.o,$(COMMON_OBJECTS)) $(OBJ_DIR)/eval_trace_metadata_test.o $(OBJ_DIR)/env_frame_metadata_test.o $(OBJ_DIR)/eval_io_faults.o $(OBJ_DIR)/tracing_enabled_test.o $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(OBJ_DIR)/test_eval_assignment_tracing

test-units: test-eval-assignment-tracing

$(OBJ_DIR)/eval_clock_test.o: src/eval.c src/runtime/binary64_parse.h $(NANOISA_DIR)/binary64_parse.h $(HEADERS) Makefile.gnu | $(OBJ_DIR)
	$(CC) $(CFLAGS) $(DEPFLAGS) -Dclock_gettime=nano_test_clock_gettime -c $< -o $@

$(OBJ_DIR)/eval_frame_metadata_test.o: src/eval.c tests/support/eval_frame_metadata.h src/runtime/binary64_parse.h $(NANOISA_DIR)/binary64_parse.h $(HEADERS) Makefile.gnu | $(OBJ_DIR)
	$(CC) $(CFLAGS) $(DEPFLAGS) -Dclock_gettime=nano_test_clock_gettime -include tests/support/eval_frame_metadata.h -c $< -o $@

$(OBJ_DIR)/env_frame_metadata_test.o: src/env.c tests/support/eval_frame_metadata.h $(HEADERS) Makefile.gnu | $(OBJ_DIR)
	$(CC) $(CFLAGS) $(DEPFLAGS) -DNANO_TEST_BINDING_ALLOCATIONS -include tests/support/eval_frame_metadata.h -c $< -o $@

.PHONY: test-binary64-bit-transport test-binary64-source-transport test-binary64-bits-eval
test-binary64-bit-transport: nvm2hl nvm2c nvm2llvm nvm2wasm nanoisa_dump nano_vm test-binary64-bits-eval
	python3 -m unittest -v tests.test_binary64_bit_transport tests.test_managed_binary64_bits

test-binary64-source-transport: bootstrap nano_virt
	python3 -m unittest -v tests.test_binary64_source_transport

.PHONY: test-aggregate-binary64-eval
test-aggregate-binary64-eval: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(OBJ_DIR)/test_interpreter_ffi_native.so $(OBJ_DIR)/eval_io_faults.o $(OBJ_DIR)/eval_clock_test.o
	$(CC) $(CFLAGS) -o tests/test_aggregate_binary64_eval tests/test_aggregate_binary64_eval.c $(filter-out $(OBJ_DIR)/eval.o $(OBJ_DIR)/eval/eval_io.o,$(COMMON_OBJECTS)) $(OBJ_DIR)/eval_clock_test.o $(OBJ_DIR)/eval_io_faults.o $(RUNTIME_OBJECTS) $(LDFLAGS)
	@./tests/test_aggregate_binary64_eval
	@rm -f tests/test_aggregate_binary64_eval

# I exercise actual dynamic-array optimized scalar callbacks.
.PHONY: test-binary64-arithmetic-eval
test-binary64-arithmetic-eval: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(OBJ_DIR)/test_interpreter_ffi_native.so $(OBJ_DIR)/eval_io_faults.o $(OBJ_DIR)/eval_clock_test.o
	$(CC) $(CFLAGS) -o tests/test_binary64_arithmetic_eval tests/test_binary64_arithmetic_eval.c $(filter-out $(OBJ_DIR)/eval.o $(OBJ_DIR)/eval/eval_io.o,$(COMMON_OBJECTS)) $(OBJ_DIR)/eval_clock_test.o $(OBJ_DIR)/eval_io_faults.o $(RUNTIME_OBJECTS) $(LDFLAGS)
	@./tests/test_binary64_arithmetic_eval
	@rm -f tests/test_binary64_arithmetic_eval

test-binary64-bits-eval: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(OBJ_DIR)/test_interpreter_ffi_native.so $(OBJ_DIR)/eval_io_faults.o $(OBJ_DIR)/eval_clock_test.o
	$(CC) $(CFLAGS) -o tests/test_binary64_bits_eval tests/test_binary64_bits_eval.c $(filter-out $(OBJ_DIR)/eval.o $(OBJ_DIR)/eval/eval_io.o,$(COMMON_OBJECTS)) $(OBJ_DIR)/eval_clock_test.o $(OBJ_DIR)/eval_io_faults.o $(RUNTIME_OBJECTS) $(LDFLAGS)
	@./tests/test_binary64_bits_eval
	@rm -f tests/test_binary64_bits_eval

# I rebuild my terminal-path child with the same profile as its parent.
.PHONY: tests/test_eval_match_miss_child
tests/test_eval_match_miss_child: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(OBJ_DIR)/test_interpreter_ffi_native.so $(OBJ_DIR)/eval_io_faults.o $(OBJ_DIR)/eval_frame_metadata_test.o $(OBJ_DIR)/env_frame_metadata_test.o tests/test_eval_match_miss_child.c tests/test_eval.c
	$(CC) $(CFLAGS) -o tests/test_eval_match_miss_child tests/test_eval_match_miss_child.c $(filter-out $(OBJ_DIR)/eval.o $(OBJ_DIR)/env.o $(OBJ_DIR)/eval/eval_io.o,$(COMMON_OBJECTS)) $(OBJ_DIR)/eval_frame_metadata_test.o $(OBJ_DIR)/env_frame_metadata_test.o $(OBJ_DIR)/eval_io_faults.o $(RUNTIME_OBJECTS) $(LDFLAGS)

test-eval: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(OBJ_DIR)/test_interpreter_ffi_native.so $(OBJ_DIR)/eval_io_faults.o $(OBJ_DIR)/eval_frame_metadata_test.o $(OBJ_DIR)/env_frame_metadata_test.o tests/test_eval_match_miss_child
	@echo "Running interpreter (eval.c) unit tests..."
	$(CC) $(CFLAGS) -o tests/test_eval tests/test_eval.c $(filter-out $(OBJ_DIR)/eval.o $(OBJ_DIR)/env.o $(OBJ_DIR)/eval/eval_io.o,$(COMMON_OBJECTS)) $(OBJ_DIR)/eval_frame_metadata_test.o $(OBJ_DIR)/env_frame_metadata_test.o $(OBJ_DIR)/eval_io_faults.o $(RUNTIME_OBJECTS) $(LDFLAGS)
	@./tests/test_eval
	@rm -f tests/test_eval tests/test_eval_match_miss_child

.PHONY: test-parser-async-ownership test-eval-async-ownership
test-parser-async-ownership: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_parser_async_ownership tests/test_parser_async_ownership.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(OBJ_DIR)/test_parser_async_ownership

test-eval-async-ownership: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(OBJ_DIR)/test_interpreter_ffi_native.so $(OBJ_DIR)/eval_io_faults.o $(OBJ_DIR)/eval_frame_metadata_test.o $(OBJ_DIR)/env_frame_metadata_test.o
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_eval_async_ownership tests/test_eval_async_ownership.c $(filter-out $(OBJ_DIR)/eval.o $(OBJ_DIR)/env.o $(OBJ_DIR)/eval/eval_io.o,$(COMMON_OBJECTS)) $(OBJ_DIR)/eval_frame_metadata_test.o $(OBJ_DIR)/env_frame_metadata_test.o $(OBJ_DIR)/eval_io_faults.o $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(OBJ_DIR)/test_eval_async_ownership

.PHONY: test-eval-effect-metadata-ownership
test-eval-effect-metadata-ownership: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(OBJ_DIR)/test_interpreter_ffi_native.so $(OBJ_DIR)/eval_io_faults.o $(OBJ_DIR)/eval_frame_metadata_test.o $(OBJ_DIR)/env_frame_metadata_test.o
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_eval_effect_metadata_ownership tests/test_eval_effect_metadata_ownership.c $(filter-out $(OBJ_DIR)/eval.o $(OBJ_DIR)/env.o $(OBJ_DIR)/eval/eval_io.o,$(COMMON_OBJECTS)) $(OBJ_DIR)/eval_frame_metadata_test.o $(OBJ_DIR)/env_frame_metadata_test.o $(OBJ_DIR)/eval_io_faults.o $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(OBJ_DIR)/test_eval_effect_metadata_ownership

.PHONY: test-eval-enum-ownership
test-eval-enum-ownership: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(OBJ_DIR)/test_interpreter_ffi_native.so $(OBJ_DIR)/eval_io_faults.o $(OBJ_DIR)/eval_frame_metadata_test.o $(OBJ_DIR)/env_frame_metadata_test.o
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_eval_enum_ownership tests/test_eval_enum_ownership.c $(filter-out $(OBJ_DIR)/eval.o $(OBJ_DIR)/env.o $(OBJ_DIR)/eval/eval_io.o,$(COMMON_OBJECTS)) $(OBJ_DIR)/eval_frame_metadata_test.o $(OBJ_DIR)/env_frame_metadata_test.o $(OBJ_DIR)/eval_io_faults.o $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(OBJ_DIR)/test_eval_enum_ownership

.PHONY: test-eval-global-bindings test-eval-global-binding-ownership
test-eval-global-bindings: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime
	python3 -m unittest -v tests.test_eval_global_bindings

test-eval-global-binding-ownership: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(OBJ_DIR)/test_interpreter_ffi_native.so $(OBJ_DIR)/eval_io_faults.o $(OBJ_DIR)/eval_frame_metadata_test.o $(OBJ_DIR)/env_frame_metadata_test.o
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_eval_global_binding_ownership tests/test_eval_global_binding_ownership.c $(filter-out $(OBJ_DIR)/eval.o $(OBJ_DIR)/env.o $(OBJ_DIR)/eval/eval_io.o,$(COMMON_OBJECTS)) $(OBJ_DIR)/eval_frame_metadata_test.o $(OBJ_DIR)/env_frame_metadata_test.o $(OBJ_DIR)/eval_io_faults.o $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(OBJ_DIR)/test_eval_global_binding_ownership

.PHONY: test-bench
test-bench: stage1
	@echo "Running bench runner unit tests..."
	$(CC) $(CFLAGS) -o tests/test_bench tests/test_bench.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@./tests/test_bench
	@rm -f tests/test_bench

ifeq ($(UNAME_S),Darwin)
NANO_EVAL_EXPORT = -Wl,-export_dynamic
NANO_SESSION_LIB = $(BIN_DIR)/libnano_session.dylib
NANO_SESSION_LINKFLAGS = -dynamiclib -install_name @rpath/libnano_session.dylib
else
NANO_EVAL_EXPORT = -Wl,--export-dynamic
NANO_SESSION_LIB = $(BIN_DIR)/libnano_session.so
NANO_SESSION_LINKFLAGS = -shared
endif

.PHONY: nano_emacs_worker
nano_emacs_worker: $(BIN_DIR)/nano_emacs_worker

$(BIN_DIR)/nano_emacs_worker: modules/nano_eval/nano_emacs_worker.c \
		modules/nano_eval/nano_eval_ipc.c modules/nano_eval/nano_eval.c \
		modules/nano_eval/nano_eval_stubs.c modules/nano_eval/nano_eval.h \
		modules/nano_eval/nano_eval_ipc.h $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) | $(BIN_DIR)
	$(CC) $(CFLAGS) -Imodules/nano_eval -o $@ \
		modules/nano_eval/nano_emacs_worker.c modules/nano_eval/nano_eval_ipc.c \
		modules/nano_eval/nano_eval.c modules/nano_eval/nano_eval_stubs.c \
		$(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS) $(NANO_EVAL_EXPORT)

.PHONY: test-nano-eval
test-nano-eval: stage1
	@echo "Running NanoLang editor eval-session tests..."
	$(CC) $(CFLAGS) -Imodules/nano_eval -o tests/test_nano_eval \
		tests/test_nano_eval.c modules/nano_eval/nano_eval.c \
		$(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS) $(NANO_EVAL_EXPORT)
	@./tests/test_nano_eval
	@rm -f tests/test_nano_eval

.PHONY: libnano-session
libnano-session: $(NANO_SESSION_LIB)

$(NANO_SESSION_LIB): modules/nano_eval/nano_eval.c modules/nano_eval/nano_eval_stubs.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) | $(BIN_DIR)
	$(CC) $(CFLAGS) -fPIC $(NANO_SESSION_LINKFLAGS) -o $@ \
		modules/nano_eval/nano_eval.c modules/nano_eval/nano_eval_stubs.c \
		$(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)

.PHONY: test-nano-emacs-worker
test-nano-emacs-worker: stage1 $(BIN_DIR)/nano_emacs_worker nano_virt nano_vm
	@echo "Running isolated nano_emacs_worker tests..."
	@grep -q dlopen modules/nano_eval/nano_eval_bridge.c && { echo "FAIL: frame still dlopens"; exit 1; } || true
	$(CC) $(CFLAGS) -Imodules/nano_eval -o tests/test_nano_emacs_worker \
		tests/test_nano_emacs_worker.c modules/nano_eval/nano_eval_bridge.c \
		modules/nano_eval/nano_eval_ipc.c modules/nano_eval/nano_eval_freeze.c \
		$(LDFLAGS) -lpthread
	NANO_EMACS_WORKER="$(CURDIR)/bin/nano_emacs_worker" \
		NANO_VIRT="$(CURDIR)/bin/nano_virt" \
		NANO_VM="$(CURDIR)/bin/nano_vm" \
		./tests/test_nano_emacs_worker
	@rm -f tests/test_nano_emacs_worker

.PHONY: test-nano-emacs
test-nano-emacs: stage1 $(BIN_DIR)/nano_emacs_worker
	@echo "Compiling Nano Emacs (timeout 120s)..."
	perl -e 'alarm 120; exec @ARGV; die "I cannot execute the requested command: $$!\n"' ./bin/nanoc_c examples/emacs/nano_emacs.nano -o bin/nano_emacs
	@test -x bin/nano_emacs

.PHONY: test-opt-passes
.PHONY: test-native-tco
test-native-tco: stage1
	python3 -m unittest tests.test_native_tco -v

test-opt-passes: stage1 test-native-tco
	@echo "Running optimization pass unit tests..."
	$(CC) $(CFLAGS) -o tests/test_opt_passes tests/test_opt_passes.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@./tests/test_opt_passes
	@rm -f tests/test_opt_passes

.PHONY: test-reference-eval-transport
test-reference-eval-transport:
	python3 -m unittest -v tests.test_reference_eval_transport

test-nanocore: test-reference-eval-transport

.PHONY: test-nanocore test-nanocore-unit
.PHONY: test-nanocore-export-buffer
test-nanocore-export-buffer: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_nanocore_export_buffer tests/test_nanocore_export_buffer.c $(filter-out $(OBJ_DIR)/nanocore_export.o,$(COMMON_OBJECTS)) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(OBJ_DIR)/test_nanocore_export_buffer

test-nanocore: test-nanocore-export-buffer

test-nanocore: test-nanocore-unit

test-nanocore-unit: stage1
	@echo "Running nanocore_export and emit_typed_ast unit tests..."
	$(CC) $(CFLAGS) -o tests/test_nanocore tests/test_nanocore.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@./tests/test_nanocore
	@rm -f tests/test_nanocore

.PHONY: test-effects
test-effects: stage1
	@echo "Running effects system unit tests..."
	$(CC) $(CFLAGS) -o tests/test_effects tests/test_effects.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@./tests/test_effects
	@rm -f tests/test_effects

.PHONY: test-effect-execution
test-effect-execution: stage1 nano_virt nano_vm
	python3 tests/test_effect_execution.py
	python3 tests/test_native_effect_execution.py

test-units: test-effect-execution

.PHONY: test-void-bindings
test-void-bindings: stage1 nano_virt nano_vm
	python3 tests/test_void_bindings.py

test-units: test-void-bindings

.PHONY: test-file-bytes
test-file-bytes: stage1 nano_virt nano_vm
	$(CC) $(CFLAGS) -o tests/test_file_bytes tests/test_file_bytes.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	./tests/test_file_bytes
	python3 tests/test_file_bytes.py
	python3 tests/test_file_text.py
	@rm -f tests/test_file_bytes

test-units: test-file-bytes

.PHONY: test-file-write
test-file-write: $(COMPILER_C) nano_virt nano_vm
	python3 tests/test_file_write.py

test-units: test-file-write

.PHONY: test-path-normalize
test-path-normalize: $(COMPILER_C)
	python3 tests/test_path_normalize.py

test-units: test-path-normalize

.PHONY: test-string-boundaries
test-string-boundaries: stage1 nano_virt nano_vm
	$(CC) $(CFLAGS) -o tests/test_fstring_lexer tests/test_fstring_lexer.c src/lexer.c src/utf8.c
	./tests/test_fstring_lexer
	python3 tests/test_string_boundaries.py
	@rm -f tests/test_fstring_lexer

test-units: test-string-boundaries test-map-results

.PHONY: test-map-results
test-map-results: $(COMPILER_C) nano_virt nano_vm
	@python3 tests/test_map_results.py


.PHONY: test-map-declared-tags-sanitizers
test-map-declared-tags-sanitizers: $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -fsanitize=address,undefined -fno-sanitize-recover=all -o $(OBJ_DIR)/test_map_declared_tags \
		tests/nanovm/test_map_declared_tags.c src/nanovm/vm.c src/nanovm/heap.c src/nanovm/heap_cycles.c src/nanovm/value.c \
		$(filter-out $(OBJ_DIR)/nanovm/vm.o $(OBJ_DIR)/nanovm/heap.o $(OBJ_DIR)/nanovm/heap_cycles.o $(OBJ_DIR)/nanovm/value.o,$(NANOVM_OBJECTS)) \
		$(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	ASAN_OPTIONS=detect_leaks=$(if $(filter Darwin,$(UNAME_S)),0,1) $(OBJ_DIR)/test_map_declared_tags

.PHONY: test-map-declared-tags
test-map-declared-tags: nano_virt nano_vm nvm2c nanoisa_dump
	python3 -m unittest -v tests.test_map_declared_tags tests.test_native_map_globals

test-units: test-map-declared-tags

.PHONY: test-selfhost-map-results
test-selfhost-map-results: bootstrap3
	@NANOLANG_MAP_SELFHOST=1 python3 tests/test_map_results.py

.PHONY: test-ffi
$(OBJ_DIR)/test_interpreter_ffi_native.so: tests/test_interpreter_ffi_native.c | $(OBJ_DIR)
	$(CC) $(CFLAGS) -fPIC $(if $(filter Darwin,$(UNAME_S)),-dynamiclib,-shared) -o $@ $<

test-ffi: stage1 $(OBJ_DIR)/test_interpreter_ffi_native.so
	@echo "Running interpreter FFI unit tests..."
	$(CC) $(CFLAGS) -o tests/test_ffi tests/test_ffi.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@./tests/test_ffi
	@rm -f tests/test_ffi

.PHONY: test-runtime-lists
test-runtime-lists: stage1
	@echo "Running runtime list unit tests..."
	$(CC) $(CFLAGS) -o tests/test_runtime_lists tests/test_runtime_lists.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@./tests/test_runtime_lists
	@rm -f tests/test_runtime_lists

.PHONY: test-typechecker
test-typechecker: stage1
	@echo "Running typechecker unit tests..."
	$(CC) $(CFLAGS) -o tests/test_typechecker tests/test_typechecker.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@./tests/test_typechecker
	@rm -f tests/test_typechecker

.PHONY: test-env-fresh-record-bindings
test-env-fresh-record-bindings: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_env_fresh_record_bindings tests/test_env_fresh_record_bindings.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(OBJ_DIR)/test_env_fresh_record_bindings

test-units: test-env-fresh-record-bindings

.PHONY: test-env-string-binding-hint
test-env-string-binding-hint: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -UNDEBUG -o $(OBJ_DIR)/test_env_string_binding_hint tests/test_env_string_binding_hint.c $(filter-out $(OBJ_DIR)/env.o,$(COMMON_OBJECTS)) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(OBJ_DIR)/test_env_string_binding_hint

test-units: test-env-string-binding-hint

.PHONY: test-eval-builtin-resolution
$(OBJ_DIR)/eval_builtin_resolution_test.o: src/eval.c $(HEADERS) Makefile.gnu | $(OBJ_DIR)
	$(CC) $(CFLAGS) $(DEPFLAGS) -Denv_get_function=nano_test_env_get_function -c $< -o $@

test-eval-builtin-resolution: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(OBJ_DIR)/eval_builtin_resolution_test.o
	$(CC) $(CFLAGS) -UNDEBUG -o $(OBJ_DIR)/test_eval_builtin_resolution tests/test_eval_builtin_resolution.c $(filter-out $(OBJ_DIR)/eval.o,$(COMMON_OBJECTS)) $(OBJ_DIR)/eval_builtin_resolution_test.o $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(OBJ_DIR)/test_eval_builtin_resolution

test-units: test-eval-builtin-resolution

.PHONY: test-env-symbol-index
test-env-symbol-index: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -UNDEBUG -o $(OBJ_DIR)/test_env_symbol_index tests/test_env_symbol_index.c $(filter-out $(OBJ_DIR)/env.o,$(COMMON_OBJECTS)) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(OBJ_DIR)/test_env_symbol_index

test-units: test-env-symbol-index

.PHONY: test-env-scoping
.PHONY: test-resource-classification
test-resource-classification: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -UNDEBUG -o $(OBJ_DIR)/test_resource_classification tests/test_resource_classification.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(OBJ_DIR)/test_resource_classification

test-units: test-resource-classification

.PHONY: test-resource-flow-allocations
test-resource-flow-allocations: | $(OBJ_DIR)
	$(CC) $(CFLAGS) -UNDEBUG -o $(OBJ_DIR)/test_resource_flow_allocations tests/test_resource_flow_allocations.c $(SRC_DIR)/checked_borrow_facts.c
	@$(OBJ_DIR)/test_resource_flow_allocations

test-units: test-resource-flow-allocations

test-env-scoping: $(COMPILER_C) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	@echo "Running environment scoping unit tests..."
	$(CC) $(CFLAGS) -o tests/test_env_scoping tests/test_env_scoping.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@./tests/test_env_scoping
	python3 -m unittest tests.test_lexical_scope_boundaries
	@rm -f tests/test_env_scoping

.PHONY: test-transpiler
test-transpiler: $(COMPILER_C) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	@echo "Running transpiler unit tests..."
	$(CC) $(CFLAGS) -o tests/test_transpiler tests/test_transpiler.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS) -lm
	@./tests/test_transpiler
	python3 tests/test_assert_literal.py
	@rm -f tests/test_transpiler

.PHONY: test-parser
test-parser: stage1
	@echo "Running parser unit tests..."
	$(CC) $(CFLAGS) -o tests/test_parser tests/test_parser.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@./tests/test_parser
	@rm -f tests/test_parser

.PHONY: test-row-poly
test-row-poly: build
	@echo "Running row-polymorphic records tests..."
	@bash scripts/check_shadow_tests.sh tests/test_row_poly.nano

.PHONY: test-bcp47
test-bcp47:
	@echo "Running BCP 47 locale tag tests..."
	$(CC) $(CFLAGS) -o tests/test_bcp47 tests/test_bcp47.c $(SRC_DIR)/bcp47.c $(SRC_DIR)/locale.c $(SRC_DIR)/utf8.c
	@./tests/test_bcp47
	@rm -f tests/test_bcp47

.PHONY: test-locale-cli
test-locale-cli: $(COMPILER_C)
	@echo "Running nanoc locale CLI tests..."
	@bash tests/test_locale_cli.sh $(COMPILER_C)

.PHONY: test-utf8
test-utf8:
	@echo "Running UTF-8 walker and diagnostic-id tests..."
	$(CC) $(CFLAGS) -o tests/test_utf8 tests/test_utf8.c $(SRC_DIR)/utf8.c $(SRC_DIR)/diag_id.c
	@./tests/test_utf8
	@rm -f tests/test_utf8

.PHONY: test-catalog
test-catalog:
	@echo "Running message-catalog tests..."
	$(CC) $(CFLAGS) -o tests/test_catalog tests/test_catalog.c \
		$(SRC_DIR)/catalog.c $(SRC_DIR)/diag_id.c $(SRC_DIR)/utf8.c \
		$(SRC_DIR)/cJSON.c $(SRC_DIR)/bcp47.c $(SRC_DIR)/locale.c
	@./tests/test_catalog
	@rm -f tests/test_catalog

.PHONY: test-nsi
test-nsi:
	@echo "Running NSI v0 identifier tests..."
	$(CC) $(CFLAGS) -o tests/test_nsi tests/test_nsi.c \
		$(SRC_DIR)/nsi.c $(SRC_DIR)/utf8.c $(SRC_DIR)/cJSON.c
	@./tests/test_nsi
	@rm -f tests/test_nsi

.PHONY: test-nsi-gen
test-nsi-gen:
	@echo "Running NSI binding-generator tests..."
	$(CC) $(CFLAGS) -o tests/test_nsi_gen tests/test_nsi_gen.c \
		$(SRC_DIR)/nsi_gen.c $(SRC_DIR)/nsi.c $(SRC_DIR)/utf8.c $(SRC_DIR)/cJSON.c
	@./tests/test_nsi_gen
	@rm -f tests/test_nsi_gen

.PHONY: test-nsi-runtime
test-nsi-runtime:
	@echo "Running NSI runtime, transport, and acceptance tests..."
	$(CC) $(CFLAGS) -o tests/test_nsi_runtime tests/test_nsi_runtime.c \
		$(SRC_DIR)/nsi_runtime.c $(SRC_DIR)/nsi.c $(SRC_DIR)/utf8.c $(SRC_DIR)/cJSON.c
	@./tests/test_nsi_runtime
	@rm -f tests/test_nsi_runtime
	@if [ -x ./bin/nanoc ]; then \
		status=0; \
		perl -e 'alarm 30; exec @ARGV; die "I cannot execute the requested command: $$!\n"' -- ./bin/nanoc tests/nsi_client.nano -o tests/nsi_client_bin || status=$$?; \
		rm -f tests/nsi_client_bin; \
		exit $$status; \
	fi

.PHONY: test-nsi-manifest
test-nsi-manifest:
	@echo "Running NSI module-manifest and inventory tests..."
	$(CC) $(CFLAGS) -o tests/test_nsi_manifest tests/test_nsi_manifest.c \
		$(SRC_DIR)/nsi_manifest.c $(SRC_DIR)/nsi.c $(SRC_DIR)/utf8.c $(SRC_DIR)/cJSON.c
	@./tests/test_nsi_manifest
	@rm -f tests/test_nsi_manifest

NSI_FABRIC_LIBS =
ifeq ($(UNAME_S),Linux)
NSI_FABRIC_LIBS = -pthread
endif

.PHONY: test-nsi-cap
test-nsi-cap:
	@echo "Running NSI capability-runtime tests..."
	$(CC) $(CFLAGS) -o tests/test_nsi_cap tests/test_nsi_cap.c \
		$(SRC_DIR)/nsi_cap.c
	@./tests/test_nsi_cap
	@rm -f tests/test_nsi_cap
	@mkdir -p $(OBJ_DIR)
	$(CC) $(CFLAGS) -D_DARWIN_C_SOURCE tests/test_nsi_cap_entropy.c -o $(OBJ_DIR)/test_nsi_cap_entropy $(LDFLAGS)
	@$(OBJ_DIR)/test_nsi_cap_entropy

.PHONY: test-nsi-file test-nsi-file-sanitizers
test-nsi-file:
	@mkdir -p $(OBJ_DIR)
	$(CC) $(CFLAGS) -std=c11 -D_DEFAULT_SOURCE -Wall -Wextra -Werror tests/test_nsi_file.c -o $(OBJ_DIR)/test_nsi_file_instrumented $(LDFLAGS)
	@$(OBJ_DIR)/test_nsi_file_instrumented
	$(CC) $(CFLAGS) -std=c11 -D_DEFAULT_SOURCE -Wall -Wextra -Werror tests/test_nsi_file_linked.c src/nsi_file.c src/nsi_cap.c -o $(OBJ_DIR)/test_nsi_file_linked $(LDFLAGS)
	@$(OBJ_DIR)/test_nsi_file_linked

test-units: test-nsi-file

test-nsi-file-sanitizers:
	python3 -m unittest -v tests.test_nsi_file

.PHONY: test-nsi-file-values test-nsi-file-values-sanitizers
test-nsi-file-values:
	@mkdir -p $(OBJ_DIR)
	$(CC) $(CFLAGS) -std=c11 -D_DEFAULT_SOURCE -Wall -Wextra -Werror tests/test_nsi_file_values.c -o $(OBJ_DIR)/test_nsi_file_values_instrumented $(LDFLAGS)
	@$(OBJ_DIR)/test_nsi_file_values_instrumented
	$(CC) $(CFLAGS) -std=c11 -D_DEFAULT_SOURCE -Wall -Wextra -Werror tests/test_nsi_file_values_linked.c src/nsi_file_values.c src/nsi_file.c src/nsi_cap.c -o $(OBJ_DIR)/test_nsi_file_values_linked $(LDFLAGS)
	@$(OBJ_DIR)/test_nsi_file_values_linked

test-units: test-nsi-file-values

test-nsi-file-values-sanitizers:
	python3 -m unittest -f -v tests.test_nsi_file_values

.PHONY: test-nsi-file-plan test-nsi-file-plan-sanitizers
test-nsi-file-plan:
	@mkdir -p $(OBJ_DIR)
	$(CC) $(CFLAGS) -std=c11 -D_DEFAULT_SOURCE -Wall -Wextra -Werror -DFILE_PLAN_INSTRUMENT tests/test_nsi_file_plan.c src/nsi.c src/utf8.c src/cJSON.c -o $(OBJ_DIR)/test_nsi_file_plan_instrumented $(LDFLAGS)
	@$(OBJ_DIR)/test_nsi_file_plan_instrumented tests/fixtures/nsi_file_plan.json
	$(CC) $(CFLAGS) -std=c11 -D_DEFAULT_SOURCE -Wall -Wextra -Werror tests/test_nsi_file_plan.c src/nsi_file_plan.c src/nsi.c src/utf8.c src/cJSON.c -o $(OBJ_DIR)/test_nsi_file_plan_linked $(LDFLAGS)
	@$(OBJ_DIR)/test_nsi_file_plan_linked tests/fixtures/nsi_file_plan.json

test-units: test-nsi-file-plan

test-nsi-file-plan-sanitizers:
	python3 -m unittest -v tests.test_nsi_file_plan

.PHONY: test-nsi-socket-plan
test-nsi-socket-plan:
	@mkdir -p $(OBJ_DIR)
	$(CC) $(CFLAGS) -std=c11 -D_DEFAULT_SOURCE -Wall -Wextra -Werror -DSOCKET_PLAN_INSTRUMENT tests/test_nsi_socket_plan.c src/nsi.c src/utf8.c src/cJSON.c -o $(OBJ_DIR)/test_nsi_socket_plan_instrumented $(LDFLAGS)
	@$(OBJ_DIR)/test_nsi_socket_plan_instrumented tests/fixtures/nsi_socket_plan.json
	$(CC) $(CFLAGS) -std=c11 -D_DEFAULT_SOURCE -Wall -Wextra -Werror tests/test_nsi_socket_plan.c src/nsi_socket_plan.c src/nsi.c src/utf8.c src/cJSON.c -o $(OBJ_DIR)/test_nsi_socket_plan_linked $(LDFLAGS)
	@$(OBJ_DIR)/test_nsi_socket_plan_linked tests/fixtures/nsi_socket_plan.json

test-units: test-nsi-socket-plan

.PHONY: test-nsi-websocket-plan
test-nsi-websocket-plan:
	@mkdir -p $(OBJ_DIR)
	$(CC) $(CFLAGS) -std=c11 -D_DEFAULT_SOURCE -Wall -Wextra -Werror -DWEBSOCKET_PLAN_INSTRUMENT tests/test_nsi_websocket_plan.c src/nsi.c src/utf8.c src/cJSON.c -o $(OBJ_DIR)/test_nsi_websocket_plan_instrumented $(LDFLAGS)
	@$(OBJ_DIR)/test_nsi_websocket_plan_instrumented tests/fixtures/nsi_websocket_plan.json
	$(CC) $(CFLAGS) -std=c11 -D_DEFAULT_SOURCE -Wall -Wextra -Werror tests/test_nsi_websocket_plan.c src/nsi_websocket_plan.c src/nsi.c src/utf8.c src/cJSON.c -o $(OBJ_DIR)/test_nsi_websocket_plan_linked $(LDFLAGS)
	@$(OBJ_DIR)/test_nsi_websocket_plan_linked tests/fixtures/nsi_websocket_plan.json

test-units: test-nsi-websocket-plan

.PHONY: test-service-bindings test-service-bindings-sanitizers
test-service-bindings:
	@mkdir -p $(OBJ_DIR)
	$(CC) $(CFLAGS) -std=c11 -Wall -Wextra -Werror tests/nanoisa/test_service_bindings.c src/nanoisa/service_bindings.c -o $(OBJ_DIR)/test_service_bindings $(LDFLAGS)
	@$(OBJ_DIR)/test_service_bindings

test-units: test-service-bindings

test-service-bindings-sanitizers:
	python3 -m unittest -v tests.test_service_bindings

.PHONY: test-nsi-socket
test-nsi-socket:
	@mkdir -p $(OBJ_DIR)
	$(CC) $(CFLAGS) -std=c11 -D_DEFAULT_SOURCE -Wall -Wextra -Werror tests/test_nsi_socket.c -o $(OBJ_DIR)/test_nsi_socket_instrumented $(LDFLAGS)
	@$(OBJ_DIR)/test_nsi_socket_instrumented
	$(CC) $(CFLAGS) -std=c11 -D_DEFAULT_SOURCE -Wall -Wextra -Werror tests/test_nsi_socket_linked.c src/nsi_socket.c src/nsi_cap.c -o $(OBJ_DIR)/test_nsi_socket_linked $(LDFLAGS)
	@$(OBJ_DIR)/test_nsi_socket_linked

.PHONY: test-nsi-websocket-protocol
test-nsi-websocket-protocol:
	@mkdir -p $(OBJ_DIR)
	$(CC) $(CFLAGS) -std=c11 -Wall -Wextra -Werror tests/test_nsi_websocket_protocol.c src/nsi_websocket_protocol.c src/utf8.c -o $(OBJ_DIR)/test_nsi_websocket_protocol $(LDFLAGS)
	@$(OBJ_DIR)/test_nsi_websocket_protocol
	$(CC) $(CFLAGS) -std=c11 -Wall -Wextra -Werror -DNL_WS_PROTOCOL_INSTRUMENT tests/test_nsi_websocket_protocol.c src/utf8.c -o $(OBJ_DIR)/test_nsi_websocket_protocol_instrumented $(LDFLAGS)
	@$(OBJ_DIR)/test_nsi_websocket_protocol_instrumented

.PHONY: test-websocket-client
test-websocket-client: $(BIN_DIR)/nano-resolver
	NANO_WEBSOCKET_CC="$(CC)" NANO_WEBSOCKET_CFLAGS="$(CFLAGS)" python3 -m unittest -v tests.test_websocket_client

.PHONY: test-websocket-transport
test-websocket-transport: $(BIN_DIR)/nano-resolver
	NANO_WEBSOCKET_CC="$(CC)" NANO_WEBSOCKET_CFLAGS="$(CFLAGS)" python3 -m unittest -v tests.test_websocket_transport

.PHONY: test-websocket-values
test-websocket-values: $(BIN_DIR)/nano-resolver
	@mkdir -p $(OBJ_DIR)
	$(CC) $(CFLAGS) -std=c11 -Wall -Wextra -Werror tests/test_nsi_websocket_values.c -o $(OBJ_DIR)/test_nsi_websocket_values $(LDFLAGS)
	@$(OBJ_DIR)/test_nsi_websocket_values
	NANO_WEBSOCKET_CC="$(CC)" NANO_WEBSOCKET_CFLAGS="$(CFLAGS)" python3 -m unittest -v tests.test_websocket_values

.PHONY: test-websocket-bindings
test-websocket-bindings: $(COMPILER_C) nano_virt nano_vm
	python3 -m unittest -v tests.test_websocket_bindings

.PHONY: test-websocket-artifacts
test-websocket-artifacts: nvm2c nano_virt nano_vm $(BIN_DIR)/nanoisa
	NANO_NATIVE_TEST_CC="$(CC)" LDFLAGS="$(LDFLAGS)" python3 -m unittest -v tests.test_websocket_artifacts.WebSocketArtifacts

test-units: test-nsi-websocket-protocol test-websocket-client test-websocket-transport test-websocket-values test-websocket-bindings test-websocket-artifacts

.PHONY: test-nsi-socket-network
test-nsi-socket-network:
	@mkdir -p $(OBJ_DIR)
	$(CC) $(CFLAGS) -std=c11 -D_DEFAULT_SOURCE -Wall -Wextra -Werror -DNL_SOCKET_NETWORK_INSTRUMENT tests/test_nsi_socket_network.c src/nsi_cap.c -o $(OBJ_DIR)/test_nsi_socket_network_instrumented $(LDFLAGS)
	@$(OBJ_DIR)/test_nsi_socket_network_instrumented
	$(CC) $(CFLAGS) -std=c11 -D_DEFAULT_SOURCE -Wall -Wextra -Werror tests/test_nsi_socket_network.c src/nsi_socket.c src/nsi_cap.c -o $(OBJ_DIR)/test_nsi_socket_network_linked $(LDFLAGS)
	@$(OBJ_DIR)/test_nsi_socket_network_linked

test-units: test-nsi-socket-network

$(BIN_DIR)/nano-resolver: src/nsi_socket_resolver_main.c src/nsi_socket_resolver_wire.h src/nsi_socket_resolver.h src/nsi_socket.c src/nsi_socket.h src/nsi_cap.c
	@mkdir -p $(BIN_DIR)
	$(CC) $(CFLAGS) -std=c11 -D_DEFAULT_SOURCE -Wall -Wextra -Werror src/nsi_socket_resolver_main.c src/nsi_socket.c src/nsi_cap.c -o $@ $(LDFLAGS)

.PHONY: test-nsi-socket-resolver
test-nsi-socket-resolver: $(BIN_DIR)/nano-resolver
	@mkdir -p $(OBJ_DIR)
	$(CC) $(CFLAGS) -std=c11 -D_DEFAULT_SOURCE -Wall -Wextra -Werror tests/test_nsi_socket_resolver.c src/nsi_socket_resolver.c src/nsi_socket.c src/nsi_cap.c -o $(OBJ_DIR)/test_nsi_socket_resolver $(LDFLAGS)
	$(CURDIR)/$(OBJ_DIR)/test_nsi_socket_resolver $(CURDIR)/$(BIN_DIR)/nano-resolver

test-units: test-nsi-socket-resolver

.PHONY: install-resolver
install-resolver: $(BIN_DIR)/nano-resolver
	install -d "$(PREFIX)/bin"
	install -m 755 $(BIN_DIR)/nano-resolver "$(PREFIX)/bin/nano-resolver"

.PHONY: test-socket-resolver-install
test-socket-resolver-install:
	CC="$(CC)" python3 -m unittest -v tests.test_socket_resolver_install

test-units: test-socket-resolver-install

test-units: test-nsi-socket

.PHONY: test-nsi-socket-values
test-nsi-socket-values:
	@mkdir -p $(OBJ_DIR)
	$(CC) $(CFLAGS) -std=c11 -D_DEFAULT_SOURCE -Wall -Wextra -Werror tests/test_nsi_socket_values.c -o $(OBJ_DIR)/test_nsi_socket_values_instrumented $(LDFLAGS)
	@$(OBJ_DIR)/test_nsi_socket_values_instrumented
	$(CC) $(CFLAGS) -std=c11 -D_DEFAULT_SOURCE -Wall -Wextra -Werror tests/test_nsi_socket_values_linked.c src/nsi_socket_values.c src/nsi_socket.c src/nsi_cap.c -o $(OBJ_DIR)/test_nsi_socket_values_linked $(LDFLAGS)
	@$(OBJ_DIR)/test_nsi_socket_values_linked

test-units: test-nsi-socket-values

.PHONY: test-nsi-shm
test-nsi-shm:
	@echo "Running NSI shared-memory tests..."
	$(CC) $(CFLAGS) -o tests/test_nsi_shm tests/test_nsi_shm.c \
		$(SRC_DIR)/nsi_shm.c $(SRC_DIR)/nsi_cap.c
	@./tests/test_nsi_shm
	@rm -f tests/test_nsi_shm

.PHONY: test-nsi-fabric
test-nsi-fabric:
	@echo "Running NSI fabric, supervisor, and editor-client tests..."
	$(CC) $(CFLAGS) -o tests/test_nsi_fabric tests/test_nsi_fabric.c \
		$(SRC_DIR)/nsi_fabric.c $(SRC_DIR)/nsi_shm.c $(SRC_DIR)/nsi_cap.c \
		$(SRC_DIR)/nsi.c $(SRC_DIR)/utf8.c $(SRC_DIR)/cJSON.c $(NSI_FABRIC_LIBS)
	@./tests/test_nsi_fabric
	@rm -f tests/test_nsi_fabric

.PHONY: test-nsi-policy
test-nsi-policy:
	@echo "Running NSI effect-map and deployment-policy tests..."
	$(CC) $(CFLAGS) -o tests/test_nsi_policy tests/test_nsi_policy.c \
		$(SRC_DIR)/nsi_policy.c $(SRC_DIR)/utf8.c $(SRC_DIR)/cJSON.c
	@./tests/test_nsi_policy
	@rm -f tests/test_nsi_policy

.PHONY: test-nsi-journal
test-nsi-journal:
	@echo "Running NSI trap-journal record/replay tests..."
	$(CC) $(CFLAGS) -o tests/test_nsi_journal tests/test_nsi_journal.c \
		$(SRC_DIR)/nsi_journal.c $(SRC_DIR)/cJSON.c
	@./tests/test_nsi_journal
	@rm -f tests/test_nsi_journal

.PHONY: test-nsi-obs
test-nsi-obs:
	@echo "Running NSI observability and provenance tests..."
	$(CC) $(CFLAGS) -o tests/test_nsi_obs tests/test_nsi_obs.c \
		$(SRC_DIR)/nsi_obs.c $(SRC_DIR)/nsi_fabric.c $(SRC_DIR)/nsi_shm.c \
		$(SRC_DIR)/nsi_cap.c $(SRC_DIR)/nsi.c $(SRC_DIR)/utf8.c \
		$(SRC_DIR)/cJSON.c $(NSI_FABRIC_LIBS)
	@./tests/test_nsi_obs
	@rm -f tests/test_nsi_obs

.PHONY: test-sdl-term-mvp
test-sdl-term-mvp: $(COMPILER_C)
	@echo "Compiling sdl_term module MVP..."
	@mkdir -p build/module_self_tests
	@if grep -nE '\(SDL_KeyCode' modules/sdl_term/mvp.nano >/dev/null; then \
		echo "sdl_term MVP still calls SDL_KeyCode"; exit 1; fi
	@$(TIMEOUT_CMD) ./bin/nanoc_c modules/sdl_term/mvp.nano -o build/module_self_tests/sdl_term

.PHONY: test-log-utf8
test-log-utf8:
	@echo "Running log UTF-8 and event-id tests..."
	$(CC) $(CFLAGS) -o tests/test_log_utf8 tests/test_log_utf8.c \
		modules/std/log/log.c $(SRC_DIR)/utf8.c $(SRC_DIR)/diag_id.c
	@./tests/test_log_utf8
	@rm -f tests/test_log_utf8

.PHONY: test-src-utf8
test-src-utf8: $(COMPILER_C)
	@echo "Running nanoc source UTF-8 tests..."
	@bash tests/test_src_utf8.sh $(COMPILER_C)

.PHONY: test-locale-catalog
test-locale-catalog: $(COMPILER_C)
	@echo "Running localized catalog stderr tests..."
	@bash tests/test_locale_catalog.sh $(COMPILER_C)

.PHONY: test-i18n-scripts
test-i18n-scripts: $(COMPILER_C) nano_virt nano_vm
	@echo "Running six-script source through C and NanoVM..."
	@bash tests/test_i18n_scripts.sh $(COMPILER_C)

.PHONY: test-unicode-ffi
test-unicode-ffi:
	@echo "Running unicode FFI tests..."
	@pc=""; \
	if pkg-config --exists libutf8proc 2>/dev/null; then pc=libutf8proc; \
	elif pkg-config --exists utf8proc 2>/dev/null; then pc=utf8proc; fi; \
	if [ -z "$$pc" ]; then \
	  echo "SKIP: utf8proc not installed (pkg-config libutf8proc/utf8proc)"; \
	  exit 0; \
	fi; \
	$(CC) $(CFLAGS) $$(pkg-config --cflags $$pc) -o tests/test_unicode_ffi \
		tests/test_unicode_ffi.c modules/unicode/unicode_ffi.c \
		$$(pkg-config --libs $$pc) && \
	./tests/test_unicode_ffi && \
	rm -f tests/test_unicode_ffi

.PHONY: test-nl-string
.PHONY: test-gc-shutdown-sanitizers
test-gc-shutdown-sanitizers: | $(OBJ_DIR)
	$(CC) $(CFLAGS) -UNDEBUG -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer \
		tests/test_gc_struct.c src/runtime/gc.c src/runtime/dyn_array.c src/runtime/gc_struct.c \
		-o $(OBJ_DIR)/test_gc_shutdown $(LDFLAGS)
	ASAN_OPTIONS=detect_leaks=$(if $(filter Darwin,$(UNAME_S)),0,1) $(OBJ_DIR)/test_gc_shutdown
	$(CC) $(CFLAGS) -UNDEBUG -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer \
		tests/test_gc_allocation_failure.c src/runtime/dyn_array.c src/runtime/gc_struct.c \
		-o $(OBJ_DIR)/test_gc_allocation_failure $(LDFLAGS)
	ASAN_OPTIONS=detect_leaks=$(if $(filter Darwin,$(UNAME_S)),0,1) $(OBJ_DIR)/test_gc_allocation_failure
	$(CC) $(CFLAGS) -UNDEBUG -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer \
		tests/test_gc_shutdown_allocation.c src/runtime/dyn_array.c src/runtime/gc_struct.c \
		-o $(OBJ_DIR)/test_gc_shutdown_allocation $(LDFLAGS)
	ASAN_OPTIONS=detect_leaks=$(if $(filter Darwin,$(UNAME_S)),0,1) $(OBJ_DIR)/test_gc_shutdown_allocation
	$(CC) $(CFLAGS) -UNDEBUG -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer \
		tests/test_gc_shutdown_release.c src/runtime/dyn_array.c src/runtime/gc_struct.c \
		-o $(OBJ_DIR)/test_gc_shutdown_release $(LDFLAGS)
	ASAN_OPTIONS=detect_leaks=$(if $(filter Darwin,$(UNAME_S)),0,1) $(OBJ_DIR)/test_gc_shutdown_release

test-units: test-gc-shutdown-sanitizers

.PHONY: test-eval-bstring-sanitizers
test-eval-bstring-sanitizers: | $(OBJ_DIR)
	$(CC) $(CFLAGS) -UNDEBUG -ffunction-sections -fdata-sections -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer \
		tests/test_eval_bstring.c src/env.c src/runtime/gc.c src/runtime/dyn_array.c src/runtime/gc_struct.c src/runtime/nl_string.c src/utf8.c \
		-o $(OBJ_DIR)/test_eval_bstring -Xlinker $(if $(filter Darwin,$(UNAME_S)),-dead_strip,--gc-sections) $(filter-out $(EXPORT_DYNAMIC_LDFLAGS),$(LDFLAGS))
	ASAN_OPTIONS=detect_leaks=$(if $(filter Darwin,$(UNAME_S)),0,1) $(OBJ_DIR)/test_eval_bstring

test-units: test-eval-bstring-sanitizers

.PHONY: test-eval-record-fields-sanitizers
test-eval-record-fields-sanitizers: | $(OBJ_DIR)
	$(CC) $(CFLAGS) -UNDEBUG -ffunction-sections -fdata-sections -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer \
		tests/test_eval_record_fields.c src/env.c src/eval/carrier_runtime.c src/runtime/gc.c src/runtime/dyn_array.c src/runtime/gc_struct.c src/runtime/nl_string.c src/utf8.c \
		-o $(OBJ_DIR)/test_eval_record_fields -Xlinker $(if $(filter Darwin,$(UNAME_S)),-dead_strip,--gc-sections) $(filter-out $(EXPORT_DYNAMIC_LDFLAGS),$(LDFLAGS))
	ASAN_OPTIONS=detect_leaks=$(if $(filter Darwin,$(UNAME_S)),0,1) $(OBJ_DIR)/test_eval_record_fields

test-units: test-eval-record-fields-sanitizers

.PHONY: test-nl-string-bounds-sanitizers
test-nl-string-bounds-sanitizers: | $(OBJ_DIR)
	$(CC) $(CFLAGS) -UNDEBUG -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer \
		tests/test_nl_string.c src/runtime/nl_string.c src/utf8.c -o $(OBJ_DIR)/test_nl_string_bounds $(LDFLAGS)
	ASAN_OPTIONS=detect_leaks=$(if $(filter Darwin,$(UNAME_S)),0,1) $(OBJ_DIR)/test_nl_string_bounds

test-units: test-nl-string-bounds-sanitizers

test-nl-string: $(OBJ_DIR)/runtime/nl_string.o $(OBJ_DIR)/utf8.o
	@echo "Running nl_string unit tests..."
	$(CC) $(CFLAGS) -o tests/test_nl_string tests/test_nl_string.c $(OBJ_DIR)/runtime/nl_string.o $(OBJ_DIR)/utf8.o $(LDFLAGS)
	@./tests/test_nl_string
	@rm -f tests/test_nl_string

.PHONY: test-refcount-gc
test-refcount-gc:
	@echo "Running refcount_gc unit tests..."
	$(CC) $(CFLAGS) -o tests/test_refcount_gc tests/test_refcount_gc.c $(LDFLAGS)
	@./tests/test_refcount_gc
	@rm -f tests/test_refcount_gc

.PHONY: test-pgo-pass
test-pgo-pass: stage1
	@echo "Running PGO pass unit tests..."
	$(CC) $(CFLAGS) -o tests/test_pgo_pass tests/test_pgo_pass.c $(OBJ_DIR)/pgo_pass.o $(LDFLAGS)
	@./tests/test_pgo_pass
	@rm -f tests/test_pgo_pass

.PHONY: test-docgen
test-docgen: stage1
	@echo "Running docgen unit tests..."
	$(CC) $(CFLAGS) -o tests/test_docgen tests/test_docgen.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@./tests/test_docgen
	@rm -f tests/test_docgen

.PHONY: test-fmt
test-fmt: stage1
	@echo "Running fmt unit tests..."
	$(CC) $(CFLAGS) -o tests/test_fmt tests/test_fmt.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@./tests/test_fmt
	@rm -f tests/test_fmt

.PHONY: test-channel
test-channel: stage1
	@echo "Running channel unit tests..."
	$(CC) $(CFLAGS) -o tests/test_channel tests/test_channel.c $(OBJ_DIR)/channel.o $(LDFLAGS)
	@./tests/test_channel
	@rm -f tests/test_channel

.PHONY: test-vm-builtins
$(OBJ_DIR)/vm_builtins_faults.o: src/nanovm/vm_builtins.c src/runtime/file_write.h tests/support/file_write_faults.h Makefile.gnu | $(OBJ_DIR)
	$(CC) $(CFLAGS) -include tests/support/file_write_faults.h -c $< -o $@

test-vm-builtins: $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(OBJ_DIR)/vm_builtins_faults.o
	@echo "Running vm_builtins unit tests..."
	$(CC) $(CFLAGS) -o tests/nanovm/test_vm_builtins \
		tests/nanovm/test_vm_builtins.c $(filter-out $(OBJ_DIR)/nanovm/vm_builtins.o,$(NANOVM_OBJECTS)) $(OBJ_DIR)/vm_builtins_faults.o $(NANOISA_OBJECTS) \
		$(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@./tests/nanovm/test_vm_builtins
	@rm -f tests/nanovm/test_vm_builtins

.PHONY: test-std-fs-write-failures
test-units: test-std-fs-write-failures
$(OBJ_DIR)/std_fs_faults.o: modules/std/fs.c src/runtime/file_write.h tests/support/file_write_faults.h Makefile.gnu | $(OBJ_DIR)
	$(CC) $(CFLAGS) -include tests/support/file_write_faults.h -c $< -o $@

test-std-fs-write-failures: $(OBJ_DIR)/std_fs_faults.o $(RUNTIME_OBJECTS) $(OBJ_DIR)/utf8.o
	@echo "Running std fs write failure tests..."
	$(CC) $(CFLAGS) -Imodules/std -o tests/test_std_fs_write_failures \
		tests/test_std_fs_write_failures.c $(OBJ_DIR)/std_fs_faults.o $(RUNTIME_OBJECTS) $(OBJ_DIR)/utf8.o \
		$(LDFLAGS)
	@./tests/test_std_fs_write_failures
	@rm -f tests/test_std_fs_write_failures

.PHONY: test-path-normalize-limits
test-path-normalize-limits: $(RUNTIME_OBJECTS) $(OBJ_DIR)/utf8.o
	@echo "Running path normalization limit tests..."
	$(CC) $(CFLAGS) -Imodules/std -o tests/test_path_normalize_limits \
		tests/test_path_normalize_limits.c modules/std/fs.c \
		obj/runtime/dyn_array.o obj/runtime/gc.o obj/runtime/gc_struct.o obj/runtime/nl_string.o \
		obj/utf8.o $(LDFLAGS)
	@./tests/test_path_normalize_limits
	@rm -f tests/test_path_normalize_limits

.PHONY: test-proptest-unit
test-proptest-unit: stage1
	@echo "Running proptest unit tests..."
	$(CC) $(CFLAGS) -o tests/test_proptest_unit tests/test_proptest.c $(COMMON_OBJECTS) $(OBJ_DIR)/proptest.o $(RUNTIME_OBJECTS) $(LDFLAGS)
	@./tests/test_proptest_unit
	@rm -f tests/test_proptest_unit

.PHONY: test-dyn-array
test-dyn-array: stage1
	@echo "Running dynamic array unit tests..."
	$(CC) $(CFLAGS) -o tests/test_dyn_array tests/test_dyn_array.c \
		$(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@./tests/test_dyn_array
	@rm -f tests/test_dyn_array

.PHONY: test-verifier
test-verifier: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	@echo "Running NVM verifier tests..."
	$(CC) $(CFLAGS) -o tests/nanoisa/test_verifier \
		tests/nanoisa/test_verifier.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS)
	@./tests/nanoisa/test_verifier
	@rm -f tests/nanoisa/test_verifier

.PHONY: test-function-depth-batch
test-function-depth-batch: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	$(CC) $(CFLAGS) -UNDEBUG -I$(NANOISA_DIR) -o $(OBJ_DIR)/test_function_depth_batch tests/nanoisa/test_function_depth_batch.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS)
	$(OBJ_DIR)/test_function_depth_batch
	$(CC) $(CFLAGS) -UNDEBUG -I$(NANOISA_DIR) -o $(OBJ_DIR)/test_function_depth_profiles tests/nanoisa/test_function_depth_profiles.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS)
	$(OBJ_DIR)/test_function_depth_profiles
	$(CC) $(CFLAGS) $(DEPFLAGS) -Dmalloc=depth_test_malloc -Dcalloc=depth_test_calloc -Drealloc=depth_test_realloc -Dfree=depth_test_free -c $(NANOISA_DIR)/verifier.c -o $(OBJ_DIR)/verifier_depth_alloc.o
	$(CC) $(CFLAGS) -UNDEBUG -I$(NANOISA_DIR) -o $(OBJ_DIR)/test_function_depth_alloc tests/nanoisa/test_function_depth_alloc.c $(filter-out $(OBJ_DIR)/nanoisa/verifier.o,$(NANOISA_OBJECTS)) $(OBJ_DIR)/verifier_depth_alloc.o $(NANOISA_UTF8) $(LDFLAGS)
	$(OBJ_DIR)/test_function_depth_alloc

test-units: test-function-depth-batch

.PHONY: test-nvm-v2-imports
test-nvm-v2-imports: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	@echo "Running NanoISA v2 IMPORTS/LINKS/METADATA/DEBUG tests..."
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o tests/nanoisa/test_nvm_v2_imports \
		tests/nanoisa/test_nvm_v2_imports.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS)
	@./tests/nanoisa/test_nvm_v2_imports
	@rm -f tests/nanoisa/test_nvm_v2_imports

.PHONY: test-nvm-v2-module
test-nvm-v2-module: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	@echo "Running NanoISA v2 whole-module serialization tests..."
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o tests/nanoisa/test_nvm_v2_module \
		tests/nanoisa/test_nvm_v2_module.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS)
	@./tests/nanoisa/test_nvm_v2_module
	@rm -f tests/nanoisa/test_nvm_v2_module

.PHONY: test-nvm-v2-convert
test-nvm-v2-convert: test-nvm-callbacks

.PHONY: test-nvm-callbacks
test-nvm-callbacks: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o $(OBJ_DIR)/test_nvm_callbacks \
		tests/nanoisa/test_nvm_callbacks.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS)
	@$(OBJ_DIR)/test_nvm_callbacks

test-nvm-v2-convert: $(NANOISA_OBJECTS) $(NANOISA_UTF8) test-nvm-pool-alloc
	@echo "Running NanoISA v1<->v2 bridge tests..."
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o tests/nanoisa/test_nvm_v2_convert \
		tests/nanoisa/test_nvm_v2_convert.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS)
	@./tests/nanoisa/test_nvm_v2_convert
	@rm -f tests/nanoisa/test_nvm_v2_convert

.PHONY: test-nvm-pool-alloc
test-nvm-pool-alloc: | $(OBJ_DIR)
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_nvm_pool_alloc tests/nanoisa/test_nvm_pool_alloc.c $(NANOISA_DIR)/isa.c $(LDFLAGS)
	@./obj/test_nvm_pool_alloc

.PHONY: test-nvm-v2-endtoend
test-nvm-v2-endtoend: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	@echo "Running NanoISA v2 emit/load end-to-end tests..."
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -Imodules/nanoisa \
		-o tests/nanoisa/test_nvm_v2_endtoend \
		tests/nanoisa/test_nvm_v2_endtoend.c \
		$(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS)
	@./tests/nanoisa/test_nvm_v2_endtoend
	@rm -f tests/nanoisa/test_nvm_v2_endtoend

.PHONY: test-assembler-string-alloc
test-assembler-string-alloc: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o $(OBJ_DIR)/test_assembler_string_alloc tests/nanoisa/test_assembler_string_alloc.c $(filter-out $(OBJ_DIR)/nanoisa/assembler.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8) $(LDFLAGS)
	@$(OBJ_DIR)/test_assembler_string_alloc

.PHONY: test-long-path-bootstrap
test-long-path-bootstrap:
	python3 scripts/qualify_long_path_bootstrap.py

.PHONY: test-disasm-roundtrip
test-disasm-roundtrip: test-assembler-string-alloc $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	@echo "Running canonical disassembly round-trip tests..."
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o tests/nanoisa/test_disasm_roundtrip \
		tests/nanoisa/test_disasm_roundtrip.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS)
	@./tests/nanoisa/test_disasm_roundtrip
	@rm -f tests/nanoisa/test_disasm_roundtrip

.PHONY: test-nvm-v2-functions
test-nvm-v2-functions: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	@echo "Running NanoISA v2 FUNCTIONS and GLOBALS section tests..."
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o tests/nanoisa/test_nvm_v2_functions \
		tests/nanoisa/test_nvm_v2_functions.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS)
	@./tests/nanoisa/test_nvm_v2_functions
	@rm -f tests/nanoisa/test_nvm_v2_functions

.PHONY: test-nvm-v2-layouts
test-nvm-v2-layouts: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	@echo "Running NanoISA v2 LAYOUTS section tests..."
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o tests/nanoisa/test_nvm_v2_layouts \
		tests/nanoisa/test_nvm_v2_layouts.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS)
	@./tests/nanoisa/test_nvm_v2_layouts
	@rm -f tests/nanoisa/test_nvm_v2_layouts

.PHONY: test-nvm-v2-signatures
test-nvm-v2-signatures: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	@echo "Running NanoISA v2 SIGNATURES section tests..."
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o tests/nanoisa/test_nvm_v2_signatures \
		tests/nanoisa/test_nvm_v2_signatures.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS)
	@./tests/nanoisa/test_nvm_v2_signatures
	@rm -f tests/nanoisa/test_nvm_v2_signatures

.PHONY: test-nvm-v2-constants
test-nvm-v2-constants: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	@echo "Running NanoISA v2 CONSTANTS section tests..."
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o tests/nanoisa/test_nvm_v2_constants \
		tests/nanoisa/test_nvm_v2_constants.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS)
	@./tests/nanoisa/test_nvm_v2_constants
	@rm -f tests/nanoisa/test_nvm_v2_constants

.PHONY: test-nvm-v2-cursor
test-nvm-v2-cursor: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	@echo "Running NanoISA v2 section-cursor tests..."
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o tests/nanoisa/test_nvm_v2_cursor \
		tests/nanoisa/test_nvm_v2_cursor.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS)
	@./tests/nanoisa/test_nvm_v2_cursor
	@rm -f tests/nanoisa/test_nvm_v2_cursor

.PHONY: test-nvm-format-v2
test-nvm-format-v2: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	@echo "Running NanoISA v2 container tests..."
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o tests/nanoisa/test_nvm_format_v2 \
		tests/nanoisa/test_nvm_format_v2.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS)
	@./tests/nanoisa/test_nvm_format_v2
	@rm -f tests/nanoisa/test_nvm_format_v2

.PHONY: test-fuzz-malformed
test-fuzz-malformed: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	@echo "Running NanoISA malformed-bytecode / fuzz tests..."
	$(CC) $(CFLAGS) -o tests/nanoisa/test_fuzz_malformed \
		tests/nanoisa/test_fuzz_malformed.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS)
	@./tests/nanoisa/test_fuzz_malformed
	@rm -f tests/nanoisa/test_fuzz_malformed

.PHONY: test-value
test-value: $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	@echo "Running NanoVM value tests..."
	$(CC) $(CFLAGS) -o tests/nanovm/test_value \
		tests/nanovm/test_value.c $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) \
		$(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@./tests/nanovm/test_value
	@rm -f tests/nanovm/test_value

.PHONY: test-intern
test-intern: $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	@echo "Running NanoVM string interning tests..."
	$(CC) $(CFLAGS) -o tests/nanovm/test_intern \
		tests/nanovm/test_intern.c $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) \
		$(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@./tests/nanovm/test_intern
	@rm -f tests/nanovm/test_intern

# Forth session runtime (mutable NvmModule + persistent VmState + Forth stacks)
FORTH_DIR = $(SRC_DIR)/forth
FORTH_SOURCES = $(FORTH_DIR)/forth_session.c
FORTH_OBJECTS = $(patsubst $(FORTH_DIR)/%.c,$(OBJ_DIR)/forth/%.o,$(FORTH_SOURCES))

$(OBJ_DIR)/forth/%.o: $(FORTH_DIR)/%.c $(FORTH_DIR)/forth_session.h | $(OBJ_DIR)/forth
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJ_DIR)/forth:
	mkdir -p $(OBJ_DIR)/forth

ifeq ($(UNAME_S),Darwin)
NANO_FORTH_EXPORT = -Wl,-export_dynamic
else
NANO_FORTH_EXPORT =
endif

$(BIN_DIR)/nano_forth: $(FORTH_DIR)/forth_repl.c $(FORTH_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) | $(BIN_DIR)
	$(CC) $(CFLAGS) -o $@ $(FORTH_DIR)/forth_repl.c $(FORTH_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) \
		$(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS) $(NANO_FORTH_EXPORT)

$(BIN_DIR)/forth: $(BIN_DIR)/nano_forth
	cp $< $@

.PHONY: nano_forth
nano_forth: $(BIN_DIR)/forth

.PHONY: test-forth-session
test-forth-session: $(FORTH_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	@echo "Running Forth session runtime tests..."
	$(CC) $(CFLAGS) -o tests/forth/test_forth_session \
		tests/forth/test_forth_session.c $(FORTH_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) \
		$(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@./tests/forth/test_forth_session
	@rm -f tests/forth/test_forth_session

# Nano Scheme laboratory frontend (bounded subset → verified NanoISA)
SCHEME_DIR = $(SRC_DIR)/scheme
SCHEME_SOURCES = $(SCHEME_DIR)/scheme.c
SCHEME_OBJECTS = $(patsubst $(SCHEME_DIR)/%.c,$(OBJ_DIR)/scheme/%.o,$(SCHEME_SOURCES))

$(OBJ_DIR)/scheme/%.o: $(SCHEME_DIR)/%.c $(SCHEME_DIR)/scheme.h | $(OBJ_DIR)/scheme
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJ_DIR)/scheme:
	mkdir -p $(OBJ_DIR)/scheme

.PHONY: test-scheme
test-scheme: $(SCHEME_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	@echo "Running Nano Scheme laboratory tests..."
	$(CC) $(CFLAGS) -o tests/scheme/test_scheme \
		tests/scheme/test_scheme.c $(SCHEME_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) \
		$(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(TIMEOUT_CMD) ./tests/scheme/test_scheme
	@rm -f tests/scheme/test_scheme

# Nano ML laboratory frontend (bounded subset → verified NanoISA)
ML_DIR = $(SRC_DIR)/ml
ML_SOURCES = $(ML_DIR)/ml.c
ML_OBJECTS = $(patsubst $(ML_DIR)/%.c,$(OBJ_DIR)/ml/%.o,$(ML_SOURCES))

$(OBJ_DIR)/ml/%.o: $(ML_DIR)/%.c $(ML_DIR)/ml.h | $(OBJ_DIR)/ml
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJ_DIR)/ml:
	mkdir -p $(OBJ_DIR)/ml

.PHONY: test-ml
test-ml: $(ML_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	@echo "Running Nano ML laboratory tests..."
	$(CC) $(CFLAGS) -o tests/ml/test_ml \
		tests/ml/test_ml.c $(ML_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) \
		$(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(TIMEOUT_CMD) ./tests/ml/test_ml
	@rm -f tests/ml/test_ml

# Nano Actor laboratory frontend (bounded subset → verified NanoISA)
ACTOR_DIR = $(SRC_DIR)/actor
ACTOR_SOURCES = $(ACTOR_DIR)/actor.c
ACTOR_OBJECTS = $(patsubst $(ACTOR_DIR)/%.c,$(OBJ_DIR)/actor/%.o,$(ACTOR_SOURCES))

$(OBJ_DIR)/actor/%.o: $(ACTOR_DIR)/%.c $(ACTOR_DIR)/actor.h | $(OBJ_DIR)/actor
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJ_DIR)/actor:
	mkdir -p $(OBJ_DIR)/actor

.PHONY: test-actor
test-actor: $(ACTOR_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	@echo "Running Nano Actor laboratory tests..."
	$(CC) $(CFLAGS) -o tests/actor/test_actor \
		tests/actor/test_actor.c $(ACTOR_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) \
		$(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(TIMEOUT_CMD) ./tests/actor/test_actor
	@rm -f tests/actor/test_actor

# Nano Dataflow laboratory frontend (bounded subset → verified NanoISA)
DATAFLOW_DIR = $(SRC_DIR)/dataflow
DATAFLOW_SOURCES = $(DATAFLOW_DIR)/dataflow.c
DATAFLOW_OBJECTS = $(patsubst $(DATAFLOW_DIR)/%.c,$(OBJ_DIR)/dataflow/%.o,$(DATAFLOW_SOURCES))

$(OBJ_DIR)/dataflow/%.o: $(DATAFLOW_DIR)/%.c $(DATAFLOW_DIR)/dataflow.h | $(OBJ_DIR)/dataflow
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJ_DIR)/dataflow:
	mkdir -p $(OBJ_DIR)/dataflow

.PHONY: test-dataflow
test-dataflow: $(DATAFLOW_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	@echo "Running Nano Dataflow laboratory tests..."
	$(CC) $(CFLAGS) -o tests/dataflow/test_dataflow \
		tests/dataflow/test_dataflow.c $(DATAFLOW_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) \
		$(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(TIMEOUT_CMD) ./tests/dataflow/test_dataflow
	@rm -f tests/dataflow/test_dataflow

# Nano Object laboratory frontend (bounded subset → verified NanoISA)
OBJECT_DIR = $(SRC_DIR)/object
OBJECT_SOURCES = $(OBJECT_DIR)/object.c
OBJECT_OBJECTS = $(patsubst $(OBJECT_DIR)/%.c,$(OBJ_DIR)/object/%.o,$(OBJECT_SOURCES))

$(OBJ_DIR)/object/%.o: $(OBJECT_DIR)/%.c $(OBJECT_DIR)/object.h | $(OBJ_DIR)/object
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJ_DIR)/object:
	mkdir -p $(OBJ_DIR)/object

.PHONY: test-object
test-object: $(OBJECT_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	@echo "Running Nano Object laboratory tests..."
	$(CC) $(CFLAGS) -o tests/object/test_object \
		tests/object/test_object.c $(OBJECT_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) \
		$(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(TIMEOUT_CMD) ./tests/object/test_object
	@rm -f tests/object/test_object

# Nano Shell laboratory frontend (bounded subset → verified NanoISA)
SHELL_DIR = $(SRC_DIR)/shell
SHELL_SOURCES = $(SHELL_DIR)/shell.c
SHELL_OBJECTS = $(patsubst $(SHELL_DIR)/%.c,$(OBJ_DIR)/shell/%.o,$(SHELL_SOURCES))

$(OBJ_DIR)/shell/%.o: $(SHELL_DIR)/%.c $(SHELL_DIR)/shell.h | $(OBJ_DIR)/shell
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJ_DIR)/shell:
	mkdir -p $(OBJ_DIR)/shell

.PHONY: test-shell
test-shell: $(SHELL_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	@echo "Running Nano Shell laboratory tests..."
	$(CC) $(CFLAGS) -o tests/shell/test_shell \
		tests/shell/test_shell.c $(SHELL_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) \
		$(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(TIMEOUT_CMD) ./tests/shell/test_shell
	@rm -f tests/shell/test_shell

# Nano Logic laboratory frontend (bounded Datalog → verified NanoISA)
LOGIC_DIR = $(SRC_DIR)/logic
LOGIC_SOURCES = $(LOGIC_DIR)/logic.c
LOGIC_OBJECTS = $(patsubst $(LOGIC_DIR)/%.c,$(OBJ_DIR)/logic/%.o,$(LOGIC_SOURCES))

$(OBJ_DIR)/logic/%.o: $(LOGIC_DIR)/%.c $(LOGIC_DIR)/logic.h | $(OBJ_DIR)/logic
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJ_DIR)/logic:
	mkdir -p $(OBJ_DIR)/logic

.PHONY: test-logic
test-logic: $(LOGIC_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	@echo "Running Nano Logic laboratory tests..."
	$(CC) $(CFLAGS) -o tests/logic/test_logic \
		tests/logic/test_logic.c $(LOGIC_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) \
		$(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(TIMEOUT_CMD) ./tests/logic/test_logic
	@rm -f tests/logic/test_logic

# 4.6 frontend matrix (shared library, equivalent fixtures, measurements)
FRONTEND_MATRIX_OBJECTS = $(SCHEME_OBJECTS) $(ML_OBJECTS) $(ACTOR_OBJECTS) \
	$(DATAFLOW_OBJECTS) $(OBJECT_OBJECTS) $(SHELL_OBJECTS) $(LOGIC_OBJECTS)

.PHONY: test-frontend-matrix
test-frontend-matrix: $(FRONTEND_MATRIX_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	@echo "Running 4.6 frontend matrix tests..."
	$(CC) $(CFLAGS) -o tests/frontend/test_frontend_matrix \
		tests/frontend/test_frontend_matrix.c $(FRONTEND_MATRIX_OBJECTS) \
		$(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(TIMEOUT_CMD) ./tests/frontend/test_frontend_matrix
	@rm -f tests/frontend/test_frontend_matrix

.PHONY: test-forth-pty
test-forth-pty: $(BIN_DIR)/forth
	@echo "Running Forth PTY REPL liveness tests..."
	$(CC) $(CFLAGS) -Imodules/pty -o tests/forth/test_forth_pty_repl \
		tests/forth/test_forth_pty_repl.c modules/pty/pty.c
	@./tests/forth/test_forth_pty_repl
	@rm -f tests/forth/test_forth_pty_repl

.PHONY: test-forth-ide-smoke
test-forth-ide-smoke: $(BIN_DIR)/forth
	@echo "Running Forth IDE build and graphical smoke..."
	@chmod +x tests/test_forth_ide_smoke.sh
	@bash tests/test_forth_ide_smoke.sh

.PHONY: test-units
test-units: test-inline-union-match test-callee-snapshots test-nanoisa test-nanoisa-module test-nanoisa-dump test-nanovm test-nanovirt test-optimizer test-diagnostics test-module-metadata test-type-infer test-opt-passes test-eval test-bench test-nano-eval test-nano-emacs-worker test-coroutine-scheduler test-runtime-lists test-ffi test-effects test-typechecker test-env-scoping test-parser test-transpiler test-nl-string test-refcount-gc test-pgo-pass test-docgen test-fmt test-channel test-proptest-unit test-vm-builtins test-verifier test-value test-intern test-forth-session test-scheme test-ml test-actor test-dataflow test-object test-shell test-logic test-frontend-matrix test-dyn-array test-gc-struct test-cop-protocol test-cop-fuzz test-vm-ffi test-wrapper-gen test-nanocore test-ringbuf test-fuzz-malformed test-nvm-format-v2 test-nvm-v2-cursor test-nvm-v2-constants test-nvm-v2-signatures test-nvm-v2-layouts test-nvm-v2-functions test-nvm-v2-imports test-nvm-v2-module test-nvm-v2-convert test-nvm-v2-endtoend test-nvm2c test-nanoisa-src-nano test-frontend-contract test-disasm-roundtrip test-verify-all-programs test-asm-examples test-dispatch-equivalence test-bcp47 test-utf8 test-catalog test-nsi test-nsi-gen test-nsi-runtime test-nsi-manifest test-nsi-cap test-nsi-shm test-nsi-fabric test-nsi-policy test-nsi-journal test-nsi-obs test-log-utf8 test-unicode-ffi
	@echo "Running C unit tests..."
	@# Detect which instrumentation is present in object files
	@if nm obj/lexer.o 2>/dev/null | grep -q "__asan"; then \
		echo "  (Sanitizer instrumentation detected in objects - linking with sanitizer flags)"; \
		$(CC) $(CFLAGS) $(SANITIZE_FLAGS) -o tests/test_transpiler tests/test_transpiler.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS) $(SANITIZE_FLAGS); \
	elif ls obj/*.gcno >/dev/null 2>&1; then \
		echo "  (Coverage instrumentation detected - linking with coverage flags)"; \
		$(CC) $(CFLAGS) $(COVERAGE_FLAGS) -o tests/test_transpiler tests/test_transpiler.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS) $(COVERAGE_FLAGS); \
	else \
		$(CC) $(CFLAGS) -o tests/test_transpiler tests/test_transpiler.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS); \
	fi
	@./tests/test_transpiler
	@rm -f tests/test_transpiler

# Property-based test oracle smoke tests
.PHONY: test-proptest
test-proptest: $(INTERPRETER)
	@echo "Running proptest smoke tests..."
	@bash tests/test_proptest.sh
	@echo "proptest smoke tests passed."

.PHONY: test-interpreter-examples
test-interpreter-examples: $(INTERPRETER)
	@echo "Running language examples under bin/nano..."
	@bash tests/test_interpreter_language_examples.sh

.PHONY: test-nanoc-bench
test-nanoc-bench: $(COMPILER)
	@echo "Running nanoc --bench contract..."
	@bash tests/test_nanoc_bench.sh

# GLUT initialization boundary tests.
# Unit-tests modules/glut/glut_init.c against a stub GLUT, guards every call
# site, and checks macOS resolves Apple's GLUT framework. Needs no display.
.PHONY: test-glut-init
test-glut-init:
	@bash tests/test_opengl_glut_init.sh

# The same checks plus the launch smoke, which opens real example windows.
# Interactive by nature, so it is never part of test or release runs.
.PHONY: test-glut-launch
test-glut-launch:
	@bash tests/test_opengl_glut_init.sh --launch

# CI dependency-install helper tests.
# Drives scripts/ci-apt-install.sh and scripts/ci-brew-install.sh against
# stubbed package managers, so it needs no apt, no Homebrew, and no network.
.PHONY: test-ci-deps
test-ci-deps:
	@bash tests/test_ci_dependency_install.sh

# Forth 2012 pins plus Gforth differential runs of pi.fs. Needs no compiler.
# Gforth is required in CI; missing locally skips the interpreter cases after
# the pin-consistency checks.
.PHONY: test-forth-gforth-diff
test-forth-gforth-diff:
	@chmod +x tests/test_forth_gforth_diff.sh
	@bash tests/test_forth_gforth_diff.sh

# Jackson v0.15.0 vendor pin, Core-evidence classification, and the INCLUDE
# gap. Does not run optional word sets. Does not claim Core.
.PHONY: test-forth-jackson
test-forth-jackson: $(BIN_DIR)/forth $(FORTH_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	@echo "Running Jackson Forth-2012 vendor and INCLUDE-gap tests..."
	@$(TIMEOUT_CMD) $(CC) $(CFLAGS) -o tests/forth/test_forth_include_gap \
		tests/forth/test_forth_include_gap.c $(FORTH_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) \
		$(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@chmod +x tests/test_forth_jackson.sh
	@$(TIMEOUT_CMD) bash tests/test_forth_jackson.sh
	@rm -f tests/forth/test_forth_include_gap

# Load Jackson Core evidence through C file-source REFILL. Does not claim
# File Access. Fails if any Core case fails. I still do not claim Core as a banner.
.PHONY: test-forth-core
test-forth-core: $(FORTH_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	@echo "Running Jackson Core via C file-source REFILL..."
	@$(TIMEOUT_CMD) $(CC) $(CFLAGS) -o tests/forth/test_forth_core_load \
		tests/forth/test_forth_core_load.c $(FORTH_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) \
		$(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(TIMEOUT_CMD) ./tests/forth/test_forth_core_load
	@rm -f tests/forth/test_forth_core_load

# Load Jackson Core Ext after Core evidence. Not Core. Not a Standard System.
.PHONY: test-forth-coreext
test-forth-coreext: $(FORTH_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	@echo "Running Jackson Core Ext via C file-source REFILL..."
	@$(TIMEOUT_CMD) $(CC) $(CFLAGS) -o tests/forth/test_forth_core_load \
		tests/forth/test_forth_core_load.c $(FORTH_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) \
		$(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(TIMEOUT_CMD) ./tests/forth/test_forth_core_load \
		tests/forth/vendor/gerryjackson/src/prelimtest.fth \
		tests/forth/vendor/gerryjackson/src/tester.fr \
		tests/forth/vendor/gerryjackson/src/core.fr \
		tests/forth/vendor/gerryjackson/src/coreplustest.fth \
		tests/forth/vendor/gerryjackson/src/errorreport.fth \
		tests/forth/vendor/gerryjackson/src/utilities.fth \
		tests/forth/vendor/gerryjackson/src/coreexttest.fth
	@rm -f tests/forth/test_forth_core_load

# Load Jackson Exception after Core evidence. Not File Access. Not a Standard System.
.PHONY: test-forth-exception
test-forth-exception: $(FORTH_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	@echo "Running Jackson Exception via C file-source REFILL..."
	@$(TIMEOUT_CMD) $(CC) $(CFLAGS) -o tests/forth/test_forth_core_load \
		tests/forth/test_forth_core_load.c $(FORTH_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) \
		$(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(TIMEOUT_CMD) ./tests/forth/test_forth_core_load \
		tests/forth/vendor/gerryjackson/src/prelimtest.fth \
		tests/forth/vendor/gerryjackson/src/tester.fr \
		tests/forth/vendor/gerryjackson/src/core.fr \
		tests/forth/vendor/gerryjackson/src/coreplustest.fth \
		tests/forth/vendor/gerryjackson/src/errorreport.fth \
		tests/forth/vendor/gerryjackson/src/utilities.fth \
		tests/forth/vendor/gerryjackson/src/exceptiontest.fth
	@rm -f tests/forth/test_forth_core_load

# Load Jackson Double after Core evidence. Not a Standard System.
.PHONY: test-forth-double
test-forth-double: $(FORTH_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	@echo "Running Jackson Double via C file-source REFILL..."
	@$(TIMEOUT_CMD) $(CC) $(CFLAGS) -o tests/forth/test_forth_core_load \
		tests/forth/test_forth_core_load.c $(FORTH_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) \
		$(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(TIMEOUT_CMD) ./tests/forth/test_forth_core_load \
		tests/forth/vendor/gerryjackson/src/prelimtest.fth \
		tests/forth/vendor/gerryjackson/src/tester.fr \
		tests/forth/vendor/gerryjackson/src/core.fr \
		tests/forth/vendor/gerryjackson/src/coreplustest.fth \
		tests/forth/vendor/gerryjackson/src/errorreport.fth \
		tests/forth/vendor/gerryjackson/src/utilities.fth \
		tests/forth/vendor/gerryjackson/src/doubletest.fth
	@rm -f tests/forth/test_forth_core_load

# Load Jackson String after Core evidence. Not a Standard System.
.PHONY: test-forth-string
test-forth-string: $(FORTH_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	@echo "Running Jackson String via C file-source REFILL..."
	@$(TIMEOUT_CMD) $(CC) $(CFLAGS) -o tests/forth/test_forth_core_load \
		tests/forth/test_forth_core_load.c $(FORTH_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) \
		$(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(TIMEOUT_CMD) ./tests/forth/test_forth_core_load \
		tests/forth/vendor/gerryjackson/src/prelimtest.fth \
		tests/forth/vendor/gerryjackson/src/tester.fr \
		tests/forth/vendor/gerryjackson/src/core.fr \
		tests/forth/vendor/gerryjackson/src/coreplustest.fth \
		tests/forth/vendor/gerryjackson/src/errorreport.fth \
		tests/forth/vendor/gerryjackson/src/utilities.fth \
		tests/forth/vendor/gerryjackson/src/stringtest.fth
	@rm -f tests/forth/test_forth_core_load

# Load Jackson File Access after Core evidence and Core Ext helpers. Not a Standard System.
.PHONY: test-forth-file
test-forth-file: $(FORTH_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	@echo "Running Jackson File Access via C file-source REFILL..."
	@$(TIMEOUT_CMD) $(CC) $(CFLAGS) -o tests/forth/test_forth_core_load \
		tests/forth/test_forth_core_load.c $(FORTH_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) \
		$(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(TIMEOUT_CMD) ./tests/forth/test_forth_core_load \
		tests/forth/vendor/gerryjackson/src/prelimtest.fth \
		tests/forth/vendor/gerryjackson/src/tester.fr \
		tests/forth/vendor/gerryjackson/src/core.fr \
		tests/forth/vendor/gerryjackson/src/coreplustest.fth \
		tests/forth/vendor/gerryjackson/src/errorreport.fth \
		tests/forth/vendor/gerryjackson/src/utilities.fth \
		tests/forth/vendor/gerryjackson/src/coreexttest.fth \
		tests/forth/vendor/gerryjackson/src/filetest.fth
	@rm -f tests/forth/test_forth_core_load fatest1.txt FATEST2.TXT fatest3.txt

# Load Jackson Memory-Allocation after Core evidence. Not a Standard System.
.PHONY: test-forth-memory
test-forth-memory: $(FORTH_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	@echo "Running Jackson Memory-Allocation via C file-source REFILL..."
	@$(TIMEOUT_CMD) $(CC) $(CFLAGS) -o tests/forth/test_forth_core_load \
		tests/forth/test_forth_core_load.c $(FORTH_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) \
		$(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(TIMEOUT_CMD) ./tests/forth/test_forth_core_load \
		tests/forth/vendor/gerryjackson/src/prelimtest.fth \
		tests/forth/vendor/gerryjackson/src/tester.fr \
		tests/forth/vendor/gerryjackson/src/core.fr \
		tests/forth/vendor/gerryjackson/src/coreplustest.fth \
		tests/forth/vendor/gerryjackson/src/errorreport.fth \
		tests/forth/vendor/gerryjackson/src/utilities.fth \
		tests/forth/vendor/gerryjackson/src/memorytest.fth
	@rm -f tests/forth/test_forth_core_load

# Load Jackson Locals after Core evidence. Not a Standard System.
.PHONY: test-forth-locals
test-forth-locals: $(FORTH_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	@echo "Running Jackson Locals via C file-source REFILL..."
	@$(TIMEOUT_CMD) $(CC) $(CFLAGS) -o tests/forth/test_forth_core_load \
		tests/forth/test_forth_core_load.c $(FORTH_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) \
		$(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(TIMEOUT_CMD) ./tests/forth/test_forth_core_load \
		tests/forth/vendor/gerryjackson/src/prelimtest.fth \
		tests/forth/vendor/gerryjackson/src/tester.fr \
		tests/forth/vendor/gerryjackson/src/core.fr \
		tests/forth/vendor/gerryjackson/src/coreplustest.fth \
		tests/forth/vendor/gerryjackson/src/errorreport.fth \
		tests/forth/vendor/gerryjackson/src/utilities.fth \
		tests/forth/vendor/gerryjackson/src/localstest.fth
	@rm -f tests/forth/test_forth_core_load

# Load Jackson Facility after Core evidence. Not a Standard System.
.PHONY: test-forth-facility
test-forth-facility: $(FORTH_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	@echo "Running Jackson Facility via C file-source REFILL..."
	@$(TIMEOUT_CMD) $(CC) $(CFLAGS) -o tests/forth/test_forth_core_load \
		tests/forth/test_forth_core_load.c $(FORTH_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) \
		$(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(TIMEOUT_CMD) ./tests/forth/test_forth_core_load \
		tests/forth/vendor/gerryjackson/src/prelimtest.fth \
		tests/forth/vendor/gerryjackson/src/tester.fr \
		tests/forth/vendor/gerryjackson/src/core.fr \
		tests/forth/vendor/gerryjackson/src/coreplustest.fth \
		tests/forth/vendor/gerryjackson/src/errorreport.fth \
		tests/forth/vendor/gerryjackson/src/utilities.fth \
		tests/forth/vendor/gerryjackson/src/facilitytest.fth
	@rm -f tests/forth/test_forth_core_load

# Load Jackson Programming Tools after Core evidence. Not a Standard System.
.PHONY: test-forth-tools
test-forth-tools: $(FORTH_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	@echo "Running Jackson Programming Tools via C file-source REFILL..."
	@$(TIMEOUT_CMD) $(CC) $(CFLAGS) -o tests/forth/test_forth_core_load \
		tests/forth/test_forth_core_load.c $(FORTH_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) \
		$(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(TIMEOUT_CMD) ./tests/forth/test_forth_core_load \
		tests/forth/vendor/gerryjackson/src/prelimtest.fth \
		tests/forth/vendor/gerryjackson/src/tester.fr \
		tests/forth/vendor/gerryjackson/src/core.fr \
		tests/forth/vendor/gerryjackson/src/coreplustest.fth \
		tests/forth/vendor/gerryjackson/src/errorreport.fth \
		tests/forth/vendor/gerryjackson/src/utilities.fth \
		tests/forth/vendor/gerryjackson/src/toolstest.fth
	@rm -f tests/forth/test_forth_core_load

# Load Jackson Floating-Point after Core evidence. Not a Standard System.
.PHONY: test-forth-float
test-forth-float: $(FORTH_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	@echo "Running Jackson Floating-Point via C file-source REFILL..."
	@$(TIMEOUT_CMD) $(CC) $(CFLAGS) -o tests/forth/test_forth_core_load \
		tests/forth/test_forth_core_load.c $(FORTH_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) \
		$(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(TIMEOUT_CMD) ./tests/forth/test_forth_core_load \
		tests/forth/vendor/gerryjackson/src/prelimtest.fth \
		tests/forth/vendor/gerryjackson/src/tester.fr \
		tests/forth/vendor/gerryjackson/src/core.fr \
		tests/forth/vendor/gerryjackson/src/coreplustest.fth \
		tests/forth/vendor/gerryjackson/src/errorreport.fth \
		tests/forth/vendor/gerryjackson/src/utilities.fth \
		tests/forth/vendor/gerryjackson/src/fp/ak-fp-test.fth
	@rm -f tests/forth/test_forth_core_load

# Load Jackson Block after Core evidence. Not a Standard System.
# Disposable RAM image; Jackson overwrites blocks 20-29.
.PHONY: test-forth-block
test-forth-block: $(FORTH_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	@echo "Running Jackson Block via C file-source REFILL..."
	@$(TIMEOUT_CMD) $(CC) $(CFLAGS) -o tests/forth/test_forth_core_load \
		tests/forth/test_forth_core_load.c $(FORTH_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) \
		$(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(TIMEOUT_CMD) ./tests/forth/test_forth_core_load \
		tests/forth/vendor/gerryjackson/src/prelimtest.fth \
		tests/forth/vendor/gerryjackson/src/tester.fr \
		tests/forth/vendor/gerryjackson/src/core.fr \
		tests/forth/vendor/gerryjackson/src/coreplustest.fth \
		tests/forth/vendor/gerryjackson/src/errorreport.fth \
		tests/forth/vendor/gerryjackson/src/utilities.fth \
		tests/forth/vendor/gerryjackson/src/blocktest.fth
	@rm -f tests/forth/test_forth_core_load

# 280 T{ cases in examples/language/forth/ via Jackson tester.fr. Not Core.
.PHONY: test-forth-examples
test-forth-examples: $(FORTH_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	@echo "Running 280 example T{ cases via C file-source REFILL..."
	@$(TIMEOUT_CMD) $(CC) $(CFLAGS) -o tests/forth/test_forth_core_load \
		tests/forth/test_forth_core_load.c $(FORTH_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) \
		$(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(TIMEOUT_CMD) ./tests/forth/test_forth_core_load \
		tests/forth/vendor/gerryjackson/src/tester.fr \
		examples/language/forth/session_prelude.fs \
		examples/language/forth/test_arithmetic.fs \
		examples/language/forth/test_stack.fs \
		examples/language/forth/test_compare.fs \
		examples/language/forth/test_bitwise.fs \
		examples/language/forth/test_memory.fs \
		examples/language/forth/test_rstack.fs \
		examples/language/forth/test_control.fs \
		examples/language/forth/test_words.fs \
		examples/language/forth/test_base.fs
	@rm -f tests/forth/test_forth_core_load

# Load Jackson Search Order after Core evidence. Not a Standard System.
.PHONY: test-forth-searchorder
test-forth-searchorder: $(FORTH_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	@echo "Running Jackson Search Order via C file-source REFILL..."
	@$(TIMEOUT_CMD) $(CC) $(CFLAGS) -o tests/forth/test_forth_core_load \
		tests/forth/test_forth_core_load.c $(FORTH_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) \
		$(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(TIMEOUT_CMD) ./tests/forth/test_forth_core_load \
		tests/forth/vendor/gerryjackson/src/prelimtest.fth \
		tests/forth/vendor/gerryjackson/src/tester.fr \
		tests/forth/vendor/gerryjackson/src/core.fr \
		tests/forth/vendor/gerryjackson/src/coreplustest.fth \
		tests/forth/vendor/gerryjackson/src/errorreport.fth \
		tests/forth/vendor/gerryjackson/src/utilities.fth \
		tests/forth/vendor/gerryjackson/src/searchordertest.fth
	@rm -f tests/forth/test_forth_core_load

# Module validator: keg-only pkg-config prefixes and Darwin/brew hints.
# scripts/validate-modules.sh is `make modules`; this pins the two macOS
# lies it used to tell (missing readline, apt-get remediation).
.PHONY: test-validate-modules
test-validate-modules:
	@bash tests/test_validate_modules.sh

# make launcher must build sdl_example_launcher even when SDL_AVAILABLE is no,
# so Linux hosts without libsdl2-dev do not exec a skipped binary (Error 127).
.PHONY: test-launcher-makefile
test-launcher-makefile:
	@bash tests/test_launcher_makefile.sh

# A cached module object says nothing about whether this host still has the
# dev package, so system dependencies must be re-checked on every build.
.PHONY: test-module-install-policy
test-module-install-policy: $(OBJ_DIR)/cJSON.o $(OBJ_DIR)/utf8.o $(OBJ_DIR)/runtime/module_build_dir.o
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_module_install_policy tests/test_module_install_policy.c $^ $(LDFLAGS)
	@$(OBJ_DIR)/test_module_install_policy

.PHONY: test-module-dep-recheck
test-module-dep-recheck: $(COMPILER_C) test-module-install-policy test-module-builder-cache
	@bash tests/test_module_dep_recheck.sh
	@python3 tests/test_native_module_generation_selection.py

.PHONY: test-failed-import-publication
.PHONY: test-module-builder-cache
.PHONY: test-mac-command-boundary
test-mac-command-boundary: $(COMPILER_C) nano_virt nano_vm
	@python3 tests/test_mac_command_boundary.py
	@python3 tests/test_process_capture.py

test-units: test-module-builder-cache test-mac-command-boundary

.PHONY: test-empty-record-array-fields
.PHONY: test-directory-walk
.PHONY: test-dyn-array-allocation
test-dyn-array-allocation:
	@mkdir -p $(OBJ_DIR)
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_dyn_array_allocation tests/test_dyn_array_allocation.c \
		src/runtime/gc.c src/runtime/gc_struct.c
	@$(OBJ_DIR)/test_dyn_array_allocation
	$(CC) $(CFLAGS) -DNDEBUG -o $(OBJ_DIR)/test_dyn_array_allocation_release tests/test_dyn_array_allocation.c \
		src/runtime/gc.c src/runtime/gc_struct.c
	@$(OBJ_DIR)/test_dyn_array_allocation_release

test-units: test-dyn-array-allocation
.PHONY: test-array-adapter-boundaries
.PHONY: test-sdl-image-arrays
test-sdl-image-arrays:
	python3 -m unittest tests.test_sdl_image_array_boundary

test-array-adapter-boundaries:
	@python3 -m unittest tests.test_array_adapter_boundaries

test-units: test-array-adapter-boundaries test-sdl-image-arrays

.PHONY: test-walk-result-release
test-walk-result-release: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -UNDEBUG -o $(OBJ_DIR)/test_walk_result_release tests/test_walk_result_release.c modules/std/fs.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(OBJ_DIR)/test_walk_result_release

test-directory-walk: $(COMPILER_C) nano_virt nano_vm test-walk-result-release
	@python3 -m unittest tests.test_directory_walk

test-units: test-directory-walk

test-empty-record-array-fields: $(COMPILER_C) nano_virt nano_vm
	@python3 tests/test_empty_record_array_fields.py

test-units: test-empty-record-array-fields
test-module-builder-cache: $(OBJ_DIR)/cJSON.o $(OBJ_DIR)/utf8.o $(OBJ_DIR)/runtime/module_build_dir.o
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_module_builder_cache tests/test_module_builder_cache.c $^ $(LDFLAGS)
	@$(OBJ_DIR)/test_module_builder_cache

$(OBJ_DIR)/test_module_assembly_workers: tests/test_module_assembly_workers.c src/module_builder.c $(OBJ_DIR)/cJSON.o $(OBJ_DIR)/utf8.o $(OBJ_DIR)/runtime/module_build_dir.o
	$(CC) $(CFLAGS) -o $@ tests/test_module_assembly_workers.c $(OBJ_DIR)/cJSON.o $(OBJ_DIR)/utf8.o $(OBJ_DIR)/runtime/module_build_dir.o $(LDFLAGS)

.PHONY: test-module-assembly-workers
test-module-assembly-workers: $(OBJ_DIR)/test_module_assembly_workers
	@python3 -m unittest -v tests.test_module_assembly_workers

test-units: test-module-assembly-workers

test-failed-import-publication: nano_virt
	@bash tests/test_failed_import_publication.sh

.PHONY: test-negative
test-negative: $(COMPILER)
	@bash tests/run_negative_tests.sh

.PHONY: test-runtime-failures
test-runtime-failures: $(COMPILER_C)
	@bash tests/test_runtime_failures.sh $(COMPILER_C)

.PHONY: test-compiler-contracts
test-compiler-contracts: $(COMPILER_C)
	@bash tests/test_compiler_contracts.sh $(COMPILER_C)
	@python3 tests/test_imported_callback_typedefs.py
	@python3 -m unittest tests.test_callback_shadows

# Focused native example regressions that previously escaped CI.
.PHONY: test-examples-regressions
$(OBJ_DIR)/test_http_server_boundaries: tests/test_http_server_boundaries.c modules/http_server/http_server.c modules/http_server/http_server.h
	@mkdir -p $(OBJ_DIR)
	$(CC) $(CFLAGS) -UNDEBUG $(shell pkg-config --cflags libuv) -o $@ tests/test_http_server_boundaries.c $(shell pkg-config --libs libuv) $(LDFLAGS)
test-examples-regressions: $(COMPILER_C) $(OBJ_DIR)/test_http_server_boundaries
	@python3 -c 'import sys; from tests.native_process import run_captured; r=run_captured([sys.argv[1]],timeout=60); sys.stdout.buffer.write(r.stdout); sys.stderr.buffer.write(r.stderr); sys.exit(r.returncode)' $(OBJ_DIR)/test_http_server_boundaries
	@bash tests/test_examples_regressions.sh

# NanoVM example coverage.
# Every eligible example must lower to NanoISA bytecode, and the exclusion list
# in examples/Makefile must stay honest: an example that compiles, or that the
# native compiler accepts, is not a valid exclusion. Needs nanoc_c as well as
# the VM tools so it can tell a NanoVirt gap from a broken source.
.PHONY: test-dispatch-equivalence
test-dispatch-gate:
	python3 -m unittest tests.test_dispatch_gate

.PHONY: test-dispatch-gate
test-units: test-dispatch-gate

test-dispatch-equivalence: nano_virt
	@bash tests/test_dispatch_equivalence.sh

.PHONY: test-asm-examples
test-asm-examples: nanoisa_dump nano_vm
	@bash tests/test_asm_examples.sh

.PHONY: test-verify-all-programs
.PHONY: test-verify-only
test-verify-only: nano_virt nano_vm
	python3 tests/test_verify_only.py
	python3 tests/test_verify_gate.py

test-verify-all-programs: nano_virt nano_vm test-verify-only
	@bash tests/test_verify_all_programs.sh

.PHONY: test-vm-examples
test-vm-examples: nano_virt nano_vm $(COMPILER) test-dispatch-callbacks test-mixer-callbacks
	@python3 tests/test_vm_example_reporting.py
	@bash tests/test_vm_examples_coverage.sh

# Ring-buffer unit tests (no compiler or VM required)
.PHONY: test-ringbuf
test-ringbuf:
	@echo "Building tests/test_ringbuf..."
	@$(CC) -std=c99 -Wall -Wextra -Iinclude -o tests/test_ringbuf_bin tests/test_ringbuf.c
	@echo "Running ringbuf tests..."
	@./tests/test_ringbuf_bin
	@rm -f tests/test_ringbuf_bin
	@echo "ringbuf tests passed."

# Jackson word-set REFILL reloads Core for every set. Under gcov
# (-fprofile-arcs) that exceeds TEST_TIMEOUT. Build and Test already
# runs the suites. Pin and INCLUDE-gap still run under coverage.
FORTH_WORDSET_SKIP := $(if $(or $(findstring -fprofile-arcs,$(CFLAGS)),$(findstring --coverage,$(CFLAGS))),1,)

# Optional Jackson word sets plus Core evidence. Not a Standard System.
.PHONY: test-forth-wordsets
test-forth-wordsets:
	@echo "Checking Jackson Core evidence via C file-source REFILL..."
	@$(MAKE) --no-print-directory test-forth-core
	@echo ""
	@echo "Checking Jackson Core Ext evidence via C file-source REFILL..."
	@$(MAKE) --no-print-directory test-forth-coreext
	@echo ""
	@echo "Checking Jackson Exception evidence via C file-source REFILL..."
	@$(MAKE) --no-print-directory test-forth-exception
	@echo ""
	@echo "Checking Jackson Double evidence via C file-source REFILL..."
	@$(MAKE) --no-print-directory test-forth-double
	@echo ""
	@echo "Checking Jackson String evidence via C file-source REFILL..."
	@$(MAKE) --no-print-directory test-forth-string
	@echo ""
	@echo "Checking Jackson Search Order evidence via C file-source REFILL..."
	@$(MAKE) --no-print-directory test-forth-searchorder
	@echo ""
	@echo "Checking Jackson File Access evidence via C file-source REFILL..."
	@$(MAKE) --no-print-directory test-forth-file
	@echo ""
	@echo "Checking Jackson Memory-Allocation evidence via C file-source REFILL..."
	@$(MAKE) --no-print-directory test-forth-memory
	@echo ""
	@echo "Checking Jackson Locals evidence via C file-source REFILL..."
	@$(MAKE) --no-print-directory test-forth-locals
	@echo ""
	@echo "Checking Jackson Facility evidence via C file-source REFILL..."
	@$(MAKE) --no-print-directory test-forth-facility
	@echo ""
	@echo "Checking Jackson Programming Tools evidence via C file-source REFILL..."
	@$(MAKE) --no-print-directory test-forth-tools
	@echo ""
	@echo "Checking Jackson Floating-Point evidence via C file-source REFILL..."
	@$(MAKE) --no-print-directory test-forth-float
	@echo ""
	@echo "Checking Jackson Block evidence via C file-source REFILL..."
	@$(MAKE) --no-print-directory test-forth-block
	@echo ""
	@echo "Checking 280 example T{ cases via C file-source REFILL..."
	@$(MAKE) --no-print-directory test-forth-examples

# Core test implementation (used by all test variants)
.PHONY: test-impl
test-impl: test-units
	@python3 tests/test_test_compiler_selection.py
	@bash tests/test_make_header_dependencies.sh
	@$(MAKE) --no-print-directory test-bootstrap-dependencies
	@python3 tests/test_bootstrap_messages.py
	@python3 tests/test_module_compile_invocation.py
	@$(MAKE) --no-print-directory test-parser-recovery
	@python3 tests/test_list_generator.py
	@python3 tests/test_runtime_list_boundaries.py
	@$(MAKE) --no-print-directory test-locale-cli
	@$(MAKE) --no-print-directory test-src-utf8
	@$(MAKE) --no-print-directory test-locale-catalog
	@$(MAKE) --no-print-directory test-i18n-scripts
	@$(TIMEOUT_CMD) ./scripts/check_compiler_schema.sh
	@echo ""
	@echo "=========================================="
	@echo "Running Complete Test Suite"
	@echo "=========================================="
	@./tests/run_all_tests.sh
	@echo ""
	@echo "Testing malformed-input compiler contracts..."
	@$(MAKE) --no-print-directory test-negative
	@echo ""
	@echo "Testing runtime failure contracts..."
	@$(MAKE) --no-print-directory test-runtime-failures
	@echo ""
	@echo "Running self-hosted compiler tests..."
	@$(MAKE) --no-print-directory bootstrap1
	@if [ -f tests/selfhost/run_selfhost_tests.sh ]; then \
		./tests/selfhost/run_selfhost_tests.sh; \
	fi
	@echo ""
	@echo "Testing Markdown docgen (--doc-md)..."
	@bash tests/test_docgen_md.sh $(COMPILER_C)
	@echo ""
	@echo "Testing compiler output and analysis contracts..."
	@$(MAKE) --no-print-directory test-compiler-contracts
	@echo ""
	@echo "Testing equivalent programs across compiler backends..."
	@$(MAKE) --no-print-directory test-cross-backend
	@echo ""
	@echo "Testing the GLUT initialization boundary..."
	@$(MAKE) --no-print-directory test-glut-init
	@echo ""
	@echo "Testing the CI dependency-install helpers..."
	@bash tests/test_ci_dependency_install.sh
	@echo ""
	@echo "Testing the module validator..."
	@bash tests/test_validate_modules.sh
	@echo ""
	@echo "Testing the example launcher Makefile..."
	@bash tests/test_launcher_makefile.sh
	@echo ""
	@echo "Testing module dependency re-checks against a warm object cache..."
	@bash tests/test_module_dep_recheck.sh
	@python3 tests/test_native_module_generation_selection.py
	@echo ""
	@echo "Testing failed imports reject bytecode publication..."
	@bash tests/test_failed_import_publication.sh
	@echo ""
	@echo "Checking NanoVM example coverage..."
	@$(MAKE) --no-print-directory test-vm-examples
	@echo ""
	@echo "Checking stdlib documentation coverage..."
	@bash tests/check_stdlib_docs.sh
	@echo ""
	@echo "Checking Forth 2012 pins and Gforth differential runs..."
	@$(MAKE) --no-print-directory test-forth-gforth-diff
	@echo ""
	@echo "Checking Jackson word-set skip under coverage flags..."
	@chmod +x tests/test_forth_wordset_coverage_skip.sh
	@bash tests/test_forth_wordset_coverage_skip.sh
	@echo ""
	@echo "Checking Jackson Forth-2012 vendor pin, INCLUDE gap, and system label..."
	@$(MAKE) --no-print-directory test-forth-jackson
	@echo ""
	@echo "Compiling sdl_term module MVP..."
	@$(MAKE) --no-print-directory test-sdl-term-mvp
	@echo ""
ifeq ($(FORTH_WORDSET_SKIP),1)
	@echo "Skipping Jackson word-set REFILL, Forth PTY, and IDE smoke under coverage instrumentation."
	@echo "Build and Test already ran those suites. Pin and INCLUDE-gap still ran."
else
	@$(MAKE) --no-print-directory test-forth-wordsets
	@echo ""
	@echo "Checking Forth IDE PTY interpreter liveness..."
	@$(MAKE) --no-print-directory test-forth-pty
	@echo ""
	@echo "Checking Forth IDE build and graphical smoke..."
	@$(MAKE) --no-print-directory test-forth-ide-smoke
endif
	@echo ""
	@echo "Testing language examples under the tree-walking interpreter..."
	@$(MAKE) --no-print-directory test-interpreter-examples
	@echo ""
	@echo "Testing nanoc --bench measurements..."
	@$(MAKE) --no-print-directory test-nanoc-bench
	@echo ""
	@if [ -x $(INTERPRETER) ]; then \
		echo "Running property-based tests (interpreter)..."; \
		bash tests/test_proptest.sh; \
	else \
		echo "Skipping proptest: $(INTERPRETER) not built (run 'make build' first)"; \
	fi
	@echo ""
	@echo "✅ All tests completed!"
	@echo ""
	@echo "To build examples, run: make examples"

# Default test: Use most evolved compiler available (no bd dependency)
# NOTE: Wrap test runs with a timeout to avoid infinite compiler loops.
TEST_TIMEOUT ?= 1800
USERGUIDE_TIMEOUT ?= 2400
SHADOW_CHECK_TIMEOUT ?= 120
CMD_TIMEOUT ?= 600
TIMEOUT_CMD ?= perl -e 'alarm $(CMD_TIMEOUT); exec @ARGV; die "I cannot execute the requested command: $$!\n"'
# Bootstrap2 needs extended timeout due to self-hosted compiler performance
# See docs/BOOTSTRAP_PROFILING_2026-01-21.md for analysis
BOOTSTRAP2_TIMEOUT ?= 3600
BOOTSTRAP2_TIMEOUT_CMD ?= perl -e 'alarm $(BOOTSTRAP2_TIMEOUT); exec @ARGV; die "I cannot execute the requested command: $$!\n"'
# Examples need extended timeout since they build 100+ programs across multiple compilers
EXAMPLES_TIMEOUT ?= 2400
EXAMPLES_TIMEOUT_CMD ?= perl -e 'alarm $(EXAMPLES_TIMEOUT); exec @ARGV; die "I cannot execute the requested command: $$!\n"'
# Release needs extended timeout since it runs tests + git/gh operations
RELEASE_TIMEOUT ?= 2400
RELEASE_TIMEOUT_CMD ?= perl -e 'alarm $(RELEASE_TIMEOUT); exec @ARGV; die "I cannot execute the requested command: $$!\n"'
test: build shadow-check userguide-export
	@echo ""
	@echo "🎯 Testing with C REFERENCE compiler (nanoc_c)"
	@echo "   (Use 'make test-selfhosted' to test with nanoc_stage2)"
	@echo ""
	@rm -f $(COMPILER)
	@ln -sf nanoc_c $(COMPILER)
	@perl -e 'alarm $(TEST_TIMEOUT); exec @ARGV; die "I cannot execute the requested command: $$!\n"' $(MAKE) test-impl NANOLANG_COMPILER="$(abspath $(COMPILER_C))"
	@# Restore proper link based on bootstrap status
	@if [ -f $(SENTINEL_BOOTSTRAP3) ] && [ -f $(NANOC_STAGE2) ]; then \
		rm -f $(COMPILER); \
		ln -sf nanoc_stage2 $(COMPILER); \
	fi

# Profile-runtime smoke test: compile with --profile-runtime, run, check .nano.prof exists
test-profile-runtime: $(INTERPRETER) $(COMPILER)
	@echo "🔥 Testing --profile-runtime flamegraph output..."
	@$(COMPILER) tests/unit/test_profile_runtime.nano --profile-runtime -o /tmp/nano_prof_smoke 2>&1 | grep -v "shadow test" || true
	@/tmp/nano_prof_smoke 2>/tmp/nano_prof_smoke.stderr
	@grep -q "nl_count_down" /tmp/nano_prof_smoke.nano.prof || (echo "❌ .nano.prof missing nl_count_down"; exit 1)
	@echo "✅ --profile-runtime: flamegraph .nano.prof generated OK"
	@rm -f /tmp/nano_prof_smoke /tmp/nano_prof_smoke.nano.prof /tmp/nano_prof_smoke.stderr

# PTX backend test: compile gpu fn test to PTX and verify kernels are emitted
test-ptx: $(COMPILER)
	@echo "🔥 Testing --target ptx PTX backend..."
	@$(COMPILER) tests/gpu/test_ptx_emit.nano --target ptx -o /tmp/nano_ptx_test.ptx 2>/dev/null
	@grep -q "\.visible \.entry vec_add" /tmp/nano_ptx_test.ptx    || (echo "❌ vec_add kernel missing";  exit 1)
	@grep -q "\.visible \.entry scale"   /tmp/nano_ptx_test.ptx    || (echo "❌ scale kernel missing";    exit 1)
	@grep -q "\.visible \.entry lerp"    /tmp/nano_ptx_test.ptx    || (echo "❌ lerp kernel missing";     exit 1)
	@grep -q "\.visible \.entry relu"    /tmp/nano_ptx_test.ptx    || (echo "❌ relu kernel missing";     exit 1)
	@grep -qv "\.visible \.entry host_helper" /tmp/nano_ptx_test.ptx || (echo "❌ host_helper should not be a kernel"; exit 1)
	@grep -q "\.target sm_90"            /tmp/nano_ptx_test.ptx    || (echo "❌ sm_90 target missing";    exit 1)
	@grep -q "%tid\.x"                   /tmp/nano_ptx_test.ptx    || (echo "❌ thread_id_x builtin missing"; exit 1)
	@echo "✅ PTX backend: 4 kernels emitted correctly"
	@rm -f /tmp/nano_ptx_test.ptx

# DWARF debug info test: verify --debug emits correct metadata for LLVM/RISC-V
.PHONY: test-dwarf
test-dwarf: $(COMPILER_C)
	@echo "🔍 Testing DWARF debug info emission (--debug / -g flag)..."
	@bash tests/test_dwarf.sh $(COMPILER_C)

# C backend test: transpile .nano → .c → gcc → run, verify output
.PHONY: test-c-backend
test-c-backend: $(COMPILER_C)
	@echo "🔧 Testing --target c backend..."
	@NANOLANG_TEST_BACKENDS=c bash tests/cross-backend/run-all.sh $(COMPILER_C)
	@echo "✅ C backend tests PASSED"

# Direct auxiliary suite: C execution and RISC-V/PTX structural checks
.PHONY: test-cross-backend
test-cross-backend: $(COMPILER) test-cross-backend-runner
	@echo "🔀 Running direct cross-backend compile suite (riscv, c, ptx)..."
	@chmod +x tests/cross-backend/run-all.sh
	@bash tests/cross-backend/run-all.sh "$(if $(NANOLANG_COMPILER),$(NANOLANG_COMPILER),$(COMPILER))"
	@echo "✅ Cross-backend tests PASSED"

.PHONY: test-cross-backend-runner
test-cross-backend-runner:
	@python3 tests/test_cross_backend_runner.py

.PHONY: test-selfhost-cli
test-selfhost-cli: bootstrap3
	@python3 -m unittest tests.test_selfhost_cli tests.test_selfhost_nanoisa_product

.PHONY: test-selfhost-module-bindings
test-selfhost-module-bindings: bootstrap3
	@for compiler in $(NANOC_STAGE1) $(NANOC_STAGE2); do \
		NANOLANG_SELFHOST_COMPILER="$$compiler" python3 -m unittest -v tests.test_selfhost_module_bindings || exit $$?; \
	done

test-units: test-selfhost-module-bindings

# I keep tool builds ordered until compiler-private generic-list generation is verified.
.PHONY: test-language-contract test-language-contract-runner
test-language-contract: test-language-contract-runner
	@$(MAKE) bootstrap3
	@$(MAKE) nano_virt nano_vm nvm2c
	@python3 tests/run_language_contract.py

test-language-contract-runner:
	@python3 tests/test_language_contract_runner.py

.PHONY: test-language-claims
test-language-claims:
	@python3 tests/test_language_claims.py

.PHONY: test-cseed-import-shadows
test-cseed-import-shadows: $(COMPILER_C)
	@python3 -m unittest tests.test_cseed_import_shadows

.PHONY: test-bytecode-shadows
.PHONY: test-assembler-snapshot-trial
test-assembler-snapshot-trial:
	@python3 -m unittest tests.test_assembler_snapshot_trial

.PHONY: test-assembler-capture-records
test-assembler-capture-records:
	@python3 -m unittest tests.test_assembler_capture_records

ifeq ($(UNAME_S),Linux)
# I load this helper into an external assembler, outside my compiler's
# sanitizer process. Explicit helper flags can select compatible instrumentation.
NANO_AS_CAPTURE_CFLAGS ?= $(filter-out -fsanitize=%,$(CFLAGS))
NANO_AS_CAPTURE_LDFLAGS ?= $(filter-out -fsanitize=%,$(LDFLAGS))
$(COMPILER_C) nano_virt $(OBJ_DIR)/test_module_generation_probe: $(BIN_DIR)/nano_as_capture.so
$(BIN_DIR)/nano_as_capture.so: $(RUNTIME_DIR)/assembler_capture.c $(RUNTIME_DIR)/assembler_capture.h | $(BIN_DIR)
	$(CC) $(CPPFLAGS) $(NANO_AS_CAPTURE_CFLAGS) -fPIC -shared -o $@ $< $(NANO_AS_CAPTURE_LDFLAGS) -ldl
endif

MODULE_GENERATION_PROBE_OBJECTS = $(OBJ_DIR)/cJSON.o $(OBJ_DIR)/utf8.o $(OBJ_DIR)/runtime/module_build_dir.o $(OBJ_DIR)/runtime/ffi_loader.o

$(OBJ_DIR)/test_module_generation_probe: tests/test_module_generation_probe.c $(SRC_DIR)/module_builder.c $(SRC_DIR)/module_builder.h $(SRC_DIR)/module_link_response.h $(RUNTIME_DIR)/module_build_dir.h $(HEADERS) $(MODULE_GENERATION_PROBE_OBJECTS)
	$(CC) $(CFLAGS) -o $@ tests/test_module_generation_probe.c $(MODULE_GENERATION_PROBE_OBJECTS) $(LDFLAGS) -pthread $(if $(filter Linux,$(UNAME_S)),-ldl)

test-bytecode-shadows: nano_virt nano_vm nanoisa_dump $(COMPILER_C) $(OBJ_DIR)/test_module_generation_probe test-hash-cache-input
	@python3 tests/test_bytecode_shadows.py
	@python3 -m unittest tests.test_module_cache_publication
	@python3 -m unittest tests.test_linux_link_cache
	@python3 -m unittest tests.test_source_snapshots tests.test_response_driver_grammar tests.test_gnu_tool_queries
	@python3 -m unittest tests.test_link_argument_transport
	@python3 -m unittest tests.test_link_response_graph
	@python3 -m unittest tests.test_link_response_query

.PHONY: test-native-shadow-emitter
test-native-shadow-emitter: nanoisa_dump nano_vm nvm2c nvm2c-runtime
	@python3 tests/test_native_shadow_emitter.py

.PHONY: test-native-shadows
test-native-shadows:
	@python3 -m unittest tests.test_native_shadows tests.test_shadow_runner tests.test_make_timeouts tests.test_native_shadow_only_entry tests.test_native_shadow_helpers

.PHONY: test-selfhost-build-isolation
test-selfhost-build-isolation:
	@python3 tests/test_selfhost_build_isolation.py

# ── Benchmark suite ──────────────────────────────────────────────────────
# Run the full benchmark suite and write results to bench/results.json
.PHONY: bench bench-compare

bench: build
	@echo "📊 Running nanolang benchmark suite..."
	@chmod +x scripts/run_bench.sh
	@bash scripts/run_bench.sh

# Compare against a baseline: make bench-compare BASELINE=bench/baseline.json
bench-compare: build
	@echo "📊 Running benchmark suite with regression check..."
	@chmod +x scripts/run_bench.sh
	@bash scripts/run_bench.sh --baseline $(BASELINE) --threshold $(or $(THRESHOLD),20)

# Script mode tests
test-script: $(INTERPRETER)
	@echo "📜 Testing nano --script and -e modes..."
	@chmod +x tests/test_script_mode.sh
	@bash tests/test_script_mode.sh $(INTERPRETER)
	@echo "✅ Script mode tests passed"

# Markdown docgen tests: verify --doc-md flag emits valid GFM
test-doc-md: build
	@chmod +x tests/test_docgen_md.sh
	@bash tests/test_docgen_md.sh $(COMPILER_C)
	@echo "✅ Markdown docgen tests passed"

# Doc tests: compile + run user guide snippets
test-docs: build $(USERGUIDE_CHECK_TOOL)
	@perl -e 'alarm $(TEST_TIMEOUT); exec @ARGV; die "I cannot execute the requested command: $$!\n"' $(USERGUIDE_CHECK_TOOL)

.PHONY: test-shared-match-policy-docs
test-shared-match-policy-docs:
	python3 -m unittest -v tests.test_shared_match_policy_docs

.PHONY: test-performance-monitoring-docs
test-performance-monitoring-docs:
	@chmod +x tests/test_performance_monitoring_docs.sh
	@bash tests/test_performance_monitoring_docs.sh

.PHONY: test-dynamic-profile
test-dynamic-profile: $(INTERPRETER) $(COMPILER)
	@chmod +x tests/test_dynamic_profile.sh
	@bash tests/test_dynamic_profile.sh

.PHONY: test-dynamic-trace
test-dynamic-trace: $(INTERPRETER) $(COMPILER)
	@chmod +x tests/test_dynamic_trace.sh
	@bash tests/test_dynamic_trace.sh

# Export user guide snippets into tests/user_guide
userguide-export: build $(USERGUIDE_CHECK_TOOL)
	@perl -e 'alarm $(TEST_TIMEOUT); exec @ARGV; die "I cannot execute the requested command: $$!\n"' $(USERGUIDE_CHECK_TOOL) --export tests/user_guide

# Test with GitHub issue integration (requires the `gh` CLI to be installed)
# Use this for local development when you want automatic task tracking
test-with-github: build
	@echo ""
	@echo "🎯 Testing with C REFERENCE compiler (nanoc_c) + GitHub issue tracking"
	@echo ""
	@rm -f $(COMPILER)
	@ln -sf nanoc_c $(COMPILER)
	@echo ""
	@# Auto-file GitHub issues on failures.
	@# Local default: per-failure issues. CI default: summary issue.
	@MODE=per; \
	if [ -n "$$CI" ]; then MODE=summary; fi; \
	$(TIMEOUT_CMD) python3 scripts/autogithub.py --tests --mode $$MODE --close-on-success --timeout-seconds $${NANOLANG_TEST_TIMEOUT_SECONDS:-480}
	@# Restore proper link based on bootstrap status
	@if [ -f $(SENTINEL_BOOTSTRAP3) ] && [ -f $(NANOC_STAGE2) ]; then \
		rm -f $(COMPILER); \
		ln -sf nanoc_stage2 $(COMPILER); \
	fi

# Alias for backwards compatibility
test-full: test

.PHONY: check-schema
check-schema:
	@./scripts/check_compiler_schema.sh

# Performance benchmarking
benchmark:
	@echo "Running performance benchmarks..."
	@$(TIMEOUT_CMD) ./scripts/benchmark.sh

.PHONY: benchmark

.PHONY: benchmark-nanoisa
benchmark-nanoisa: nano_virt nano_vm
	@bash scripts/benchmark_nanoisa.sh

# Document authoring toolchain
#
# docs/presentation/regenerate_python.sh refuses to pip-install on its own and
# points here instead, so that pulling packages from the network is an explicit
# action someone took rather than a side effect of regenerating a deck. The
# environment lives in an ignored directory; only the artifacts it builds are
# committed.
DOC_TOOLCHAIN_DIR ?= _build/doc-toolchain

.PHONY: doc-toolchain-bootstrap
doc-toolchain-bootstrap:
	@echo "Installing the document authoring toolchain into $(DOC_TOOLCHAIN_DIR)..."
	@python3 -m venv $(DOC_TOOLCHAIN_DIR)
	@$(DOC_TOOLCHAIN_DIR)/bin/python3 -m pip install --quiet --upgrade pip
	@$(DOC_TOOLCHAIN_DIR)/bin/python3 -m pip install --quiet python-pptx python-docx lxml Pillow
	@$(DOC_TOOLCHAIN_DIR)/bin/python3 -c "import pptx, docx, PIL, lxml; print('toolchain ready')"

.PHONY: presentation
presentation: doc-toolchain-check
	@bash docs/presentation/regenerate.sh

.PHONY: doc-toolchain-check
doc-toolchain-check:
	@OBJ_DIR=$(CURDIR)/_build bash docs/presentation/regenerate_python.sh --check >/dev/null 2>&1 \
		|| { echo "Run 'make doc-toolchain-bootstrap' first."; exit 1; }

# API documentation (nanodoc)
DOCS_OUTPUT ?= docs/api
NANODOC_SOURCES := $(wildcard std/*/*.nano) $(wildcard examples/language/*.nano)

.PHONY: docs
docs:
	@echo "Generating API documentation..."
	@mkdir -p $(DOCS_OUTPUT)
	@node tools/nanodoc.mjs --output $(DOCS_OUTPUT) $(NANODOC_SOURCES)
	@echo "✅ API docs written to $(DOCS_OUTPUT)/"

# Test with Stage 1 only (C reference compiler)
test-stage1: stage1
	@echo ""
	@echo "🎯 Testing with STAGE 1 (C reference compiler only)"
	@echo "   Forcing baseline C implementation"
	@echo ""
	@# Temporarily ensure nanoc points to nanoc_c
	@rm -f $(COMPILER)
	@ln -sf nanoc_c $(COMPILER)
	@$(TIMEOUT_CMD) $(MAKE) test-impl
	@# Restore proper link based on bootstrap status
	@if [ -f $(SENTINEL_BOOTSTRAP3) ] && [ -f $(NANOC_STAGE2) ]; then \
		rm -f $(COMPILER); \
		ln -sf nanoc_stage2 $(COMPILER); \
	fi

# Test with Stage 2 (first self-compilation via nanoc_stage1)
test-stage2: bootstrap1
	@echo ""
	@echo "🎯 Testing with STAGE 2 (nanoc_stage1)"
	@echo "   Using first self-compilation (C → nanoc_stage1)"
	@echo ""
	@# Temporarily point nanoc to nanoc_stage1
	@rm -f $(COMPILER)
	@ln -sf nanoc_stage1 $(COMPILER)
	@$(TIMEOUT_CMD) $(MAKE) test-impl
	@# Restore proper link based on bootstrap status
	@if [ -f $(SENTINEL_BOOTSTRAP3) ] && [ -f $(NANOC_STAGE2) ]; then \
		rm -f $(COMPILER); \
		ln -sf nanoc_stage2 $(COMPILER); \
	else \
		rm -f $(COMPILER); \
		ln -sf nanoc_c $(COMPILER); \
	fi

# Test with full bootstrap (nanoc_stage2)
test-bootstrap: bootstrap
	@echo ""
	@echo "🎯 Testing with FULLY BOOTSTRAPPED compiler (nanoc_stage2)"
	@echo "   Using self-hosted compiler (stage1 → nanoc_stage2)"
	@echo ""
	@$(TIMEOUT_CMD) $(MAKE) test-impl NANOLANG_COMPILER="$(abspath $(NANOC_STAGE2))"

# Test with self-hosted compiler (nanoc_stage2), without rebuilding
test-selfhosted: build
	@echo ""
	@echo "🎯 Testing with SELF-HOSTED compiler (nanoc_stage2)"
	@echo "   Note: requires 'make bootstrap' to be complete"
	@echo ""
	@if [ ! -f $(SENTINEL_BOOTSTRAP3) ] || [ ! -f $(NANOC_STAGE2) ]; then \
		echo "❌ Bootstrap not complete. Run 'make bootstrap' first."; \
		exit 1; \
	fi
	@rm -f $(COMPILER)
	@ln -sf nanoc_stage2 $(COMPILER)
	@$(TIMEOUT_CMD) $(MAKE) test-impl NANOLANG_COMPILER="$(abspath $(NANOC_STAGE2))"
	@# Restore after test (stage2 is still primary when bootstrapped)
	@if [ -f $(SENTINEL_BOOTSTRAP3) ] && [ -f $(NANOC_STAGE2) ]; then \
		rm -f $(COMPILER); \
		ln -sf nanoc_stage2 $(COMPILER); \
	fi

.PHONY: test-selfhost-path-aliases
test-selfhost-path-aliases: bootstrap3
	@sh tests/test_selfhost_path_aliases.sh

# Test only core language features (nl_* tests)
test-lang: build
	@echo ""
	@echo "=========================================="
	@echo "Running Core Language Tests (nl_*)"
	@echo "=========================================="
	@./tests/run_all_tests.sh --lang

# CI test targets with structured output
test-junit: build
	@echo "Running all tests with JUnit XML output..."
	@./tests/run_all_tests.sh --format=junit --output=test-results.xml

test-tap: build
	@echo "Running all tests with TAP output..."
	@./tests/run_all_tests.sh --format=tap --output=test-results.tap

# Test only application/integration tests
test-app: build
	@echo ""
	@echo "=========================================="
	@echo "Running Application Tests"
	@echo "=========================================="
	@./tests/run_all_tests.sh --app

# Test only unit tests
test-unit: build
	@echo ""
	@echo "=========================================="
	@echo "Running Unit Tests"
	@echo "=========================================="
	@./tests/run_all_tests.sh --unit

# Quick test (language tests only, fastest)
test-quick: build test-empty-record-array-fields test-nominal-record-array-contracts test-websocket-service-network test-mixed-websocket-source
	@./tests/run_all_tests.sh --lang
	@$(MAKE) --no-print-directory test-build-toolchain
	@$(MAKE) --no-print-directory test-bootstrap-dependencies
	@$(MAKE) --no-print-directory test-parser-parenthesized
	@$(MAKE) --no-print-directory test-transpiler-externs
	@$(MAKE) --no-print-directory test-module-introspection
	@bash tests/test_make_header_dependencies.sh
	@bash tests/test_release_workflow.sh
	@$(MAKE) --no-print-directory test-glut-init
	@bash tests/test_ci_dependency_install.sh
	@$(MAKE) --no-print-directory test-validate-modules
	@$(MAKE) --no-print-directory test-launcher-makefile
	@$(MAKE) --no-print-directory test-module-dep-recheck
	@$(MAKE) --no-print-directory test-pt2-audio
	@$(MAKE) --no-print-directory test-vm-examples
	@$(MAKE) --no-print-directory check-stdlib-docs
	@$(MAKE) --no-print-directory test-forth-gforth-diff
	@$(MAKE) --no-print-directory test-affine-selfhost
	@$(MAKE) --no-print-directory test-wrapper-packaged-interpreter
	@$(MAKE) --no-print-directory test-forth-jackson
	@$(MAKE) --no-print-directory test-scheme
	@$(MAKE) --no-print-directory test-ml
	@$(MAKE) --no-print-directory test-actor
	@$(MAKE) --no-print-directory test-dataflow
	@$(MAKE) --no-print-directory test-object
	@$(MAKE) --no-print-directory test-shell
	@$(MAKE) --no-print-directory test-logic
	@$(MAKE) --no-print-directory test-frontend-matrix
ifeq ($(FORTH_WORDSET_SKIP),1)
	@echo "Skipping Jackson word-set REFILL, Forth PTY, and IDE smoke under coverage instrumentation."
else
	@$(MAKE) --no-print-directory test-forth-wordsets
	@$(MAKE) --no-print-directory test-forth-pty
	@$(MAKE) --no-print-directory test-forth-ide-smoke
endif

.PHONY: test-build-toolchain
test-build-toolchain:
	@python3 -m unittest tests.test_make_toolchain

.PHONY: test-bootstrap-dependencies
test-bootstrap-dependencies: test-bootstrap-components
	@python3 -m unittest tests.test_bootstrap_source_dependencies tests.test_bootstrap_messages tests.test_bootstrap_nanoisa tests.test_bootstrap_tools

.PHONY: test-make-header-dependencies
.PHONY: test-parser-parenthesized
.PHONY: test-transpiler-externs
.PHONY: test-header-constant-functions
test-header-constant-functions: nano_virt nano_vm nvm2c $(COMPILER_C)
	python3 -m unittest -v tests.test_header_constant_functions
test-units: test-header-constant-functions
test-vm-examples: test-header-constant-functions

.PHONY: test-selfhost-header-constants
test-selfhost-header-constants: bootstrap nano_vm nvm2c
	python3 -m unittest -v tests.test_selfhost_header_constants
test-units: test-selfhost-header-constants

.PHONY: test-module-introspection
test-module-introspection: $(COMPILER_C)
	$(COMPILER_C) tests/module_introspection.nano -o $(BIN_DIR)/module_introspection_test
	$(BIN_DIR)/module_introspection_test

.PHONY: test-nanoisa-extern-declarations
test-nanoisa-extern-declarations: nano_virt nano_vm nvm2c bootstrap
	python3 -m unittest -v tests.test_nanoisa_extern_declarations

# I retain the historical target name for callers.
test-transpiler-externs: test-nanoisa-extern-declarations
test-units: test-nanoisa-extern-declarations

test-parser-parenthesized: $(COMPILER_C)
	$(COMPILER_C) tests/parser_parenthesized.nano -o $(BIN_DIR)/parser_parenthesized_test
	$(BIN_DIR)/parser_parenthesized_test

.PHONY: test-parser-recovery
test-parser-recovery: $(COMPILER_C) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	@python3 tests/test_parser_error_recovery.py
	# I instrument lexer/parser code; linked runtime objects are not instrumented here.
	$(CC) $(CFLAGS) -O1 $(SANITIZE_FLAGS) -fno-sanitize-recover=all \
		-o $(BIN_DIR)/parser_recovery_test tests/test_parser_recovery.c \
		src/parser.c src/lexer.c \
		$(filter-out $(OBJ_DIR)/parser.o $(OBJ_DIR)/lexer.o,$(COMMON_OBJECTS)) \
		$(RUNTIME_OBJECTS) $(LDFLAGS)
	ASAN_OPTIONS=detect_leaks=0 $(BIN_DIR)/parser_recovery_test

.PHONY: test-clean-cache-retention
test-clean-cache-retention:
	@python3 -m unittest tests.test_clean_cache_retention

test-make-header-dependencies:
	@echo "Checking incremental C header dependencies..."
	@MAKE_BIN="$(MAKE)" bash tests/test_make_header_dependencies.sh

.PHONY: test-affine-selfhost
test-affine-selfhost: bootstrap nano_virt nano_vm $(OBJ_DIR)/test_affine_c_frontend
	@bash tests/test_affine_selfhost.sh
	@python3 -m unittest tests.test_affine_module_identity tests.test_affine_generic_identity

.PHONY: test-affine-module-identity
test-affine-module-identity: bootstrap
	@python3 -m unittest tests.test_affine_module_identity

$(OBJ_DIR)/test_affine_c_frontend: tests/test_affine_c_frontend.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

.PHONY: test-resource-effect-frontend
test-resource-effect-frontend: $(OBJ_DIR)/test_affine_c_frontend $(BIN_DIR)/nanoc_c
	NANOLANG_RESOURCE_EFFECT_ROUTES=frontend,native python3 -m unittest tests.test_resource_effect_frontend -v

$(BIN_DIR)/test_resource_effect_checker: $(COMPILER_C) tests/test_resource_effect_checker.nano $(wildcard src_nano/*.nano src_nano/compiler/*.nano src_nano/generated/*.nano)
	$(COMPILER_C) tests/test_resource_effect_checker.nano -o $@

.PHONY: test-resource-effect-selfhost
test-resource-effect-selfhost: $(BIN_DIR)/test_resource_effect_checker
	NANOLANG_RESOURCE_EFFECT_ROUTES=selfhost-checker NANOLANG_RESOURCE_EFFECT_NANO_CHECKER=$(CURDIR)/$(BIN_DIR)/test_resource_effect_checker python3 -m unittest tests.test_resource_effect_frontend -v

.PHONY: test-array-builtin-aliases
test-array-builtin-aliases: $(BIN_DIR)/nanoc_c nano_virt nano_vm nvm2c
	NANOLANG_EFFECT_TARGETS=vm,native python3 -m unittest tests.test_array_builtin_aliases tests.test_array_declaration_priority -v
	NANOLANG_ARRAY_ALIAS_COMPILERS=$(CURDIR)/$(BIN_DIR)/nanoc_c NANOLANG_ARRAY_ALIAS_ROUTE=source-native python3 -m unittest tests.test_array_builtin_aliases tests.test_array_declaration_priority -v

.PHONY: test-affine-contract-boundaries
test-affine-contract-boundaries: bootstrap $(OBJ_DIR)/test_affine_c_frontend
	@python3 -m unittest tests.test_affine_contract_boundaries

.PHONY: test-pt2-audio
# Regression test: pt2_audio must render non-silent samples (previously it just
# memset the output buffer and never called paulaGenerateSamples). Compiles the
# SDL-free Paula audio path directly, so it runs headless with no SDL2.
test-pt2-audio:
	@echo "Running pt2_audio playback tests..."
	@$(CC) $(CFLAGS) -Imodules/pt2_audio -Imodules/pt2_module \
		-o tests/test_pt2_audio_playback \
		tests/test_pt2_audio_playback.c \
		modules/pt2_audio/pt2_audio_wrapper.c \
		modules/pt2_audio/pt2_paula.c \
		modules/pt2_audio/pt2_blep.c \
		modules/pt2_audio/pt2_rcfilters.c \
		modules/pt2_module/pt2_module_loader.c \
		-lm
	@./tests/test_pt2_audio_playback
	@rm -f tests/test_pt2_audio_playback

# Documentation coverage: every builtin in src/builtins_registry.c must have a
# section in docs/STDLIB.md, and vice versa. Needs no build.
.PHONY: check-stdlib-docs
check-stdlib-docs:
	@bash tests/check_stdlib_docs.sh

# User guide: validate executable snippets extracted from userguide/*.md
.PHONY: userguide-check
userguide-check: build $(USERGUIDE_CHECK_TOOL)
	@$(USERGUIDE_CHECK_TOOL)

.PHONY: userguide-html
userguide-html: build shadow-check
	@perl -e 'alarm $(USERGUIDE_TIMEOUT); exec @ARGV; die "I cannot execute the requested command: $$!\n"' python3 scripts/build_userguide.py --check

.PHONY: shadow-check
shadow-check: build
	@files=$$(git diff --name-only --diff-filter=AM HEAD -- '*.nano') || exit $$?; \
	if [ -z "$$files" ]; then \
		echo "shadow-check: no changed NanoLang files"; \
	else \
		echo "$$files" | while read -r file; do \
			if [ -f "$$file" ]; then \
				perl -e 'alarm $(SHADOW_CHECK_TIMEOUT); exec @ARGV; die "I cannot execute the requested command: $$!\n"' bash scripts/check_shadow_tests.sh "$$file" || exit $$?; \
			fi; \
		done; \
	fi

.PHONY: nano-style-audit nano-style-audit-strict test-nano-style-audit
nano-style-audit:
	@python3 scripts/audit_nano_style.py

nano-style-audit-strict:
	@python3 scripts/audit_nano_style.py --strict

test-nano-style-audit:
	@python3 -m unittest tests/test_audit_nano_style.py

$(USERGUIDE_DIR):
	@mkdir -p $(USERGUIDE_DIR)

$(USERGUIDE_CHECK_TOOL): $(USERGUIDE_CHECK_TOOL_SRC) | $(USERGUIDE_DIR)
	@$(TIMEOUT_CMD) $(COMPILER_C) $(USERGUIDE_CHECK_TOOL_SRC) -o $(USERGUIDE_CHECK_TOOL)

# Build all examples (STRICT: requires all module dependencies).
# Defaults: C reference compiler, C/native backend, one pass.
examples: examples-core

.PHONY: examples-core examples-c examples-full examples-stage1 examples-stage2 examples-stage3 examples-bootstrap-stage2 examples-bootstrap-stage3 examples-backend-c examples-nanoisa examples-vm examples-launcher forth forth-ide nano-emacs

examples-core: modules-index check-deps-sdl
	@echo ""
	@echo "=========================================="
	@echo "Building Examples"
	@echo "=========================================="
	@echo "Compiler: $(EXAMPLES_COMPILER_PATH)"
	@echo "Backend:  $(EXAMPLES_BACKEND)"
	@echo "Suffix:   $(or $(EXAMPLES_EFFECTIVE_BIN_SUFFIX),(none))"
	@echo "Note: This will fail if any module dependencies are missing."
	@echo "      Run 'make -B modules' to see what's needed."
	@echo "      Or use 'make examples-available' to skip unavailable examples."
	@echo ""
	@case "$(EXAMPLES_BACKEND)" in c|native|nanoisa|vm) ;; \
		*) echo "ERROR: unsupported EXAMPLES_BACKEND='$(EXAMPLES_BACKEND)' (use c or nanoisa)"; exit 1 ;; \
	esac
	@case "$(EXAMPLES_COMPILER_STAGE)" in c|stage2|stage3) ;; \
		*) echo "ERROR: unsupported EXAMPLES_COMPILER_STAGE='$(EXAMPLES_COMPILER_STAGE)' (use c, stage2, or stage3)"; exit 1 ;; \
	esac
	@if [ "$(EXAMPLES_IS_NANOISA)" != "" ] && [ "$(EXAMPLES_COMPILER_STAGE)" != "c" ]; then \
		echo "ERROR: EXAMPLES_COMPILER_STAGE only applies to the c examples backend"; \
		exit 1; \
	fi
	@$(MAKE) $(EXAMPLES_COMPILER_PREREQS)
	@$(EXAMPLES_TIMEOUT_CMD) $(MAKE) -C examples build \
		COMPILER="$(EXAMPLES_COMPILER_PATH)" \
		EXAMPLES_BACKEND="$(EXAMPLES_BACKEND)" \
		BIN_SUFFIX="$(EXAMPLES_EFFECTIVE_BIN_SUFFIX)" \
		NANO_MODULE_PATH="$(NANO_MODULES_ABS)"
	@echo "✅ Examples built successfully!"

examples-c examples-full examples-backend-c: EXAMPLES_BACKEND = c
examples-c examples-full examples-backend-c: EXAMPLES_COMPILER_STAGE = c
examples-c examples-full examples-backend-c: examples-core

examples-nanoisa examples-vm: EXAMPLES_BACKEND = nanoisa
examples-nanoisa examples-vm: examples-core

examples-bootstrap-stage2 examples-stage1 examples-stage2: EXAMPLES_COMPILER_STAGE = stage2
examples-bootstrap-stage2 examples-stage1 examples-stage2: examples-core

examples-bootstrap-stage3 examples-stage3: EXAMPLES_COMPILER_STAGE = stage3
examples-bootstrap-stage3 examples-stage3: examples-core

# Build available examples (GRACEFUL: skip examples with missing dependencies)
examples-available: modules-index check-deps-sdl
	@echo ""
	@echo "=========================================="
	@echo "Building Available Examples"
	@echo "=========================================="
	@echo "Note: Examples with missing dependencies will be skipped."
	@echo ""
	@case "$(EXAMPLES_BACKEND)" in c|native|nanoisa|vm) ;; \
		*) echo "ERROR: unsupported EXAMPLES_BACKEND='$(EXAMPLES_BACKEND)' (use c or nanoisa)"; exit 1 ;; \
	esac
	@case "$(EXAMPLES_COMPILER_STAGE)" in c|stage2|stage3) ;; \
		*) echo "ERROR: unsupported EXAMPLES_COMPILER_STAGE='$(EXAMPLES_COMPILER_STAGE)' (use c, stage2, or stage3)"; exit 1 ;; \
	esac
	@if [ "$(EXAMPLES_IS_NANOISA)" != "" ] && [ "$(EXAMPLES_COMPILER_STAGE)" != "c" ]; then \
		echo "ERROR: EXAMPLES_COMPILER_STAGE only applies to the c examples backend"; \
		exit 1; \
	fi
	@$(MAKE) $(EXAMPLES_COMPILER_PREREQS)
	@$(EXAMPLES_TIMEOUT_CMD) $(MAKE) -C examples examples-available \
		COMPILER="$(EXAMPLES_COMPILER_PATH)" \
		EXAMPLES_BACKEND="$(EXAMPLES_BACKEND)" \
		BIN_SUFFIX="$(EXAMPLES_EFFECTIVE_BIN_SUFFIX)" \
		NANO_MODULE_PATH="$(NANO_MODULES_ABS)"

# Launch example browser
examples-launcher: examples-c check-deps-sdl
	@echo ""
	@echo "=========================================="
	@echo "🚀 Launching Example Browser"
	@echo "=========================================="
	@$(EXAMPLES_TIMEOUT_CMD) $(MAKE) -C examples launcher COMPILER=../bin/nanoc_c EXAMPLES_BACKEND=c NANO_MODULE_PATH="$(NANO_MODULES_ABS)"

launcher: examples-c check-deps-sdl
	@echo ""
	@echo "=========================================="
	@echo "🚀 Launching Example Browser"
	@echo "=========================================="
	@$(EXAMPLES_TIMEOUT_CMD) $(MAKE) -C examples launcher COMPILER=../bin/nanoc_c EXAMPLES_BACKEND=c NANO_MODULE_PATH="$(NANO_MODULES_ABS)"
	@echo "✅ Examples built successfully!"

forth: $(BIN_DIR)/forth
	./bin/forth --interactive

forth-ide: $(COMPILER_C) check-deps-sdl $(BIN_DIR)/forth
	@$(MAKE) -C examples forth-ide COMPILER=../bin/nanoc_c EXAMPLES_BACKEND=c NANO_MODULE_PATH="$(NANO_MODULES_ABS)"

nano-emacs: $(COMPILER_C) check-deps-sdl $(BIN_DIR)/nano_emacs_worker
	@$(MAKE) -C examples nano-emacs COMPILER=../bin/nanoc_c EXAMPLES_BACKEND=c NANO_MODULE_PATH="$(NANO_MODULES_ABS)"

# Build every example as sandboxed NanoVM bytecode (bin/vm_<name>.nvm), run by
# bin/nano_vm. Every eligible source must lower successfully.
examples-vm-build vm-examples: nano_virt nano_vm
	@echo ""
	@echo "=========================================="
	@echo "🧩 Building NanoVM example bytecode"
	@echo "=========================================="
	@$(MAKE) -C examples vm-examples NANO_MODULE_PATH="$(NANO_MODULES_ABS)"

# Launch the NanoVM example browser: a console launcher that itself runs inside
# nano_vm and starts only the vm_ bytecode samples.
examples-vm-launcher vm-launcher: nano_virt nano_vm
	@echo ""
	@echo "=========================================="
	@echo "🧩 Launching NanoVM Example Browser (sandboxed)"
	@echo "=========================================="
	@$(MAKE) -C examples vm-launcher NANO_MODULE_PATH="$(NANO_MODULES_ABS)"

# Launch the full graphical SDL launcher *inside* nano_vm. SDL and std FFI go
# through the VM's dlopen-based FFI loader, so the graphical launcher and the
# examples it starts both run as bytecode under the VM.
examples-vm-launcher-sdl vm-launcher-sdl: $(COMPILER_C) nano_virt nano_vm check-deps-sdl
	@echo ""
	@echo "=========================================="
	@echo "🧩 Launching Graphical SDL Launcher (inside NanoVM)"
	@echo "=========================================="
	@$(MAKE) -C examples vm-launcher-sdl COMPILER=../bin/nanoc_c EXAMPLES_BACKEND=c NANO_MODULE_PATH="$(NANO_MODULES_ABS)"

# Examples without SDL: Build only non-SDL examples  
examples-no-sdl: $(COMPILER_C) modules-index
	@echo ""
	@echo "=========================================="
	@echo "Building Examples (Skipping SDL)"
	@echo "=========================================="
	@echo "⚠️  SDL examples will be skipped (SDL2 development libraries not installed)"
	@echo ""
	@echo "To run examples, compile them first:"
	@echo "  ./bin/nanoc examples/nl_hello.nano -o bin/nl_hello && ./bin/nl_hello"
	@echo ""
	@echo "To build SDL examples, install SDL2 development libraries:"
	@echo "  Ubuntu/Debian: sudo apt-get install libsdl2-dev libsdl2-mixer-dev libsdl2-ttf-dev"
	@echo "  Fedora/RHEL:   sudo dnf install SDL2-devel SDL2_mixer-devel SDL2_ttf-devel"
	@echo "  macOS:         brew install sdl2 sdl2_mixer sdl2_ttf"
	@echo ""
	@echo "✅ Build complete (SDL examples skipped)"

# Module self-tests (compile-only)
module-self-test: $(COMPILER_C) modules-index
	@echo ""
	@echo "=========================================="
	@echo "Module Self-Tests"
	@echo "=========================================="
	@mkdir -p build/module_self_tests
	@find modules -name mvp.nano -print0 | while IFS= read -r -d '' file; do \
		rel=$${file#modules/}; \
		name=$$(echo $$rel | sed 's#/mvp.nano##; s#/#_#g'); \
		out=build/module_self_tests/$$name; \
		echo "[module-self-test] $$file -> $$out"; \
		$(TIMEOUT_CMD) ./bin/nanoc_c $$file -o $$out; \
	done

# Backwards-compatible alias
module-mvp: module-self-test

# I clean compiler artifacts and sentinels, not retained runtime generations.
clean:
	rm -f "$(FILE_PUBLIC_LIBRARY)"
	@echo "I clean compiler artifacts and retain module runtime caches."
	python3 scripts/clean_build_trees.py --root "$(OBJ_DIR)" --root "$(BUILD_DIR)" \
		--root "$(COV_DIR)" --root "$(BIN_DIR)" \
		--cache "$(OBJ_DIR)/module_cache" --cache "$(NANO_BUILD_CACHE)" \
		$(foreach file,$(SENTINEL_STAGE1) $(SENTINEL_STAGE2) $(SENTINEL_STAGE3) $(SENTINEL_BOOTSTRAP0) $(SENTINEL_BOOTSTRAP1) $(SENTINEL_BOOTSTRAP2) $(SENTINEL_BOOTSTRAP3),--file "$(file)") \
		--file "$(SCHEMA_STAMP)" --file coverage.info --file test.nano \
		--file test_output.c --file test_program --root .test_output \
		--glob '*.out' --glob '*.out.c' --glob 'tests/**/*.out' --glob 'tests/**/*.out.c' \
		--glob '*.gcda' --glob '*.gcno' --glob '*.gcov' \
		--glob 'formal/*.vo' --glob 'formal/*.vok' --glob 'formal/*.vos' \
		--glob 'formal/*.glob' --glob 'formal/.*.aux'
	@echo "✅ Clean complete - ready for fresh build"

# Rebuild: Clean and build from scratch
rebuild: clean build

# ================================================
# Stage 1: C Reference Compiler/Interpreter
# ================================================

.PHONY: stage1

stage1: $(SENTINEL_STAGE1)

$(SENTINEL_STAGE1): $(COMPILER) $(FFI_BINDGEN)
	@echo "✓ Stage 1 complete (C reference binaries)"
	@touch $(SENTINEL_STAGE1)

# Build C reference compiler (nanoc_c) - used by self-hosted version
$(COMPILER_C): $(COMPILER_OBJECTS) | $(BIN_DIR)
	@echo "Stage 1: Building C reference compiler..."
	@# If objects were built with sanitizers/coverage, ensure we link with matching flags.
	@if nm obj/lexer.o 2>/dev/null | grep -q "__asan"; then \
		echo "  (Sanitizer instrumentation detected in objects - linking with sanitizer flags)"; \
		$(CC) $(CFLAGS) $(SANITIZE_FLAGS) -o $(COMPILER_C) $(COMPILER_OBJECTS) $(LDFLAGS) $(SANITIZE_FLAGS); \
	elif ls obj/*.gcno >/dev/null 2>&1; then \
		echo "  (Coverage instrumentation detected in objects - linking with coverage flags)"; \
		$(CC) $(CFLAGS) $(COVERAGE_FLAGS) -o $(COMPILER_C) $(COMPILER_OBJECTS) $(LDFLAGS) $(COVERAGE_FLAGS); \
	else \
		$(CC) $(CFLAGS) -o $(COMPILER_C) $(COMPILER_OBJECTS) $(LDFLAGS); \
	fi
	@echo "✓ C Compiler: $(COMPILER_C)"

# Default compiler target - link to nanoc_c initially (bootstrap will update to nanoc_stage2)
# `make nanoc` must work: the CI bench job invokes that name, not bin/nanoc.
.PHONY: nanoc
nanoc: $(COMPILER)

$(COMPILER): $(COMPILER_C) | $(BIN_DIR)
	@if [ -f $(SENTINEL_BOOTSTRAP3) ] && [ -f $(NANOC_STAGE2) ]; then \
		ln -sf nanoc_stage2 $(COMPILER); \
		echo "✓ Compiler: $(COMPILER) -> nanoc_stage2 (self-hosted)"; \
	else \
		ln -sf nanoc_c $(COMPILER); \
		echo "✓ Compiler: $(COMPILER) -> $(COMPILER_C) (C reference)"; \
	fi

# Once bootstrap is installed, a normal build must refresh it before use.
ifneq ($(wildcard $(SENTINEL_BOOTSTRAP3)),)
$(COMPILER): | $(SENTINEL_BOOTSTRAP3)
endif

# Interpreter removed - NanoLang is a compiled language

# Interpreter binary: bin/nano runs programs directly via the tree-walking interpreter
$(INTERPRETER): $(INTERPRETER_OBJECTS) | $(BIN_DIR)
	$(CC) $(CFLAGS) -o $(INTERPRETER) $(INTERPRETER_OBJECTS) $(LDFLAGS)
	@echo "✓ Interpreter: $(INTERPRETER)"

# REPL binary: bin/nanolang-repl — interactive read-eval-print loop
REPL_BINARY   = $(BIN_DIR)/nanolang-repl
REPL_OBJECTS  = $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) \
                $(OBJ_DIR)/repl.o $(OBJ_DIR)/repl_main.o $(OBJ_DIR)/proptest.o

$(OBJ_DIR)/repl.o: $(SRC_DIR)/repl.c $(HEADERS) | $(OBJ_DIR)
	$(CC) $(CFLAGS) -c $(SRC_DIR)/repl.c -o $(OBJ_DIR)/repl.o

$(OBJ_DIR)/repl_main.o: $(SRC_DIR)/repl_main.c $(HEADERS) | $(OBJ_DIR)
	$(CC) $(CFLAGS) -c $(SRC_DIR)/repl_main.c -o $(OBJ_DIR)/repl_main.o

$(REPL_BINARY): $(REPL_OBJECTS) | $(BIN_DIR)
	$(CC) $(CFLAGS) -o $(REPL_BINARY) $(REPL_OBJECTS) $(LDFLAGS)
	@echo "✓ REPL: $(REPL_BINARY)"

.PHONY: test-eval-tuple-vector-guards
test-eval-tuple-vector-guards: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(OBJ_DIR)/eval_tuple_vector_allocations.o $(OBJ_DIR)/eval_io_faults.o
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_eval_tuple_vector_guards tests/test_eval_tuple_vector_guards.c $(filter-out $(OBJ_DIR)/eval.o $(OBJ_DIR)/eval/eval_io.o,$(COMMON_OBJECTS)) $(OBJ_DIR)/eval_tuple_vector_allocations.o $(OBJ_DIR)/eval_io_faults.o $(RUNTIME_OBJECTS) $(LDFLAGS)
	$(OBJ_DIR)/test_eval_tuple_vector_guards

$(OBJ_DIR)/eval_tuple_vector_allocations.o: src/eval.c $(HEADERS) Makefile.gnu | $(OBJ_DIR)
	$(CC) $(CFLAGS) -Dmalloc=nano_tuple_test_malloc -c $< -o $@

test-units: test-eval-tuple-vector-guards

.PHONY: test-repl-callable-lifetimes
test-repl-callable-lifetimes: $(REPL_BINARY)
	NANO_REPL=$(abspath $(REPL_BINARY)) python3 -m unittest -v tests.test_repl_callable_lifetimes

.PHONY: test-module-list-preparation
test-module-list-preparation: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_module_list_preparation tests/test_module_list_preparation.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	$(OBJ_DIR)/test_module_list_preparation "$(CURDIR)"

test-units: test-module-list-preparation

.PHONY: test-module-rejection-rollback
test-module-rejection-rollback: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_module_rejection_rollback tests/test_module_rejection_rollback.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	$(OBJ_DIR)/test_module_rejection_rollback

test-units: test-module-rejection-rollback

.PHONY: test-repl-admission
test-repl-admission: $(REPL_BINARY)
	NANO_REPL=$(abspath $(REPL_BINARY)) python3 -m unittest -v tests.test_repl_admission

test-units: test-repl-admission

ifeq ($(UNAME_S),Linux)
REPL_SAVE_FAULT_LIBRARY ?= $(OBJ_DIR)/repl_save_faults.so
$(REPL_SAVE_FAULT_LIBRARY): tests/support/repl_save_faults.c | $(OBJ_DIR)
	$(CC) $(filter-out -D_GNU_SOURCE,$(CFLAGS)) -shared -o $@ $< -ldl
endif

.PHONY: test-repl-session
test-repl-session: $(REPL_BINARY) $(REPL_SAVE_FAULT_LIBRARY)
	NANO_REPL=$(abspath $(REPL_BINARY)) NANO_REPL_SAVE_FAULTS="$(abspath $(REPL_SAVE_FAULT_LIBRARY))" python3 -m unittest -v tests.test_repl_session

test-units: test-repl-session

.PHONY: test-repl-result-scopes
test-repl-result-scopes: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_repl_result_scopes tests/test_repl_result_scopes.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(OBJ_DIR)/test_repl_result_scopes

test-units: test-repl-result-scopes

.PHONY: test-repl-state
test-repl-state: $(REPL_BINARY)
	NANO_REPL=$(abspath $(REPL_BINARY)) python3 -m unittest -v tests.test_repl_state

# I include both gates after qualifying the strict standalone build (#1205).
test-units: test-repl-callable-lifetimes test-repl-state

.PHONY: repl
repl: $(REPL_BINARY)

# LSP server binary: bin/nanolang-lsp speaks JSON-RPC 2.0 over stdio
LSP_SERVER = $(BIN_DIR)/nanolang-lsp
LSP_OBJECTS = $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(OBJ_DIR)/lsp_server.o

$(OBJ_DIR)/lsp_server.o: $(SRC_DIR)/lsp_server.c $(HEADERS) | $(OBJ_DIR)
	$(CC) $(CFLAGS) -c $(SRC_DIR)/lsp_server.c -o $(OBJ_DIR)/lsp_server.o

$(LSP_SERVER): $(LSP_OBJECTS) | $(BIN_DIR)
	$(CC) $(CFLAGS) -o $(LSP_SERVER) $(LSP_OBJECTS) $(LDFLAGS)
	@echo "✓ LSP Server: $(LSP_SERVER)"

.PHONY: lsp
lsp: $(LSP_SERVER)

.PHONY: test-lsp-match-guard
test-lsp-match-guard: $(LSP_SERVER)
	@./tests/test_lsp_match_guard.sh $(LSP_SERVER)

# DAP server binary: bin/nanolang-dap speaks Debug Adapter Protocol over stdio
DAP_SERVER = $(BIN_DIR)/nanolang-dap
DAP_OBJECTS = $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(OBJ_DIR)/dap_server.o

$(OBJ_DIR)/dap_server.o: $(SRC_DIR)/dap_server.c $(HEADERS) | $(OBJ_DIR)
	$(CC) $(CFLAGS) -c $(SRC_DIR)/dap_server.c -o $(OBJ_DIR)/dap_server.o

$(DAP_SERVER): $(DAP_OBJECTS) | $(BIN_DIR)
	$(CC) $(CFLAGS) -o $(DAP_SERVER) $(DAP_OBJECTS) $(LDFLAGS)
	@echo "✓ DAP Server: $(DAP_SERVER)"

.PHONY: dap
dap: $(DAP_SERVER)

$(FFI_BINDGEN): $(OBJ_DIR)/ffi_bindgen.o $(OBJ_DIR)/utf8.o | $(BIN_DIR)
	$(CC) $(CFLAGS) -o $(FFI_BINDGEN) $(OBJ_DIR)/ffi_bindgen.o $(OBJ_DIR)/utf8.o $(LDFLAGS)

$(BIN_DIR)/nano_lint: tools/nano_lint.nano | $(BIN_DIR)
	@$(TIMEOUT_CMD) $(COMPILER) tools/nano_lint.nano -o $(BIN_DIR)/nano_lint

# Object file compilation
$(COMPILER_OBJECTS): | $(OBJ_DIR) $(OBJ_DIR)/runtime $(OBJ_DIR)/eval

$(OBJ_DIR)/ffi_bindgen.o: src/ffi_bindgen.c | $(OBJ_DIR)
	$(CC) $(CFLAGS) -c src/ffi_bindgen.c -o $(OBJ_DIR)/ffi_bindgen.o

# Special dependency: transpiler.o depends on transpiler_iterative_v3_twopass.c (which is #included)
$(OBJ_DIR)/typechecker.o: $(SRC_DIR)/typechecker_purity.c $(SRC_DIR)/typechecker_passive.c $(SRC_DIR)/generated/purity_intrinsics.h

$(OBJ_DIR)/transpiler.o: $(SRC_DIR)/transpiler.c $(SRC_DIR)/transpiler_iterative_v3_twopass.c $(HEADERS) | $(OBJ_DIR)
	$(CC) $(CFLAGS) -c $(SRC_DIR)/transpiler.c -o $@

$(OBJ_DIR)/%.o: $(SRC_DIR)/%.c $(HEADERS) | $(OBJ_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJ_DIR)/runtime/%.o: $(RUNTIME_DIR)/%.c $(HEADERS) | $(OBJ_DIR) $(OBJ_DIR)/runtime
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJ_DIR)/eval/%.o: $(SRC_DIR)/eval/%.c $(HEADERS) | $(OBJ_DIR) $(OBJ_DIR)/eval
	$(CC) $(CFLAGS) -c $< -o $@

# ================================================
# Stage 2: Self-Hosted Components (compile and test with stage1)
# ================================================

.PHONY: stage2

stage2: $(SENTINEL_STAGE2)

$(SENTINEL_STAGE2): $(SENTINEL_STAGE1) $(SELFHOST_SOURCES) Makefile.gnu
	@echo ""
	@echo "=========================================="
	@echo "Stage 2: Building Self-Hosted Components"
	@echo "=========================================="
	@echo "Compiling components with $(COMPILER)..."
	@echo ""
	@mkdir -p "$(COMPONENT_LOG_DIR)"
	@# Compile each self-hosted component (STRICT: must produce an executable binary)
	@# If compiler is ASan-instrumented, disable leak detection during compilation.
	@if nm obj/lexer.o 2>/dev/null | grep -q "__asan"; then \
		echo "  (ASan build detected - disabling leak detection for stage2 compiler runs)"; \
		export ASAN_OPTIONS=detect_leaks=0; \
	fi; \
	success=0; fail=0; \
	for comp in $(SELFHOST_COMPONENTS); do \
		src="$$comp"; \
		if [ "$$comp" = "parser" ]; then src="parser_driver"; fi; \
		if [ "$$comp" = "typecheck" ]; then src="typecheck_driver"; fi; \
		if [ "$$comp" = "nanoisa_emitter" ]; then src="nanoisa_driver"; fi; \
		out="$(BIN_DIR)/$$comp"; \
		log="$(COMPONENT_LOG_DIR)/stage2_$$comp.log"; \
		echo "  Building $$comp..."; \
		rm -f "$$out" "$$log"; \
		if $(TIMEOUT_CMD) $(COMPILER) "$(SRC_NANO_DIR)/$$src.nano" -o "$$out" >"$$log" 2>&1; then \
			if [ -x "$$out" ]; then \
				echo "    ✓ $$comp compiled successfully"; \
				success=$$((success + 1)); \
			else \
				echo "    ❌ $$comp: compiler returned success but binary missing/not executable: $$out"; \
				tail -80 "$$log" || true; \
				exit 1; \
			fi; \
		else \
			echo "    ❌ $$comp compilation failed"; \
			tail -80 "$$log" || true; \
			exit 1; \
		fi; \
		echo ""; \
	done; \
	echo "✓ Stage 2: $$success/3 components built successfully"; \
	touch $(SENTINEL_STAGE2)

# ================================================
# Stage 3: Execute bounded component entry assertions
# ================================================

.PHONY: stage3

stage3: $(SENTINEL_STAGE3)

$(SENTINEL_STAGE3): $(SENTINEL_STAGE2)
	@echo ""
	@echo "=========================================="
	@echo "Stage 3: Bootstrap Validation"
	@echo "=========================================="
	@echo "Validating self-hosted components..."
	@echo ""
	@mkdir -p "$(COMPONENT_LOG_DIR)"
	@# Each driver executes explicit entry assertions; imported shadows are separate.
	@success=0; fail=0; missing=0; \
	for comp in $(SELFHOST_COMPONENTS); do \
		bin="$(BIN_DIR)/$$comp"; \
		log="$(COMPONENT_LOG_DIR)/stage3_$$comp.log"; \
		if [ ! -x "$$bin" ]; then \
			echo "  ❌ Missing component binary: $$bin"; \
			missing=$$((missing + 1)); \
			continue; \
		fi; \
		echo "  Checking $$comp entry assertions..."; \
		if $(TIMEOUT_CMD) "$$bin" >"$$log" 2>&1; then \
			echo "    ✓ $$comp entry assertions passed"; \
			success=$$((success + 1)); \
		else \
			echo "    ❌ $$comp entry assertions failed"; \
			tail -120 "$$log" || true; \
			exit 1; \
		fi; \
	done; \
	echo ""; \
	if [ $$missing -eq 0 ] && [ $$success -eq 3 ]; then \
		echo "✓ Stage 3: $$success/3 component entry checks passed; imported shadows are separate"; \
		touch $(SENTINEL_STAGE3); \
	else \
		echo "❌ Stage 3: FAILED - validated $$success/3 (missing: $$missing)"; \
		echo "See $(COMPONENT_LOG_DIR)/stage3_<component>.log for details."; \
		exit 1; \
	fi

# ================================================
# TRUE Bootstrap (GCC-style: Stage 0 → 1 → 2 → 3)
# ================================================

.PHONY: bootstrap bootstrap0 bootstrap1 bootstrap2 bootstrap3

# I do not trust a stamp when its compiler artifact has disappeared, even
# when a later stage was requested directly.
.PHONY: missing-bootstrap-artifact
ifeq ($(wildcard $(NANOC_STAGE1)),)
$(SENTINEL_BOOTSTRAP1): missing-bootstrap-artifact
endif
ifneq ($(words $(wildcard $(BIN_DIR)/nanoc_seed.nvm $(BIN_DIR)/nanoc_stage1.nvm $(BIN_DIR)/nanoc_bootstrap.json)),3)
$(SENTINEL_BOOTSTRAP1): missing-bootstrap-artifact
endif
ifeq ($(wildcard $(BIN_DIR)/nanoc_stage2.nvm),)
$(SENTINEL_BOOTSTRAP2): missing-bootstrap-artifact
endif
ifeq ($(wildcard $(NANOC_STAGE2)),)
$(SENTINEL_BOOTSTRAP2): missing-bootstrap-artifact
endif

# Full bootstrap: Run all stages
bootstrap: $(SENTINEL_BOOTSTRAP3)
	@echo ""
	@echo "=========================================="
	@echo "✅ TRUE BOOTSTRAP COMPLETE!"
	@echo "=========================================="
	@$(MAKE) bootstrap-status
	@echo ""
	@echo "✓ Self-hosted compiler installed as bin/nanoc"
	@echo "✓ Stage binaries preserved in bin/ for verification"
	@echo "✓ All future builds will use the self-hosted compiler"
	@echo ""

# Bootstrap and install: DEPRECATED - bootstrap now auto-installs
# This target is kept for backwards compatibility but now just calls bootstrap
bootstrap-install: bootstrap
	@echo ""
	@echo "=========================================="
	@echo "NOTE: bootstrap-install is DEPRECATED"
	@echo "=========================================="
	@echo ""
	@echo "The 'make bootstrap' target now automatically installs"
	@echo "the self-hosted compiler. This target is kept for"
	@echo "backwards compatibility but does nothing extra."
	@echo ""
	@echo "To verify installation:"
	@echo "  ls -lh bin/nanoc*"
	@echo ""

# Bootstrap Stage 0: Build C reference compiler
bootstrap0: $(SENTINEL_BOOTSTRAP0)

$(SENTINEL_BOOTSTRAP0): $(COMPILER_C)
	@echo "✓ Bootstrap Stage 0: C reference compiler ready"
	@touch $(SENTINEL_BOOTSTRAP0)

# I generate raw modules in NanoVM; native translation is a separate step.
BOOTSTRAP_NANOISA_TIMEOUT ?= 1800
BOOTSTRAP_NANOISA = python3 scripts/bootstrap_nanoisa.py
BOOTSTRAP_NANOISA_INPUTS = scripts/bootstrap_nanoisa.py tests/bootstrap_native_guard.py
BOOTSTRAP_TOOL_BINARIES = $(addprefix $(BIN_DIR)/,nano_virt nano_vm nanoisa nvm2c nano_aot_runtime.o) $(if $(filter Linux,$(UNAME_S)),$(BIN_DIR)/nano_as_capture.so)

bootstrap1: $(SENTINEL_BOOTSTRAP1)

$(SENTINEL_BOOTSTRAP1): $(SENTINEL_BOOTSTRAP0) $(MODULE_INDEX) $(SELFHOST_SOURCES) Makefile.gnu $(BOOTSTRAP_NANOISA_INPUTS) $(BOOTSTRAP_TOOL_BINARIES) | nano_virt nano_vm nanoisa_dump nvm2c nvm2c-runtime
	@rm -f $(SENTINEL_BOOTSTRAP1) $(SENTINEL_BOOTSTRAP2) $(SENTINEL_BOOTSTRAP3)
	@$(BOOTSTRAP_ENV) $(BOOTSTRAP_NANOISA) stage1 --timeout $(BOOTSTRAP_NANOISA_TIMEOUT)
	@touch $@

bootstrap2: $(SENTINEL_BOOTSTRAP2)

$(SENTINEL_BOOTSTRAP2): $(SENTINEL_BOOTSTRAP1)
	@rm -f $(SENTINEL_BOOTSTRAP2) $(SENTINEL_BOOTSTRAP3)
	@$(BOOTSTRAP_ENV) $(BOOTSTRAP_NANOISA) stage2 --timeout $(BOOTSTRAP_NANOISA_TIMEOUT)
	@touch $@

# Verify that each bootstrap stage produced stand-alone compilers that can compile and run a smoke test
.PHONY: verify-bootstrap
verify-bootstrap: bootstrap
	@echo ""
	@echo "=========================================="
	@echo "Verifying Bootstrap Artifacts"
	@echo "=========================================="
	@test -x $(NANOC_STAGE1) || { echo "❌ Missing: $(NANOC_STAGE1)"; exit 1; }
	@test -x $(NANOC_STAGE2) || { echo "❌ Missing: $(NANOC_STAGE2)"; exit 1; }
	@echo "✓ Found stage compilers:"
	@ls -lh $(NANOC_STAGE1) $(NANOC_STAGE2)
	@echo ""
	@echo "Smoke test: stage1 compiles + runs nl_hello.nano..."
	@$(TIMEOUT_CMD) $(NANOC_STAGE1) examples/language/nl_hello.nano -o $(BOOTSTRAP_TMPDIR)/bootstrap_verify_stage1 && $(TIMEOUT_CMD) $(BOOTSTRAP_TMPDIR)/bootstrap_verify_stage1 >/dev/null
	@echo "✓ stage1 ok"
	@echo "Smoke test: stage2 compiles + runs nl_hello.nano..."
	@$(TIMEOUT_CMD) $(NANOC_STAGE2) examples/language/nl_hello.nano -o $(BOOTSTRAP_TMPDIR)/bootstrap_verify_stage2 && $(TIMEOUT_CMD) $(BOOTSTRAP_TMPDIR)/bootstrap_verify_stage2 >/dev/null
	@echo "✓ stage2 ok"

.PHONY: verify-no-nanoc_c verify-no-nanoc_c-check

verify-no-nanoc_c: $(SENTINEL_BOOTSTRAP3)
	@$(TIMEOUT_CMD) $(VERIFY_SCRIPT) $(COMPILER) $(COMPILER_C) $(VERIFY_SMOKE_SOURCE)

verify-no-nanoc_c-check:
	@$(TIMEOUT_CMD) $(VERIFY_SCRIPT) $(COMPILER) $(COMPILER_C) $(VERIFY_SMOKE_SOURCE)

# I install only after raw equality, immutable closure and native smoke checks.
bootstrap3: $(SENTINEL_BOOTSTRAP3)

$(SENTINEL_BOOTSTRAP3): $(SENTINEL_BOOTSTRAP2)
	@rm -f $(SENTINEL_BOOTSTRAP3)
	@$(BOOTSTRAP_ENV) $(BOOTSTRAP_NANOISA) verify --timeout $(BOOTSTRAP_NANOISA_TIMEOUT)
	@set -e; \
	ln -sf nanoc_stage2 $(COMPILER); \
	echo "I installed bin/nanoc from the verified Stage 2 module."; \
	$(TIMEOUT_CMD) $(COMPILER) examples/language/nl_hello.nano -o $(BOOTSTRAP_TMPDIR)/bootstrap_installed_test; \
	$(TIMEOUT_CMD) $(BOOTSTRAP_TMPDIR)/bootstrap_installed_test >/dev/null; \
	$(TIMEOUT_CMD) $(VERIFY_SCRIPT) $(COMPILER) $(COMPILER_C) $(VERIFY_SMOKE_SOURCE); \
	touch $(SENTINEL_BOOTSTRAP3)

# Show bootstrap status
bootstrap-status:
	@echo "Bootstrap Status:"
	@echo ""
	@if [ -f $(SENTINEL_BOOTSTRAP0) ]; then \
		echo "  ✅ Stage 0: C reference compiler (bin/nanoc)"; \
	else \
		echo "  ❌ Stage 0: Not built"; \
	fi
	@if [ -f $(SENTINEL_BOOTSTRAP1) ]; then \
		echo "  ✅ Stage 1: Self-hosted compiler ($(NANOC_STAGE1))"; \
	else \
		echo "  ❌ Stage 1: Not built"; \
	fi
	@if [ -f $(SENTINEL_BOOTSTRAP2) ]; then \
		echo "  ✅ Stage 2: Recompiled compiler ($(NANOC_STAGE2))"; \
	else \
		echo "  ❌ Stage 2: Not built"; \
	fi
	@if [ -f $(SENTINEL_BOOTSTRAP3) ]; then \
		echo "  Stage 3: recorded comparison and installed-compiler smoke checks passed."; \
		echo ""; \
		echo "  I do not infer compiler correctness or release readiness from this stamp."; \
	else \
		echo "  ❌ Stage 3: Not verified"; \
	fi
	@echo ""

# ================================================
# Profiled Bootstrap (Self-Analysis)
# ================================================
# I use the C seed's diagnostic -pg instrumentation on the current compiler
# components; my product backend remains NanoISA.
# This creates _p suffixed binaries with profiling enabled, runs them on
# real workloads, and outputs LLM-ready JSON for hotspot analysis.

.PHONY: bootstrap-profile bootstrap-profile-macos bootstrap-profile-linux

# Profiled binaries
PARSER_P = $(BIN_DIR)/parser_p
TYPECHECK_P = $(BIN_DIR)/typecheck_p
NANOISA_P = $(BIN_DIR)/nanoisa_emitter_p

bootstrap-profile: build
	@echo ""
	@echo "=========================================="
	@echo "Bootstrap Profile: Self-Analysis Mode"
	@echo "=========================================="
	@echo ""
	@echo "Building profiled compiler components..."
	@echo ""
	@# Build profiled parser
	@echo "  [1/3] Building parser_p..."
	@$(TIMEOUT_CMD) $(COMPILER_C) $(SRC_NANO_DIR)/parser_driver.nano -o $(PARSER_P) -pg
	@echo ""
	@# Build profiled typecheck
	@echo "  [2/3] Building typecheck_p..."
	@$(TIMEOUT_CMD) $(COMPILER_C) $(SRC_NANO_DIR)/typecheck_driver.nano -o $(TYPECHECK_P) -pg
	@echo ""
	@# Build profiled NanoISA emitter
	@echo "  [3/3] Building nanoisa_emitter_p..."
	@$(TIMEOUT_CMD) $(COMPILER_C) $(SRC_NANO_DIR)/nanoisa_driver.nano -o $(NANOISA_P) -pg
	@echo ""
	@echo "=========================================="
	@echo "Running profiled components..."
	@echo "=========================================="
	@echo ""
	@# Run profiled parser
	@echo ">>> PROFILING: parser_p on self (parser.nano)"
	@echo "-------------------------------------------"
	@$(PARSER_P) 2>&1
	@echo ""
	@# Run profiled typecheck
	@echo ">>> PROFILING: typecheck_p on self (typecheck.nano)"
	@echo "-------------------------------------------"
	@$(TYPECHECK_P) 2>&1
	@echo ""
	@# Run profiled NanoISA emitter
	@echo ">>> PROFILING: nanoisa_emitter_p on self (compiler/nanoisa_codegen.nano)"
	@echo "-------------------------------------------"
	@$(NANOISA_P) 2>&1
	@echo ""
	@echo "=========================================="
	@echo "✅ Bootstrap Profile Complete"
	@echo "=========================================="
	@echo ""
	@echo "Profiled binaries created:"
	@ls -lh $(BIN_DIR)/*_p 2>/dev/null || echo "  (none found)"
	@echo ""
	@echo "Analysis: Look for nl_ prefixed functions with high sample counts"
	@echo "These are NanoLang-generated hotspots that may benefit from optimization."
	@echo ""

# macOS-specific profile run
bootstrap-profile-macos: bootstrap-profile
	@echo "Running on macOS with sample(1)..."
	@echo "Platform-specific profiling complete."

# Linux-specific profile run  
bootstrap-profile-linux: bootstrap-profile
	@echo "Running on Linux with gprofng..."
	@echo "Platform-specific profiling complete."

# ================================================
# Additional Targets
# ================================================

# Show build status
status:
	@echo "Build Status:"
	@echo ""
	@if [ -f $(SENTINEL_STAGE1) ]; then \
		echo "  ✅ Stage 1: C reference compiler ($(COMPILER))"; \
	else \
		echo "  ❌ Stage 1: Not built"; \
	fi
	@if [ -f $(SENTINEL_STAGE2) ]; then \
		echo "  ✅ Stage 2: Self-hosted components compiled"; \
		for comp in $(SELFHOST_COMPONENTS); do \
			if [ -f $(BIN_DIR)/$$comp ]; then \
				echo "    • $$comp"; \
			fi; \
		done; \
	else \
		echo "  ❌ Stage 2: Not built"; \
	fi
	@if [ -f $(SENTINEL_STAGE3) ]; then \
		echo "  ✅ Stage 3: Bootstrap validated"; \
	else \
		echo "  ❌ Stage 3: Not built"; \
	fi
	@echo ""

# Stage 1.5: Hybrid compiler
stage1.5: $(HYBRID_COMPILER)
	@echo "✓ Stage 1.5 hybrid compiler built: $(HYBRID_COMPILER)"

$(HYBRID_COMPILER): $(HYBRID_OBJECTS) | $(BIN_DIR)
	$(CC) $(CFLAGS) -o $(HYBRID_COMPILER) $(HYBRID_OBJECTS) $(LDFLAGS)

$(OBJ_DIR)/lexer_nano.o: src_nano/lexer_main.nano $(COMPILER) | $(OBJ_DIR)
	@echo "Compiling nanolang lexer..."
	$(TIMEOUT_CMD) $(COMPILER) src_nano/lexer_main.nano -o $(OBJ_DIR)/lexer_nano.tmp --keep-c
	$(TIMEOUT_CMD) sed -e '/\/\* C main() entry point/,/^}/d' $(OBJ_DIR)/lexer_nano.tmp.c > $(OBJ_DIR)/lexer_nano_noMain.c
	$(CC) $(CFLAGS) -c $(OBJ_DIR)/lexer_nano_noMain.c -o $@
	@rm -f $(OBJ_DIR)/lexer_nano.tmp $(OBJ_DIR)/lexer_nano.tmp.c $(OBJ_DIR)/lexer_nano_noMain.c

# Dependency checking
.PHONY: check-deps check-deps-sdl module-package-audit
check-deps:
	@echo "Checking build dependencies..."
	@command -v $(CC) >/dev/null 2>&1 || { echo "❌ Error: $(CC) not found. Please install a C compiler."; exit 1; }
	@command -v make >/dev/null 2>&1 || { echo "❌ Error: make not found. Please install make."; exit 1; }
	@echo "✓ Core dependencies satisfied ($(CC), make)"

check-deps-sdl:
	@echo "Checking SDL2 dependencies for graphics examples..."
	@if [ "$$(uname -s)" = "Darwin" ]; then \
		if ! command -v brew >/dev/null 2>&1; then \
			echo "⚠️  Homebrew not found on macOS"; \
			echo "   Will attempt to install SDL2 automatically when needed"; \
		elif ! command -v pkg-config >/dev/null 2>&1 || ! pkg-config --exists sdl2 2>/dev/null; then \
			echo "⚠️  SDL2 not found"; \
			echo "   Will attempt to install automatically when building SDL modules"; \
		else \
			echo "✓ SDL2 found: $$(pkg-config --modversion sdl2)"; \
		fi; \
	elif [ "$$(uname -s)" = "Linux" ]; then \
		if ! command -v pkg-config >/dev/null 2>&1; then \
			echo "⚠️  pkg-config not found"; \
			echo "   Install with: sudo apt-get install pkg-config"; \
		elif ! pkg-config --exists sdl2 2>/dev/null; then \
			echo "⚠️  SDL2 not found"; \
			echo "   Will attempt to install automatically when building SDL modules"; \
			echo "   (You may be prompted for sudo password during module build)"; \
		else \
			echo "✓ SDL2 found: $$(pkg-config --modversion sdl2)"; \
		fi; \
	fi

module-package-audit:
	@python3 tools/audit_module_packages.py

# Build with sanitizers
sanitize: CFLAGS += $(SANITIZE_FLAGS)
sanitize: LDFLAGS += $(SANITIZE_FLAGS)
sanitize: rebuild

# Build with coverage
coverage: CFLAGS += $(COVERAGE_FLAGS)
coverage: LDFLAGS += $(COVERAGE_FLAGS)
coverage: rebuild

# Configurable coverage threshold (override with: make coverage-check COVERAGE_THRESHOLD=70)
COVERAGE_THRESHOLD ?= 80.0

# Coverage report: build with instrumentation, run tests, generate HTML
coverage-report: coverage test
	@echo "Generating coverage report..."
	@$(TIMEOUT_CMD) lcov --capture --directory . --output-file coverage.info
	@$(TIMEOUT_CMD) lcov --remove coverage.info '/usr/*' --output-file coverage.info --ignore-errors unused
	@$(TIMEOUT_CMD) lcov --remove coverage.info '*/cJSON.c' --output-file coverage.info --ignore-errors unused
	@$(TIMEOUT_CMD) genhtml coverage.info --output-directory $(COV_DIR) --branch-coverage
	@echo "✅ Coverage report: $(COV_DIR)/index.html"
	@$(MAKE) coverage-check

# Coverage threshold check: parse coverage.info and fail if below COVERAGE_THRESHOLD
coverage-check: coverage.info
	@echo "Checking coverage threshold (>= $(COVERAGE_THRESHOLD)%)..."
	@COVERAGE=$$(lcov --summary coverage.info 2>&1 | grep "lines\." | grep -oE '[0-9]+\.[0-9]+' | head -1); \
	if [ -z "$$COVERAGE" ]; then \
		echo "⚠️  Could not parse coverage percentage from coverage.info"; \
		exit 1; \
	fi; \
	echo "Line coverage: $$COVERAGE%"; \
	if command -v bc >/dev/null 2>&1; then \
		if echo "$$COVERAGE < $(COVERAGE_THRESHOLD)" | bc -l | grep -q '^1'; then \
			echo "❌ Coverage $$COVERAGE% is below threshold $(COVERAGE_THRESHOLD)%"; \
			echo "   Add more tests or lower COVERAGE_THRESHOLD to override."; \
			exit 1; \
		else \
			echo "✅ Coverage $$COVERAGE% meets threshold $(COVERAGE_THRESHOLD)%"; \
		fi; \
	else \
		echo "⚠️  bc not found — skipping numeric threshold check"; \
	fi

# Install binaries
install: $(COMPILER) vm nvm2c nvm2c-runtime install-resolver install-websocket-public-runtime install-file-public-runtime install-socket-public-runtime install-services-public-runtime
	install -d $(PREFIX)/bin
	python3 scripts/install_host_artifacts.py --binary "$(COMPILER)" --prefix "$(PREFIX)" --name nanoc
	install -m 755 $(COMPILER) $(PREFIX)/bin/nanoc
	install -m 755 bin/nano_virt $(PREFIX)/bin/nano_virt
	install -m 755 bin/nano_vm $(PREFIX)/bin/nano_vm
	install -m 755 bin/nano_cop $(PREFIX)/bin/nano_cop
	install -m 755 bin/nano_vmd $(PREFIX)/bin/nano_vmd
	install -m 755 bin/nanoisa $(PREFIX)/bin/nanoisa
	install -m 755 bin/nvm2c $(PREFIX)/bin/nvm2c
	install -m 644 bin/nano_aot_runtime.o $(PREFIX)/bin/nano_aot_runtime.o
ifeq ($(UNAME_S),Linux)
	install -m 755 bin/nano_as_capture.so $(PREFIX)/bin/nano_as_capture.so
endif
	@echo "Installed to $(PREFIX)/bin (nanoc, nano_virt, nano_vm, nano_cop, nano_vmd, nanoisa, nvm2c; explicit File runtime package)"

uninstall:
	python3 scripts/install_host_artifacts.py --prefix "$(PREFIX)" --name nanoc --uninstall
	rm -f "$(PREFIX)/bin/nano-resolver"
	rm -f "$(PREFIX)/lib/libnano_file_runtime.a" "$(PREFIX)/bin/nvm2c" "$(PREFIX)/bin/nano_aot_runtime.o"
	@for header in $(FILE_PUBLIC_HEADERS); do rm -f "$(PREFIX)/include/nanolang/file/$$header"; done
ifeq ($(UNAME_S),Linux)
	rm -f $(PREFIX)/bin/nano_as_capture.so
endif
	rm -f $(PREFIX)/bin/nanoc $(PREFIX)/bin/nano_virt $(PREFIX)/bin/nano_vm $(PREFIX)/bin/nano_cop $(PREFIX)/bin/nano_vmd $(PREFIX)/bin/nanoisa
	@echo "Uninstalled from $(PREFIX)/bin"

# Valgrind checks
valgrind: $(COMPILER)
	@echo "Running valgrind on test suite..."
	@for example in examples/*.nano; do \
		echo "Checking $$example..."; \
		valgrind --leak-check=full --error-exitcode=1 --quiet \
			$(TIMEOUT_CMD) $(COMPILER) $$example -o .test_output/valgrind_test 2>&1 | grep -v "Conditional jump" || true; \
	done
	@echo "Valgrind checks complete"

# Fuzzing targets
FUZZ_CC ?= clang
.PHONY: fuzz-parser-build fuzz-parser-check
fuzz-parser-build: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) | $(BIN_DIR)
	$(FUZZ_CC) $(CFLAGS) -O1 -fsanitize=fuzzer,address,undefined \
		-fno-sanitize-recover=all -fno-omit-frame-pointer \
		-o $(BIN_DIR)/fuzz_parser tests/fuzzing/fuzz_parser.c src/lexer.c src/parser.c \
		$(filter-out $(OBJ_DIR)/parser.o $(OBJ_DIR)/lexer.o,$(COMMON_OBJECTS)) \
		$(RUNTIME_OBJECTS) $(LDFLAGS)

fuzz-parser-check: fuzz-parser-build
	$(BIN_DIR)/fuzz_parser -runs=0 -detect_leaks=0 -timeout=5 \
		tests/fuzzing/corpus_parser

fuzz-build:
	@echo "Building fuzzing targets..."
	@mkdir -p tests/fuzzing
	@echo "Building simple lexer fuzzer..."
	@gcc -g -O1 -fsanitize=address \
		-Isrc \
		tests/fuzzing/simple_fuzz_lexer.c src/lexer.c \
		-o tests/fuzzing/simple_fuzz_lexer
	@echo "✓ Fuzzer binaries built in tests/fuzzing/"
	@echo "Note: For advanced fuzzing with libFuzzer or AFL++, see tests/fuzzing/README.md"

fuzz-lexer: fuzz-build
	@echo "Running lexer fuzzer on corpus..."
	@for f in tests/fuzzing/corpus_lexer/*.nano; do \
		echo "Testing $$f..."; \
		tests/fuzzing/simple_fuzz_lexer "$$f" || exit 1; \
	done
	@echo "✓ Lexer fuzzing complete (all seed files passed)"

fuzz: fuzz-lexer
	@echo "All fuzzing runs complete"

# Help
help:
	@echo "Nanolang Makefile - Build & Bootstrap Targets"
	@echo ""
	@echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
	@echo "Main Targets:"
	@echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
	@echo "  make build              - Build compiler (3-stage bootstrap)"
	@echo "  make vm                 - Build NanoISA VM backend (nano_virt, nano_vm, nano_cop, nano_vmd, nanoisa, nvm2c)"
	@echo "  make bootstrap          - TRUE 3-stage bootstrap (GCC-style)"
	@echo "  make test               - Build + run all tests (auto-detect best compiler)"
	@echo "  make test-github        - Run tests; on failures, auto-create/update GitHub issues"
	@echo ""
	@echo "Module Dependencies:"
	@echo "  make modules            - Check what dependencies are needed (no sudo)"
	@echo "  sudo make install-deps  - Install all missing dependencies (requires sudo)"
	@echo "  make module-package-audit - Validate module package metadata coverage"
	@echo "  make nano-style-audit    - Report current NanoLang source style debt"
	@echo "  make nano-style-audit-strict - Fail on NanoLang style debt outside the baseline"
	@echo ""
	@echo "Package Manager:"
	@echo "  make pkg-install        - Install packages from nano.toml"
	@echo "  make pkg-publish        - Publish package to registry"
	@echo "  make pkg-update         - Update all packages to latest"
	@echo "  make pkg-init           - Create a new nano.toml"
	@echo "  make pkg-list           - List installed packages"
	@echo ""
	@echo "  make examples           - Build examples once with bin/nanoc_c (default backend: c)"
	@echo "  make examples-available - Build available examples (GRACEFUL: skip missing deps)"
	@echo "  make examples-nanoisa   - Build examples as NanoISA .nvm bytecode"
	@echo "  make examples-stage2    - Explicitly build/use nanoc_stage1 for examples"
	@echo "  make examples-stage3    - Explicitly build/use nanoc_stage2 for examples"
	@echo "  make examples EXAMPLES_BACKEND=c|native|nanoisa|vm EXAMPLES_COMPILER_STAGE=c|stage2|stage3"
	@echo "  make examples-github    - Build examples; on failures, auto-create/update GitHub issues"
	@echo "  make launcher           - Launch example browser"
	@echo "  make clean              - Remove all artifacts"
	@echo "  make rebuild            - Clean + build"
	@echo ""
	@echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
	@echo "Testing Targets:"
	@echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
	@echo "  make test              - Test with best available compiler"
	@echo "  make test-stage1       - Test with C reference compiler only"
	@echo "  make test-stage2       - Test with nanoc_stage1 (first self-compile)"
	@echo "  make test-bootstrap    - Test with fully bootstrapped compiler"
	@echo "  make test-lang         - Test only core language features"
	@echo "  make test-app          - Test only application/integration tests"
	@echo "  make test-unit         - Test only unit tests"
	@echo "  make test-quick        - Quick test (language tests only)"
	@echo "  make test-validate-modules - Module validator keg-only/pkg-manager checks"
	@echo "  make test-launcher-makefile - make launcher must build sdl_example_launcher"
	@echo "  make test-module-dep-recheck - Module deps re-checked on warm object cache"
	@echo "  make test-vm           - Run all tests through NanoVM backend"
	@echo "  make test-daemon       - Run all tests through NanoVM daemon backend"
	@echo "  make test-units        - Run C unit tests (ISA + VM + codegen)"
	@echo "  make test-forth-gforth-diff - Forth 2012 pins and Gforth pi.fs differential"
	@echo "  make test-forth-jackson - Jackson v0.15.0 vendor pin and INCLUDE/file-access gap"
	@echo "  make test-forth-wordsets - Jackson Core plus optional word-set REFILL (skipped under gcov)"
	@echo "  make test-forth-core    - Jackson Core evidence via C file-source REFILL"
	@echo "  make test-forth-coreext - Jackson Core Ext via C file-source REFILL"
	@echo "  make test-forth-exception - Jackson Exception via C file-source REFILL"
	@echo "  make test-forth-double - Jackson Double via C file-source REFILL"
	@echo "  make test-forth-string - Jackson String via C file-source REFILL"
	@echo "  make test-forth-searchorder - Jackson Search Order via C file-source REFILL"
	@echo "  make test-forth-file   - Jackson File Access via C file-source REFILL"
	@echo "  make test-forth-memory - Jackson Memory-Allocation via C file-source REFILL"
	@echo "  make test-forth-locals - Jackson Locals via C file-source REFILL"
	@echo "  make test-forth-facility - Jackson Facility via C file-source REFILL"
	@echo "  make test-forth-tools - Jackson Programming Tools via C file-source REFILL"
	@echo "  make test-forth-float - Jackson Floating-Point via C file-source REFILL"
	@echo "  make test-forth-block - Jackson Block via C file-source REFILL (disposable RAM image)"
	@echo "  make test-forth-examples - 280 example T{ cases via Jackson tester.fr"
	@echo "  make test-forth-session - Forth session colon compile, dictionary, and sources"
	@echo "  make test-forth-pty    - Forth IDE PTY child stays alive and evaluates a line"
	@echo "  make test-forth-ide-smoke - compile sdl_forth_ide; xvfb init when available"
	@echo "  make test-bcp47       - BCP 47 parse, fallback, and process-locale resolve"
	@echo "  make test-locale-cli  - nanoc --locale / --print-locale"
	@echo "  make test-utf8        - RFC 3629 walker and pipeline diagnostic ids"
	@echo "  make test-catalog     - UTF-8 catalogs, fallback, format, completeness"
	@echo "  make test-nsi         - NSI v0 identifiers, params, typed payloads, document compatibility"
	@echo "  make test-nsi-gen     - NSI NanoLang/Forth/Python/Rust/C++ bindings, dispatch, NanoISA"
	@echo "  make test-nsi-runtime - NSI frames, adapters, handles, and unchanged-client acceptance"
	@echo "  make test-nsi-manifest - NSI module manifests, inventory, and discovery"
	@echo "  make test-nsi-cap     - NSI unforgeable capabilities, attenuation, audit"
	@echo "  make test-nsi-shm     - NSI capability-scoped shared memory and copy fallback"
	@echo "  make test-nsi-fabric  - NSI supervisor, POSIX host, editor as fabric client"
	@echo "  make test-nsi-policy  - effect map, inventory, deployment grants"
	@echo "  make test-nsi-journal - trap journal record, replay, HMAC, redact"
	@echo "  make test-nsi-obs     - traces, metrics, provenance, locale-stable audits"
	@echo "  make test-frontend-contract - 4.6 shared NanoISA frontend contract"
	@echo "  make test-scheme     - 4.6 Nano Scheme laboratory frontend"
	@echo "  make test-ml         - 4.6 Nano ML laboratory frontend"
	@echo "  make test-actor      - 4.6 Nano Actor laboratory frontend"
	@echo "  make test-dataflow   - 4.6 Nano Dataflow laboratory frontend"
	@echo "  make test-object     - 4.6 Nano Object laboratory frontend"
	@echo "  make test-shell      - 4.6 Nano Shell laboratory frontend"
	@echo "  make test-logic      - 4.6 Nano Logic laboratory frontend"
	@echo "  make test-frontend-matrix - 4.6 frontend matrix and measurements"
	@echo "  make test-sdl-term-mvp - compile modules/sdl_term/mvp.nano"
	@echo "  make test-log-utf8    - log event ids and bidi/ANSI sanitize"
	@echo "  make test-i18n-scripts - six-script example on C and NanoVM"
	@echo "  make test-locale-catalog - six-language catalog stderr vs English JSON"
	@echo "  make test-unicode-ffi - grapheme, NFC/NFD, casefold, display width"
	@echo "  make test-src-utf8    - nanoc rejects invalid UTF-8 source (CSRC01)"
	@echo "  make test-interpreter-examples - Language examples under bin/nano"
	@echo "  make test-nanoc-bench  - nanoc --bench writes non-zero ns/op"
	@echo "  make test-bench        - bench_native_run calls the interpreter"
	@echo "  make nano_forth        - Build bin/forth (NanoISA session REPL for the IDE)"
	@echo "  make test-nano-eval    - In-process SDL editor NanoLang eval session"
	@echo "  make nano_emacs_worker - Isolated walker for Nano Emacs (no dlopen in the frame)"
	@echo "  make test-nano-emacs-worker - Pipe protocol, crash-restart, freeze-defun"
	@echo "  make libnano-session   - Optional in-process walker dylib (tests only)"
	@echo "  make test-nano-emacs   - Compile examples/emacs/nano_emacs.nano with timeout"
	@echo "  make test-performance-monitoring-docs - Assert -pg / LLM profiling docs"
	@echo "  make test-nanoisa      - Run NanoISA unit tests (470 tests)"
	@echo "  make test-nanoisa-dump - Run NanoISA dump CLI tests"
	@echo "  make test-nvm2c        - Run nvm2c structured-C and CLI tests"
	@echo "  make test-nanoisa-src-nano - Cut A: src_nano .nasm vs C-seed bytecode"
	@echo "  make test-nanovm       - Run NanoVM unit tests (150 tests)"
	@echo "  make test-nanovirt     - Run codegen unit tests (62 tests)"
	@echo "  make test-glut-init    - Run GLUT initialization boundary tests (headless)"
	@echo "  make test-glut-launch  - Also launch the GLUT examples (opens windows)"
	@echo "  make fuzz              - Run fuzzing on seed corpus"
	@echo "  make fuzz-lexer        - Fuzz lexer with AddressSanitizer"
	@echo ""
	@echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
	@echo "Component Build (Stage Targets):"
	@echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
	@echo "  make nanoc       - Alias for bin/nanoc (CI bench job uses this name)"
	@echo "  make stage1      - C reference compiler"
	@echo "  make stage2      - Self-hosted components"
	@echo "  make stage3      - Component validation"
	@echo "  make status      - Show component build status"
	@echo ""
	@echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
	@echo "TRUE Bootstrap (Classic GCC-style):"
	@echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
	@echo "  make bootstrap         - 3-stage bootstrap + auto-install nanoc_stage2"
	@echo "  make bootstrap0        - Stage 0: C → nanoc"
	@echo "  make bootstrap1        - Stage 1: nanoc → nanoc_stage1"
	@echo "  make bootstrap2        - Stage 2: stage1 → nanoc_stage2"
	@echo "  make bootstrap3        - Stage 3: Verify + install nanoc_stage2"
	@echo "  make bootstrap-status  - Show bootstrap status"
	@echo "  make verify-no-nanoc_c - Ensure self-hosted compiler never shells out to nanoc_c"
	@echo ""
	@echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
	@echo "Development & Quality:"
	@echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
	@echo "  make sanitize        - Build with sanitizers (AddressSanitizer + UBSan)"
	@echo "  make coverage        - Build with coverage instrumentation"
	@echo "  make coverage-report - Generate HTML coverage report + threshold check (requires lcov)"
	@echo "  make coverage-check  - Check coverage.info meets threshold (COVERAGE_THRESHOLD=$(COVERAGE_THRESHOLD))"
	@echo "  make valgrind        - Run memory checks with valgrind"
	@echo "  make install         - Install to $(PREFIX)/bin"
	@echo "  make uninstall       - Uninstall from $(PREFIX)/bin (for example, PREFIX=/usr/local make uninstall)"
	@echo "  make vscode-ext      - Build VS Code extension (npm install + compile + vsce package)"
	@echo ""
	@echo "Coverage: Requires lcov (brew install lcov / apt-get install lcov)"
	@echo "Report generated in: coverage/index.html"
	@echo ""
	@echo "Component Build Process:"
	@echo "  Stage 1: C sources → nanoc + nano"
	@echo "  Stage 2: nanoc compiles parser/typechecker/NanoISA emitter"
	@echo "  Stage 3: Validate components work"
	@echo ""
	@echo "TRUE Bootstrap Process:"
	@echo "  Stage 0: C sources → bin/nanoc_c (C-based)"
	@echo "  Stage 1: nanoc_c compiles nanoc_v06.nano → nanoc_stage1"
	@echo "  Stage 2: nanoc_stage1 recompiles nanoc_v06.nano → nanoc_stage2"
	@echo "  Stage 3: Verify stage1 == stage2, install nanoc_stage2 as bin/nanoc"
	@echo ""
	@echo "After bootstrap: bin/nanoc → nanoc_stage2 (self-hosted compiler)"

# Aliases for test-with-github
test-github: test-with-github

examples-github:
	@$(TIMEOUT_CMD) python3 scripts/autogithub.py --examples

# CI-friendly: one summary issue per run (per branch), auto-closed when green
test-github-ci:
	@$(TIMEOUT_CMD) python3 scripts/autogithub.py --tests --mode summary --close-on-success

examples-github-ci:
	@$(TIMEOUT_CMD) python3 scripts/autogithub.py --examples --mode summary --close-on-success
	@echo ""
	@echo "Sentinels:"
	@echo "  .stage{1,2,3}.built - Component build"
	@echo "  .bootstrap{0,1,2,3}.built - True bootstrap"
	@echo ""

# Interactive playground (browser editor + eval server)
.PHONY: playground
playground:
	@echo "Starting Nanolang Playground on http://localhost:8792 ..."
	@node playground/server.mjs

# VS Code extension
vscode-ext:
	@echo "Building VS Code extension..."
	@cd vscode && npm install
	@cd vscode && npm run compile
	@cd vscode && npm run package
	@echo "Extension packaged: vscode/nanolang-*.vsix"
	@echo "Install with: code --install-extension vscode/nanolang-*.vsix"

# I retain the historical browser bundle, not a current interpreter rebuild.
# My NanoISA Wasm translator has a separate scalar contract and test target.
.PHONY: wasm-playground
wasm-playground:
	@echo "I cannot rebuild the historical browser interpreter with this source tree." >&2
	@echo "I test my separate scalar NanoISA Wasm translator with make test-nvm2wasm." >&2
	@echo "I retain browser bundle limitations in examples/playground/README.md." >&2
	@exit 1

# Directory creation
$(OBJ_DIR):
	mkdir -p $(OBJ_DIR)

$(OBJ_DIR)/runtime: | $(OBJ_DIR)
	mkdir -p $(OBJ_DIR)/runtime

$(OBJ_DIR)/eval: | $(OBJ_DIR)
	mkdir -p $(OBJ_DIR)/eval

$(BIN_DIR):
	mkdir -p $(BIN_DIR)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

.PHONY: all build vm test test-selfhosted test-docs test-doc-md test-nanoisa test-nanoisa-dump test-nanovm test-nanovirt nano_vm nano_vmd nano_virt nano_cop nanoisa_dump nvm2c nanoisa_emit test-nvm2c test-nanoisa-src-nano test-nanovm-daemon test-nanovm-integration test-cop-lifecycle test-vm test-vm-examples test-daemon examples examples-core examples-c examples-full examples-stage1 examples-stage2 examples-stage3 examples-bootstrap-stage2 examples-bootstrap-stage3 examples-backend-c examples-nanoisa examples-vm examples-available launcher examples-no-sdl vm-examples examples-vm-build vm-launcher examples-vm-launcher vm-launcher-sdl examples-vm-launcher-sdl clean rebuild help status sanitize coverage coverage-report install install-deps uninstall valgrind stage1.5 bootstrap-status bootstrap-install modules module-self-test module-mvp module-package-audit release release-major release-minor package-json pkg-install pkg-publish pkg-update pkg-init pkg-list nanoc

# ================================================
# AGENTFS PUBLISH
# ================================================
# Compile a .nano file to WASM and publish to AgentFS for use in agentOS
# Usage:
#   make publish SOURCE=src/my_agent.nano
#   make publish SOURCE=src/my_agent.nano CAPABILITIES=fs,net
#   make publish SOURCE=src/my_agent.nano AGENTFS_URL=http://localhost:8791
publish:
ifndef SOURCE
	@echo "Usage: make publish SOURCE=<file.nano> [CAPABILITIES=fs,net] [AGENTFS_URL=http://...]"
	@echo "       make publish SOURCE=examples/hello.nano --dry-run ARGS=--dry-run"
	@exit 1
endif
	@scripts/nanoc-publish.sh $(SOURCE) \
		$(if $(CAPABILITIES),--capabilities "$(CAPABILITIES)") \
		$(if $(AGENTFS_URL),--agentfs "$(AGENTFS_URL)") \
		$(ARGS)

publish-dry-run:
ifndef SOURCE
	@echo "Usage: make publish-dry-run SOURCE=<file.nano>"
	@exit 1
endif
	@scripts/nanoc-publish.sh $(SOURCE) --dry-run --verbose

.PHONY: publish publish-dry-run

# ================================================
# RELEASE AUTOMATION
# ================================================

# Create a new release (default: patch version bump)
# Usage:
#   make release              # Bump patch version (x.y.Z)
#   make release-minor        # Bump minor version (x.Y.0)
#   make release-major        # Bump major version (X.0.0)
package-json:
	@version="$${VERSION:-$$(git tag -l 'v*' --sort=-v:refname | sed -n '1{s/^v//;p;q;}')}"; \
	if [ -z "$$version" ]; then version="0.0.0"; fi; \
	python3 scripts/generate_root_package_json.py "$$version"

.PHONY: test-release-version
test-units: test-release-version
.PHONY: test-compiler-version
test-quick test-units: test-compiler-version
test-compiler-version: $(COMPILER_C)
	python3 -m unittest -v tests.test_compiler_version

test-release-version: $(COMPILER_C)
	@$(TIMEOUT_CMD) python3 -m unittest tests.test_release_version tests.test_generate_root_package_json
	@bash tests/test_release_workflow.sh


release:
	@echo "Creating patch release..."
	@$(RELEASE_TIMEOUT_CMD) ./scripts/release.sh patch

release-minor:
	@echo "Creating minor release..."
	@$(RELEASE_TIMEOUT_CMD) ./scripts/release.sh minor

release-major:
	@echo "Creating major release..."
	@$(RELEASE_TIMEOUT_CMD) ./scripts/release.sh major

.PHONY: test-callee-snapshots
test-callee-snapshots: $(INTERPRETER) nano_virt
	@python3 -m unittest tests.test_callee_snapshots
.PHONY: test-native-call-argument-order
test-native-call-argument-order: $(COMPILER_C) $(INTERPRETER) nano_virt nano_vm
	@python3 -m unittest tests.test_native_call_argument_order

.PHONY: test-inline-union-match
test-inline-union-match: $(COMPILER_C) $(INTERPRETER) nano_virt
	@python3 -m unittest tests.test_inline_union_match

test-units: test-nanoisa-emit-driver
.PHONY: test-nanoisa-emit-driver
test-nanoisa-emit-driver: nanoisa_emit nano_vm nvm2c nanoisa_dump
	@python3 -m unittest tests.test_nanoisa_emit_driver

.PHONY: test-nanoisa-shadow-isolation
test-units: test-nanoisa-shadow-isolation
test-nanoisa-shadow-isolation: $(COMPILER_C)
	@python3 -m unittest tests.test_nanoisa_shadow_isolation

.PHONY: test-parameter-nominal-metadata
test-units: test-parameter-nominal-metadata
test-parameter-nominal-metadata: $(COMPILER_C)
	@python3 -m unittest tests.test_parameter_nominal_metadata

.PHONY: test-map-constructor-diagnostics
test-units: test-map-constructor-diagnostics
test-map-constructor-diagnostics: $(COMPILER_C) nano_virt
	@python3 -m unittest tests.test_map_constructor_diagnostics



test-units: test-canonical-nvm-output
.PHONY: test-canonical-nvm-output
test-canonical-nvm-output: bootstrap3 nano_vm nvm2c nvm2c-runtime
	@python3 -m unittest tests.test_canonical_nvm_output

.PHONY: test-affine-generic-identity
test-affine-generic-identity: bootstrap
	@python3 -m unittest tests.test_affine_generic_identity

.PHONY: test-passive-metadata
test-units: test-passive-metadata
test-passive-metadata: $(NANOISA_OBJECTS) $(NANOISA_UTF8) nano_vm nvm2c nanoisa_dump
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_passive tests/nanoisa/test_passive.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS)
	$(CC) $(CFLAGS) -DPASSIVE_CFG_ALLOCATION_TEST -I$(NANOISA_DIR) -o obj/test_passive_cfg_alloc tests/nanoisa/test_passive.c $(filter-out $(OBJ_DIR)/nanoisa/passive.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8) $(LDFLAGS)
	@obj/test_passive_cfg_alloc
	@python3 -m unittest tests.test_passive_metadata tests.test_passive_inputs tests.test_passive_directives tests.test_passive_calls tests.test_passive_internal_cfg

.PHONY: test-global-initializer-context
test-units: test-global-initializer-context
test-global-initializer-context: $(COMPILER_C) nano_virt
	python3 tests/test_global_initializer_context.py

.PHONY: test-selfhost-enum-metadata
test-units: test-selfhost-enum-metadata
test-selfhost-enum-metadata: bootstrap3
	python3 tests/test_selfhost_enum_metadata.py
.PHONY: test-purity-contract
test-purity-contract: bootstrap
	python3 scripts/gen_purity_intrinsics.py --check
	python3 tests/test_purity_contract.py

test-units: test-purity-contract

.PHONY: test-cseed-nested-array-literals
test-units: test-cseed-nested-array-literals
test-cseed-nested-array-literals: $(COMPILER_C) nano_virt nano_vm
	@python3 -m unittest tests.test_cseed_nested_array_literals

.PHONY: test-union-payload-metadata
test-union-payload-metadata: bootstrap test-module-metadata
	python3 -m unittest tests.test_union_payload_metadata
.PHONY: test-record-array-projection
test-units: test-record-array-projection
test-record-array-projection: $(COMPILER_C) nano_virt nano_vm
	python3 tests/test_record_array_projection.py
.PHONY: test-selfhost-array-field-setter
test-units: test-selfhost-array-field-setter
test-selfhost-array-field-setter: bootstrap3
	python3 tests/test_selfhost_array_field_setter.py

.PHONY: test-selfhost-generic-functions
test-selfhost-generic-functions: $(COMPILER_C) nano_vm $(BIN_DIR)/nanoisa nvm2c $(BIN_DIR)/nano_aot_runtime.o
	python3 -m unittest tests.test_selfhost_generic_functions tests.test_generic_specialization_budget

.PHONY: test-cseed-generic-functions
test-units: test-cseed-generic-functions
test-cseed-generic-functions: nano_virt nano_vm nvm2c $(BIN_DIR)/nano_aot_runtime.o
	python3 tests/test_cseed_generic_functions.py

.PHONY: test-cseed-record-array-literals
test-units: test-cseed-record-array-literals
test-cseed-record-array-literals: $(COMPILER_C) nano_virt nano_vm
	python3 -m unittest tests.test_cseed_record_array_literals tests.test_native_record_names

.PHONY: test-union-resource-collections
test-union-resource-collections: bootstrap test-resource-classification
	python3 -m unittest tests.test_union_resource_collections
.PHONY: test-nominal-record-array-contracts
test-units: test-nominal-record-array-contracts
test-nominal-record-array-contracts: $(COMPILER_C) nano_virt nano_vm
	python3 tests/test_nominal_record_array_contracts.py

test-units: test-array-new-evaluation
.PHONY: test-array-new-evaluation
test-array-new-evaluation: $(COMPILER_C) $(INTERPRETER)
	@python3 -m unittest tests.test_array_new_evaluation
.PHONY: test-concrete-union-array-contracts
test-units: test-concrete-union-array-contracts
test-concrete-union-array-contracts: $(COMPILER_C) nano_virt
	python3 tests/test_concrete_union_array_contracts.py

.PHONY: test-selected-variant-patterns
test-selected-variant-patterns: bootstrap
	python3 -m unittest -v tests.test_selected_variant_patterns
.PHONY: test-union-literal-context
test-units: test-union-literal-context
test-union-literal-context: bootstrap
	python3 -m unittest tests.test_union_literal_context

.PHONY: test-selected-variant-ownership
test-units: test-selected-variant-ownership
test-selected-variant-ownership: bootstrap
	python3 -m unittest -v tests.test_selected_variant_patterns tests.test_selected_variant_ownership
.PHONY: test-native-nominal-order
test-units: test-native-nominal-order
test-native-nominal-order: bootstrap
	@python3 -m unittest -v tests.test_native_nominal_order

test-units: test-module-builder-self-capture
.PHONY: test-module-builder-self-capture
test-module-builder-self-capture: $(OBJ_DIR)/test_module_generation_probe
	@python3 -m unittest tests.test_module_builder_self_capture

.PHONY: test-instantiated-ownership
test-units: test-instantiated-ownership
test-instantiated-ownership: bootstrap
	python3 -m unittest -v tests.test_instantiated_ownership
.PHONY: test-native-module-linking
test-units: test-native-module-linking
test-native-module-linking: bootstrap3
	@python3 -m unittest tests.test_native_module_linking
.PHONY: test-compiler-artifact-support
test-units: test-compiler-artifact-support
test-compiler-artifact-support: $(COMPILER_C)
	@python3 -m unittest tests.test_compiler_artifact_support

.PHONY: test-native-nested-generics
test-units: test-native-nested-generics
test-native-nested-generics: bootstrap nano_virt
	python3 -m unittest tests.test_native_nested_generics

.PHONY: test-generic-selected-patterns
test-units: test-generic-selected-patterns
test-generic-selected-patterns: bootstrap
	python3 -m unittest -v tests.test_generic_selected_patterns
.PHONY: test-selfhost-generic-contexts
test-selfhost-generic-contexts: bootstrap
	python3 -m unittest -v tests.test_selfhost_generic_contexts

test-units: test-selfhost-generic-contexts

.PHONY: test-generic-selected-ownership
test-units: test-generic-selected-ownership
test-generic-selected-ownership: bootstrap
	python3 -m unittest -v tests.test_generic_selected_ownership
.PHONY: test-builtin-string-operands
test-builtin-string-operands: bootstrap3 nano_virt nano_vm nvm2c nvm2c-runtime
	python3 -m unittest -v tests.test_builtin_string_operands

test-units: test-builtin-string-operands

.PHONY: test-empty-record-array-contexts
test-empty-record-array-contexts: bootstrap3 nano_virt nano_vm nvm2c nanoisa_dump nvm2c-runtime
	python3 -m unittest -v tests.test_empty_record_array_contexts

.PHONY: test-legacy-print-statements
test-legacy-print-statements: bootstrap3 nano_virt nano_vm nvm2c nvm2c-runtime
	python3 -m unittest -v tests.test_legacy_print_statements

.PHONY: test-scalar-map-aot
test-scalar-map-aot: nano_vm nvm2c nanoisa_dump $(BIN_DIR)/nanoisa
	python3 -m unittest -v tests.test_scalar_map_aot

test-units: test-scalar-map-aot

.PHONY: test-late-map-key-storage
test-late-map-key-storage: nano_vm nvm2c
	python3 -m unittest -v tests.test_late_map_key_storage

test-units: test-late-map-key-storage

.PHONY: test-native-absent-map-keys
test-native-absent-map-keys: nano_vm nvm2c bin/nanoisa
	python3 -m unittest -v tests.test_native_absent_map_keys

test-units: test-native-absent-map-keys

.PHONY: test-source-array-bounds test-source-array-bounds-all-producers
test-source-array-bounds: $(COMPILER_C) nano_virt nano_vm nvm2c $(BIN_DIR)/nanoisa
	python3 -m unittest -v tests.test_source_array_bounds

test-source-array-bounds-all-producers: bootstrap3 nanoisa_emit nano_virt nano_vm nvm2c $(BIN_DIR)/nanoisa
	NANO_SOURCE_BOUNDS_PRODUCERS=nano_virt,nanoisa_emit,nanoc_stage1,nanoc_stage2 python3 -m unittest -v tests.test_source_array_bounds

test-units: test-source-array-bounds

.PHONY: test-map-scalar-runtime
test-map-scalar-runtime:
	python3 -m unittest -v tests.test_map_scalar_runtime

test-units: test-map-scalar-runtime

.PHONY: test-map-constructor-contexts
test-map-constructor-contexts: bootstrap nano_virt nano_vm nvm2c nvm2c-runtime
	python3 -m unittest tests.test_map_constructor_contexts

test-units: test-map-constructor-contexts

.PHONY: test-match-aggregate-results
test-units: test-match-aggregate-results
test-match-aggregate-results: bootstrap
	python3 -m unittest -v tests.test_match_aggregate_results
.PHONY: test-map-type-boundaries
test-map-type-boundaries: $(COMPILER_C) nano_virt
	@python3 tests/test_map_type_boundaries.py

test-units: test-map-type-boundaries

.PHONY: test-map-field-operations
test-map-field-operations: $(COMPILER_C) nano_virt nano_vm nanoisa_dump nvm2c
	@python3 tests/test_map_field_operations.py

test-units: test-map-field-operations

.PHONY: test-global-resource-boundary
test-units: test-global-resource-boundary
test-global-resource-boundary: bootstrap
	python3 -m unittest -v tests.test_global_resource_boundary

.PHONY: test-resource-generic-records
test-units: test-resource-generic-records
test-quick: test-resource-generic-records
test-resource-generic-records: $(COMPILER_C)
	python3 -m unittest -v tests.test_resource_generic_records

.PHONY: test-native-generic-record-fields
test-units: test-native-generic-record-fields
test-native-generic-record-fields: bootstrap
	@python3 -m unittest tests.test_native_generic_record_fields
# I keep this full compiler-source acceptance gate explicit: it takes minutes.
.PHONY: test-vm-bytecode-bootstrap
test-vm-bytecode-bootstrap: nano_virt nano_vm nanoisa_dump
	python3 -m unittest -v tests.test_vm_bytecode_bootstrap

.PHONY: test-generic-function-values
test-generic-function-values: bootstrap
	python3 -m unittest -v tests.test_generic_function_values
test-selfhost-generic-contexts: test-generic-function-values

.PHONY: test-resource-callback-boundary
test-units: test-resource-callback-boundary
test-resource-callback-boundary: bootstrap
	python3 -m unittest tests.test_resource_callback_boundary

.PHONY: test-vm-shadow-supervision
test-vm-shadow-supervision: nano_vm nanoisa_dump
	python3 -m unittest tests.test_vm_shadow_supervision tests.test_shadow_runner
test-units: test-vm-shadow-supervision

.PHONY: test-native-returned-maps
test-units: test-native-returned-maps
test-native-returned-maps: $(COMPILER_C) nano_virt nano_vm
	python3 -m unittest tests.test_native_returned_maps

.PHONY: test-borrow-annotations
test-units: test-borrow-annotations
test-borrow-annotations: bootstrap
	python3 tests/test_borrow_annotations.py

.PHONY: test-shared-borrows
test-units: test-shared-borrows
test-shared-borrows: bootstrap nano_virt
	python3 tests/test_shared_borrows.py
.PHONY: test-selfhost-range-bounds
test-selfhost-range-bounds: bootstrap
	python3 -m unittest -v tests.test_selfhost_range_bounds
test-units: test-selfhost-range-bounds

.PHONY: test-selfhost-native-u8
test-selfhost-native-u8: bootstrap
	python3 -m unittest -v tests.test_selfhost_native_u8
test-units: test-selfhost-native-u8

.PHONY: test-exclusive-borrows
test-units: test-exclusive-borrows
test-exclusive-borrows: bootstrap nano_virt
	python3 tests/test_exclusive_borrows.py
.PHONY: test-native-floats
test-native-floats: nvm2c nanoisa_dump nano_vm
	@python3 -m unittest -v tests.test_native_floats

test-units: test-native-floats

.PHONY: test-native-float-records
test-native-float-records: nanoisa_emit nano_virt nano_vm nvm2c nanoisa_dump
	@python3 -m unittest -v tests.test_native_float_records

test-units: test-native-float-records

.PHONY: test-native-jump-true
test-native-jump-true: nvm2c nanoisa_dump nano_vm
	@python3 -m unittest -v tests.test_native_jump_true

test-units: test-native-jump-true

.PHONY: test-selfhost-float-values
test-selfhost-float-values: bootstrap
	python3 -m unittest -v tests.test_selfhost_float_values
test-units: test-selfhost-float-values

.PHONY: test-nested-borrows
test-units: test-nested-borrows
test-nested-borrows: bootstrap nano_virt
	python3 -m unittest -v tests.test_nested_borrows
.PHONY: test-nanoisa-introspection
test-nanoisa-introspection: bootstrap3 nano_virt nano_vm nvm2c nvm2c-runtime
	@for compiler in $(BIN_DIR)/nano_virt $(BIN_DIR)/nanoc_stage1 $(BIN_DIR)/nanoc_stage2; do \
		NANOLANG_INTROSPECTION_COMPILER=$$compiler python3 -m unittest -v tests.test_nanoisa_introspection || exit $$?; \
	done
test-units: test-nanoisa-introspection

.PHONY: test-canonical-vm-shadows
test-canonical-vm-shadows: bootstrap nano_vm
	python3 -m unittest tests.test_canonical_vm_shadows
test-units: test-canonical-vm-shadows

.PHONY: test-bootstrap-native-guard
test-bootstrap-native-guard:
	python3 -m unittest -v tests.test_bootstrap_native_guard
test-units: test-bootstrap-native-guard

.PHONY: test-reference-places
test-units: test-reference-places
test-reference-places:
	@mkdir -p obj
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_reference_places tests/nanoisa/test_reference_places.c $(NANOISA_DIR)/reference_places.c $(LDFLAGS)
	./obj/test_reference_places

.PHONY: test-shadow-identifiers
test-units: test-shadow-identifiers
test-shadow-identifiers: $(NANOVIRT_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) nanoisa_dump nano_vm
	$(CC) $(CFLAGS) -o obj/borrow_shadow_names tests/nanovirt/borrow_shadow_names.c $(NANOVIRT_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	python3 -m unittest -v tests.test_shadow_identifiers

.PHONY: test-managed-record-plan
test-units: test-managed-record-plan
test-managed-record-plan: nvm2wasm nanoisa_dump nano_vm
	NRP_LINK_OBJECTS="$(filter-out $(OBJ_DIR)/nanoisa/retained_layouts.o $(OBJ_DIR)/nanoisa/nvm_v2_layouts.o $(OBJ_DIR)/nanoisa/nvm_v2_cursor.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8)" python3 -m unittest -v tests.test_managed_record_plan

.PHONY: test-retained-layouts
test-units: test-retained-layouts
test-retained-layouts: $(NANOISA_OBJECTS) $(NANOISA_UTF8) nano_vm nvm2c
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_retained_layouts tests/nanoisa/test_retained_layouts.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS)
	python3 -m unittest tests.test_retained_layouts

.PHONY: test-calculator-host-abi
test-calculator-host-abi: nanoisa_emit nano_virt nano_vm nvm2c nanoisa_dump nvm2c-runtime
	python3 -m unittest -v tests.test_calculator_host_abi
test-units: test-calculator-host-abi
.PHONY: test-named-scalar-callbacks
test-units: test-named-scalar-callbacks
test-named-scalar-callbacks: bootstrap $(INTERPRETER) nano_virt nano_vm nanoisa_dump nvm2c
	python3 -m unittest -v tests.test_named_scalar_callbacks

.PHONY: test-ordinary-record-producers
test-units: test-ordinary-record-producers
test-ordinary-record-producers: bootstrap nano_virt nano_vm nanoisa_dump nvm2wasm nvm2c
	$(CC) $(CFLAGS) -o obj/borrow_shadow_names tests/nanovirt/borrow_shadow_names.c $(NANOVIRT_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	python3 -m unittest -v tests.test_ordinary_record_producers

.PHONY: test-ordinary-record-authority
test-units: test-ordinary-record-authority
test-ordinary-record-authority: require-test-wasmtime nvm2wasm nanoisa_dump nano_vm nvm2c
	NOA_LINK_OBJECTS="$(filter-out $(OBJ_DIR)/nanoisa/ownership_contracts.o $(OBJ_DIR)/nanoisa/nvm_v2_layouts.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8)" python3 -m unittest -v tests.test_ordinary_record_authority

.PHONY: test-ownership-contracts
test-units: test-ownership-contracts
test-ownership-contracts: $(NANOISA_OBJECTS) $(NANOISA_UTF8) nano_vm nvm2c
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_ownership_contracts tests/nanoisa/test_ownership_contracts.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS)
	python3 -m unittest tests.test_ownership_contracts

.PHONY: test-nanoisa-host-closure
test-units: test-nanoisa-host-closure
test-nanoisa-host-closure: $(COMPILER_C)
	python3 -m unittest tests.test_nanoisa_host_closure

.PHONY: test-passive-par-frontends
test-units: test-passive-par-frontends
test-passive-par-frontends: bootstrap nanoisa_emit
	python3 -m unittest tests.test_passive_par_frontends

.PHONY: test-nanoisa-local-inference
test-units: test-nanoisa-local-inference
test-nanoisa-local-inference: bootstrap nano_vm nvm2c
	python3 -m unittest tests.test_nanoisa_local_inference

.PHONY: test-passive-flow-frontends
test-units: test-passive-flow-frontends
test-passive-flow-frontends: bootstrap nanoisa_emit nano_virt nano_vm nanoisa_dump
	python3 -m unittest tests.test_passive_flow_frontends
.PHONY: test-affine-state
test-units: test-affine-state
test-affine-state: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_affine_state tests/nanoisa/test_affine_state.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS)
	./obj/test_affine_state
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -Dmalloc=affine_test_malloc -Dcalloc=affine_test_calloc -c src/nanoisa/affine_state.c -o obj/test_affine_state_alloc.o
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -DAFFINE_ALLOCATION_TEST -o obj/test_affine_state_alloc tests/nanoisa/test_affine_state.c obj/test_affine_state_alloc.o $(filter-out obj/nanoisa/affine_state.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8) $(LDFLAGS)
	./obj/test_affine_state_alloc

.PHONY: test-affine-global-flow
test-affine-global-flow:
	@mkdir -p $(OBJ_DIR)
	$(CC) $(CFLAGS) -Isrc/nanoisa tests/nanoisa/test_affine_global_flow.c -o $(OBJ_DIR)/test_affine_global_flow
	$(OBJ_DIR)/test_affine_global_flow

.PHONY: test-affine-bytecode
test-units: test-affine-bytecode
test-affine-bytecode: test-affine-global-flow $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_affine_bytecode tests/nanoisa/test_affine_bytecode.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS)
	./obj/test_affine_bytecode
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -Dmalloc=affine_bytecode_test_malloc -Dcalloc=affine_bytecode_test_calloc -Drealloc=affine_bytecode_test_realloc -DNVM_AFFINE_TEST_VISIT_LIMIT=affine_bytecode_test_visit_limit -DNVM_AFFINE_EFFECT_TEST_LIMIT=affine_effect_global_test_limit -c src/nanoisa/affine_bytecode.c -o obj/test_affine_bytecode_alloc.o
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -DAFFINE_BYTECODE_ALLOCATION_TEST -o obj/test_affine_bytecode_alloc tests/nanoisa/test_affine_bytecode.c obj/test_affine_bytecode_alloc.o $(filter-out obj/nanoisa/affine_bytecode.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8) $(LDFLAGS)
	./obj/test_affine_bytecode_alloc

# I inject execution allocations separately from admission and module loading.
.PHONY: test-affine-effect-runtime
test-units: test-affine-effect-runtime
test-affine-effect-runtime: test-affine-bytecode $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) nano_vm nvm2c
	$(CC) $(CFLAGS) -Dmalloc=effect_vm_malloc -Dcalloc=effect_vm_calloc -Drealloc=effect_vm_realloc -c src/nanovm/vm.c -o obj/test_affine_effect_vm_alloc.o
	$(CC) $(CFLAGS) -Dmalloc=effect_vm_malloc -Dcalloc=effect_vm_calloc -Drealloc=effect_vm_realloc -c src/nanovm/heap.c -o obj/test_affine_effect_heap_alloc.o
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_affine_effect_vm tests/nanoisa/test_affine_effect_vm.c obj/test_affine_effect_vm_alloc.o obj/test_affine_effect_heap_alloc.o $(filter-out obj/nanovm/vm.o obj/nanovm/heap.o,$(NANOVM_OBJECTS)) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	python3 -m unittest -v tests.test_affine_effect_runtime

.PHONY: test-affine-scalar-union-runtime
test-units: test-affine-scalar-union-runtime
test-affine-scalar-union-runtime: test-affine-bytecode nano_vm nvm2c
	python3 -m unittest -v tests.test_affine_scalar_union_runtime

.PHONY: test-affine-scalar-union-source
test-units: test-affine-scalar-union-source
test-affine-scalar-union-source: bootstrap nanoisa_emit nano_virt nano_vm nvm2c nanoisa_dump
	python3 -m unittest -v tests.test_affine_scalar_union_source

.PHONY: test-legacy-float-conversion
test-legacy-float-conversion: bootstrap $(INTERPRETER)
	@python3 -m unittest tests.test_legacy_float_conversion

test-units: test-legacy-float-conversion
.PHONY: test-owned-transfers
test-units: test-owned-transfers
test-owned-transfers: $(NANOISA_OBJECTS) $(NANOISA_UTF8) nano_vm nvm2c
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_owned_transfers tests/nanoisa/test_owned_transfers.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS)
	./obj/test_owned_transfers
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -Dmalloc=affine_bytecode_test_malloc -Dcalloc=affine_bytecode_test_calloc -Drealloc=affine_bytecode_test_realloc -c src/nanoisa/affine_bytecode.c -o obj/test_owned_transfer_alloc.o
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -DOWN_TRANSFER_ALLOCATION_TEST -o obj/test_owned_transfer_alloc tests/nanoisa/test_owned_transfers.c obj/test_owned_transfer_alloc.o $(filter-out obj/nanoisa/affine_bytecode.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8) $(LDFLAGS)
	./obj/test_owned_transfer_alloc
	python3 -m unittest tests.test_owned_transfers

# I translate verified modules; this is independent of the AST compiler paths.
$(OBJ_DIR)/nanoisa/nvm2llvm.o: $(NANOISA_DIR)/nvm2llvm.h $(NANOISA_DIR)/verifier.h $(NANOISA_DIR)/nvm2llvm_managed.inc managed-runtime-package
$(OBJ_DIR)/nanoisa/nvm2llvm.o: CFLAGS += -I$(OBJ_DIR)/nanoisa
$(OBJ_DIR)/nanoisa/nvm2llvm_main.o: $(NANOISA_DIR)/nvm2llvm_main.c $(NANOISA_DIR)/nvm2llvm.h $(NANOISA_MODULE_DIR)/nanoisa.h | $(OBJ_DIR)/nanoisa
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -I$(NANOISA_MODULE_DIR) -c $< -o $@

.PHONY: nvm2llvm test-nvm2llvm
nvm2llvm: $(OBJ_DIR)/nanoisa/nvm2llvm.o $(OBJ_DIR)/nanoisa/nvm2llvm_main.o $(NANOISA_OBJECTS) $(NANOISA_UTF8) | $(BIN_DIR)
	$(CC) $(CFLAGS) -o $(BIN_DIR)/nvm2llvm $(OBJ_DIR)/nanoisa/nvm2llvm.o $(OBJ_DIR)/nanoisa/nvm2llvm_main.o $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS)

test-nvm2llvm: nvm2llvm nanoisa_dump nano_vm nvm2c
	python3 -m unittest -v tests.test_nvm2llvm tests.test_nvm2llvm_floats

.PHONY: test-managed-array-eligibility
test-units: test-managed-array-eligibility
test-managed-array-eligibility: nvm2llvm nvm2wasm nanoisa_dump nano_vm
	NMA_LINK_OBJECTS="$(filter-out $(OBJ_DIR)/nanoisa/managed_array_shapes.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8)" python3 -m unittest -v tests.test_managed_array_shapes tests.test_managed_graph_origins

.PHONY: test-managed-record-eligibility
test-units: test-managed-record-eligibility
test-managed-record-eligibility: require-test-wasmtime nvm2llvm nvm2wasm nanoisa_dump nano_vm
	NMA_LINK_OBJECTS="$(filter-out $(OBJ_DIR)/nanoisa/managed_array_shapes.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8)" python3 -m unittest -v tests.test_managed_record_shapes

$(OBJ_DIR)/nanoisa/managed_array_shapes.o: $(NANOISA_DIR)/managed_array_shapes.h $(NANOISA_DIR)/managed_record_shapes.h $(NANOISA_DIR)/managed_record_plan.h $(NANOISA_DIR)/ownership_contracts.h
$(OBJ_DIR)/nanoisa/managed_array_shapes.o: $(NANOISA_DIR)/managed_record_array_execution.h $(NANOISA_DIR)/managed_record_array_execution.inc $(NANOISA_DIR)/record_array_snapshot_private.h
$(OBJ_DIR)/nanovm/vm.o: $(NANOVM_DIR)/record_array_runtime_private.h $(NANOVM_DIR)/record_array_vm_prepare.inc $(NANOVM_DIR)/record_array_vm_run.inc $(NANOVM_DIR)/record_map_runtime_private.h $(NANOVM_DIR)/record_map_vm_prepare.inc $(NANOVM_DIR)/record_map_vm_context.inc $(NANOVM_DIR)/record_map_vm_run.inc $(NANOVM_DIR)/record_map_vm_observe.inc $(NANOVM_DIR)/record_map_heap_private.h
$(OBJ_DIR)/nanoisa/managed_array_shapes.o: $(NANOISA_DIR)/managed_record_array_origins.h $(NANOISA_DIR)/record_array_origins.inc $(NANOISA_DIR)/record_array_structure_private.h
$(OBJ_DIR)/nanoisa/verifier.o: $(NANOISA_DIR)/record_array_structure_private.h $(NANOISA_DIR)/record_array_structure.inc
$(OBJ_DIR)/nanoisa/verifier_types.o: $(NANOISA_DIR)/record_array_structure_private.h

.PHONY: test-verifier-profiles
test-units: test-verifier-profiles
test-verifier-profiles: nvm2llvm nvm2wasm nanoisa_dump
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_verifier_profiles tests/nanoisa/test_verifier_profiles.c $(OBJ_DIR)/nanoisa/nvm2llvm.o $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS)
	python3 -m unittest -v tests.test_verifier_profiles

.PHONY: test-llvm-managed-records
test-llvm-managed-records: nvm2llvm nvm2wasm nanoisa_dump nano_vm
	$(CC) $(CFLAGS) -o obj/managed_record_reentry tests/nanoisa/managed_record_reentry.c $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	NMA_LINK_OBJECTS="$(filter-out $(OBJ_DIR)/nanoisa/managed_array_shapes.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8)" python3 -m unittest -v tests.test_llvm_managed_records

.PHONY: test-llvm-managed-forward-records
test-llvm-managed-forward-records: test-llvm-managed-records test-managed-record-plan test-ordinary-record-authority
	python3 -m unittest -v tests.test_llvm_managed_forward_records

.PHONY: test-llvm-generic-numeric
test-llvm-generic-numeric: nvm2llvm nvm2wasm nanoisa_dump nano_vm
	$(CC) $(CFLAGS) -o obj/generic_numeric_bits tests/nanoisa/generic_numeric_bits.c $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	python3 -m unittest -v tests.test_llvm_generic_numeric

.PHONY: test-llvm-enum-scalars
test-llvm-enum-scalars: nvm2llvm nvm2wasm nanoisa_dump nano_vm nvm2c
	python3 -m unittest -v tests.test_llvm_enum_scalars

.PHONY: test-llvm-scalar-globals
test-llvm-scalar-globals: nvm2llvm nvm2wasm nanoisa_dump nano_vm
	$(CC) $(CFLAGS) -o obj/scalar_global_lifetime tests/nanoisa/scalar_global_lifetime.c $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	python3 -m unittest -v tests.test_llvm_scalar_globals

.PHONY: test-llvm-literal-strings
test-llvm-literal-strings: test-llvm-scalar-globals
	$(CC) $(CFLAGS) -o obj/literal_string_aliases tests/nanoisa/literal_string_aliases.c $(OBJ_DIR)/nanoisa/nvm2llvm.o $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	python3 -m unittest -v tests.test_llvm_literal_strings

# I rebuild this non-admitting prototype package on each request, so changed
# compiler selections/flags cannot silently reuse a prior target's IR.
NMS_RUNTIME_CLANG ?= clang
NMS_RUNTIME_OPT ?= opt
.PHONY: managed-runtime-package test-managed-runtime-package
managed-runtime-package: $(NANOISA_DIR)/binary64_parse.h scripts/embed_managed_runtime.py $(NANOISA_DIR)/managed_module.c $(NANOISA_DIR)/managed_strings.c $(NANOISA_DIR)/managed_strings.h
	python3 scripts/embed_managed_runtime.py --clang "$(NMS_RUNTIME_CLANG)" --opt "$(NMS_RUNTIME_OPT)" --header $(OBJ_DIR)/nanoisa/managed_runtime_ir.h --manifest $(OBJ_DIR)/nanoisa/managed_runtime_ir.json

.PHONY: test-managed-record-adapters
test-managed-record-adapters:
	python3 -m unittest -v tests.test_managed_record_adapters

test-managed-runtime-package: check-binary64-parser managed-runtime-package
	python3 -m unittest -v tests.test_managed_runtime_package

$(OBJ_DIR)/binary64_parser_vm: tests/nanoisa/binary64_parser_vm.c $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -o $@ $< $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)

.PHONY: test-legacy-binary64-eval
test-legacy-binary64-eval: stage1 $(OBJ_DIR)/test_interpreter_ffi_native.so $(OBJ_DIR)/eval_io_faults.o $(OBJ_DIR)/eval_clock_test.o
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_legacy_binary64_eval tests/test_legacy_binary64_eval.c $(filter-out $(OBJ_DIR)/eval.o $(OBJ_DIR)/eval/eval_io.o,$(COMMON_OBJECTS)) $(OBJ_DIR)/eval_clock_test.o $(OBJ_DIR)/eval_io_faults.o $(RUNTIME_OBJECTS) $(LDFLAGS)
	./$(OBJ_DIR)/test_legacy_binary64_eval

.PHONY: test-legacy-binary64-parse
test-units: test-legacy-binary64-parse
test-legacy-binary64-parse: bootstrap check-binary64-parser test-legacy-binary64-eval
	python3 -m unittest -v tests.test_legacy_binary64_parse

.PHONY: test-llvm-managed-strings
test-llvm-managed-strings: $(OBJ_DIR)/binary64_parser_vm nvm2c test-managed-runtime-package test-managed-string-core nvm2wasm nanoisa_dump nano_vm
	python3 -m unittest -v tests.test_llvm_managed_strings tests.test_llvm_managed_decimal tests.test_llvm_managed_format tests.test_managed_binary64_format tests.test_managed_binary64_parse tests.test_llvm_managed_predicates tests.test_llvm_managed_trim tests.test_llvm_managed_character tests.test_llvm_managed_case tests.test_llvm_managed_primitive_format tests.test_llvm_managed_replace tests.test_llvm_managed_split tests.test_llvm_managed_mutable_arrays tests.test_llvm_managed_array_copies tests.test_llvm_managed_graphs

.PHONY: test-managed-record-core
test-managed-record-core:
	python3 -m unittest -v tests.test_managed_records
test-managed-string-core: test-managed-record-core

.PHONY: test-managed-array-graph-core
test-managed-array-graph-core: nvm2wasm nanoisa_dump nano_vm
	python3 -m unittest -v tests.test_managed_array_graphs tests.test_managed_graph_safepoints

.PHONY: test-managed-array-copy-runtime
test-managed-array-copy-runtime:
	python3 -m unittest -v tests.test_managed_array_copy_runtime

.PHONY: test-managed-mutable-runtime
test-managed-mutable-runtime:
	python3 -m unittest -v tests.test_managed_mutable_runtime

.PHONY: test-managed-string-array-core
test-managed-string-array-core: test-managed-array-graph-core test-managed-mutable-runtime test-managed-array-copy-runtime
	python3 -m unittest -v tests.test_managed_string_arrays tests.test_managed_packed_scalars

.PHONY: test-managed-string-core
test-managed-string-core: test-managed-string-array-core
	python3 -m unittest -v tests.test_managed_string_core

.PHONY: nvm2wasm test-nvm2wasm
nvm2wasm: nvm2llvm | bin
	cp scripts/nvm2wasm.py bin/nvm2wasm
	chmod +x bin/nvm2wasm

test-nvm2wasm: test-llvm-managed-strings test-managed-string-core test-llvm-enum-scalars test-llvm-literal-strings test-llvm-generic-numeric nvm2wasm nanoisa_dump nano_vm nvm2c
	python3 -m unittest -v tests.test_nvm2wasm tests.test_scalar_truthiness tests.test_llvm_implicit_returns tests.test_scalar_u8 tests.test_u8_string_conversion tests.test_generic_scalar_comparisons
.PHONY: test-owned-runtime
test-units: test-owned-runtime
test-owned-runtime: $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) nano_vm nvm2c
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_owned_runtime tests/nanoisa/test_owned_runtime.c $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	$(CC) $(CFLAGS) -Dmalloc=owned_heap_malloc -Dcalloc=owned_heap_calloc -Drealloc=owned_heap_realloc -c src/nanovm/heap.c -o obj/test_owned_heap_alloc.o
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_owned_runtime_alloc tests/nanoisa/test_owned_runtime_alloc.c obj/test_owned_heap_alloc.o $(filter-out obj/nanovm/heap.o,$(NANOVM_OBJECTS)) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	./obj/test_owned_runtime_alloc
	python3 -m unittest tests.test_owned_runtime

.PHONY: test-same-frame-references
test-units: test-same-frame-references
test-same-frame-references: $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) nano_vm nvm2c
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_same_frame_references tests/nanoisa/test_same_frame_references.c $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	$(CC) $(CFLAGS) -Dmalloc=owned_heap_malloc -Dcalloc=owned_heap_calloc -Drealloc=owned_heap_realloc -c src/nanovm/heap.c -o obj/test_reference_heap_alloc.o
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_same_frame_references_alloc tests/nanoisa/test_same_frame_references_alloc.c obj/test_reference_heap_alloc.o $(filter-out obj/nanovm/heap.o,$(NANOVM_OBJECTS)) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	./obj/test_same_frame_references_alloc
	python3 -m unittest tests.test_same_frame_references
.PHONY: test-implicit-returns
test-units: test-implicit-returns
test-implicit-returns: nano_vm nvm2c nanoisa_dump
	python3 -m unittest -v tests.test_implicit_returns

.PHONY: test-nested-references
test-units: test-nested-references
test-nested-references: $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) nano_vm nvm2c
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_nested_references tests/nanoisa/test_nested_references.c $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	$(CC) $(CFLAGS) -Dmalloc=owned_heap_malloc -Dcalloc=owned_heap_calloc -Drealloc=owned_heap_realloc -c src/nanovm/heap.c -o obj/test_nested_reference_heap_alloc.o
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_nested_references_alloc tests/nanoisa/test_nested_references_alloc.c obj/test_nested_reference_heap_alloc.o $(filter-out obj/nanovm/heap.o,$(NANOVM_OBJECTS)) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	./obj/test_nested_references_alloc
	python3 -m unittest tests.test_nested_references
.PHONY: test-u8-strings
test-units: test-u8-strings
test-u8-strings: nano_vm nvm2c nanoisa_dump
	python3 -m unittest -v tests.test_u8_string_conversion.U8Strings.test_all_unsigned_decimal_values_and_tags tests.test_u8_string_conversion.U8Strings.test_returned_alias_survives_conversion_churn

.PHONY: test-caller-reference-analysis
test-units: test-caller-reference-analysis
test-caller-reference-analysis: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_caller_reference_analysis tests/nanoisa/test_caller_reference_analysis.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS)
	./obj/test_caller_reference_analysis

.PHONY: test-caller-references
test-units: test-caller-references
test-caller-references: $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) nano_vm nvm2c
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_caller_references tests/nanoisa/test_caller_references.c $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	$(CC) $(CFLAGS) -Dmalloc=owned_heap_malloc -Dcalloc=owned_heap_calloc -Drealloc=owned_heap_realloc -c src/nanovm/heap.c -o obj/test_caller_reference_heap_alloc.o
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_caller_references_alloc tests/nanoisa/test_caller_references_alloc.c obj/test_caller_reference_heap_alloc.o $(filter-out obj/nanovm/heap.o,$(NANOVM_OBJECTS)) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	./obj/test_caller_references_alloc
	$(CC) $(CFLAGS) -Dcalloc=caller_state_calloc -Dmalloc=caller_state_malloc -c src/nanoisa/affine_state.c -o obj/test_caller_state_alloc.o
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_caller_reference_state_alloc tests/nanoisa/test_caller_reference_state_alloc.c $(NANOVM_OBJECTS) obj/test_caller_state_alloc.o $(filter-out obj/nanoisa/affine_state.o,$(NANOISA_OBJECTS)) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	./obj/test_caller_reference_state_alloc
	python3 -m unittest tests.test_caller_references
.PHONY: test-cast-string-allocation
test-units: test-cast-string-allocation
test-cast-string-allocation: $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -Dmalloc=cast_heap_malloc -c src/nanovm/heap.c -o obj/test_cast_string_heap.o
	$(CC) $(CFLAGS) -o obj/test_cast_string_alloc tests/nanovm/test_cast_string_alloc.c obj/test_cast_string_heap.o $(filter-out obj/nanovm/heap.o,$(NANOVM_OBJECTS)) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	./obj/test_cast_string_alloc
.PHONY: test-native-scalar-joins
test-native-scalar-joins: nvm2c nano_vm nanoisa_dump
	python3 -m unittest -v tests.test_native_scalar_joins

test-units: test-native-scalar-joins

.PHONY: test-multi-caller-references
test-units: test-multi-caller-references
test-multi-caller-references: $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) nano_vm nvm2c
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_multi_caller_references tests/nanoisa/test_multi_caller_references.c $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	$(CC) $(CFLAGS) -Dmalloc=multi_state_malloc -Dcalloc=multi_state_calloc -c src/nanoisa/affine_state.c -o obj/test_multi_caller_state_alloc.o
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_multi_caller_state_alloc tests/nanoisa/test_multi_caller_state_alloc.c $(NANOVM_OBJECTS) obj/test_multi_caller_state_alloc.o $(filter-out obj/nanoisa/affine_state.o,$(NANOISA_OBJECTS)) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	./obj/test_multi_caller_state_alloc
	$(CC) $(CFLAGS) -Dmalloc=owned_heap_malloc -Dcalloc=owned_heap_calloc -Drealloc=owned_heap_realloc -c src/nanovm/heap.c -o obj/test_multi_caller_heap_alloc.o
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_multi_caller_heap_alloc tests/nanoisa/test_multi_caller_heap_alloc.c obj/test_multi_caller_heap_alloc.o $(filter-out obj/nanovm/heap.o,$(NANOVM_OBJECTS)) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	./obj/test_multi_caller_heap_alloc
	python3 -m unittest tests.test_multi_caller_references
.PHONY: test-artifact-string-release
test-units: test-artifact-string-release
test-artifact-string-release: nanoisa_dump nano_vm nvm2c
	python3 -m unittest -v tests.test_artifact_string_release
.PHONY: test-native-underscore-bindings
test-units: test-native-underscore-bindings
test-native-underscore-bindings: bootstrap $(INTERPRETER) nano_virt nano_vm
	python3 -m unittest -v tests.test_native_underscore_bindings

.PHONY: test-advisory-metadata
test-units: test-advisory-metadata
test-advisory-metadata: $(NANOISA_OBJECTS) $(NANOISA_UTF8) test-nvm-pool-alloc nano_vm nvm2c
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o $(OBJ_DIR)/test_advisory_metadata tests/nanoisa/test_advisory_metadata.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS)
	@$(OBJ_DIR)/test_advisory_metadata
	@python3 -m unittest tests.test_advisory_metadata

test-advisory-metadata: test-advisory-metadata-alloc
.PHONY: test-advisory-metadata-alloc
test-advisory-metadata-alloc: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o $(OBJ_DIR)/test_advisory_metadata_alloc tests/nanoisa/test_advisory_metadata_alloc.c $(filter-out $(OBJ_DIR)/nanoisa/nvm_format.o $(OBJ_DIR)/nanoisa/nvm_v2_convert.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8) $(LDFLAGS)
	@$(OBJ_DIR)/test_advisory_metadata_alloc
.PHONY: test-unreachable-warning
test-unreachable-warning: bootstrap
	python3 -m unittest -v tests.test_unreachable_warning
test-units: test-unreachable-warning

.PHONY: test-underscore-payload
test-underscore-payload: bootstrap bin/nano nano_virt nano_vm
	python3 -m unittest -v tests.test_underscore_payload
test-units: test-underscore-payload
.PHONY: test-source-borrow-emission
test-units: test-source-borrow-emission
test-source-borrow-emission: bootstrap nanoisa_emit nano_virt nano_vm nvm2c nanoisa_dump test-local-binding-metadata
	$(CC) $(CFLAGS) -o obj/borrow_shadow_names tests/nanovirt/borrow_shadow_names.c $(NANOVIRT_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@python3 -m unittest -v tests.test_source_borrow_emission

.PHONY: test-inline-owned-construction
test-units: test-inline-owned-construction
test-inline-owned-construction: bootstrap nanoisa_emit nano_virt nano_vm nvm2c nanoisa_dump test-local-binding-metadata
	$(CC) $(CFLAGS) -o obj/borrow_shadow_names tests/nanovirt/borrow_shadow_names.c $(NANOVIRT_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	python3 -m unittest -v tests.test_inline_owned_construction

.PHONY: test-owned-assertions
test-units: test-owned-assertions
test-owned-assertions: $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) nano_vm nvm2c
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_owned_assertions tests/nanoisa/test_owned_assertions.c $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	python3 -m unittest -v tests.test_owned_assertions

.PHONY: test-local-binding-metadata
test-units: test-local-binding-metadata
test-local-binding-metadata: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o $(OBJ_DIR)/test_local_bindings tests/nanoisa/test_local_bindings.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS)
	@$(OBJ_DIR)/test_local_bindings

.PHONY: test-local-binding-producers
test-units: test-local-binding-producers
test-local-binding-producers: bootstrap test-local-binding-metadata nano_virt nano_vm nvm2c
	python3 -m unittest -v tests.test_local_binding_metadata

.PHONY: test-effect-binding-metadata
test-units: test-effect-binding-metadata
test-effect-binding-metadata: test-local-binding-metadata nano_virt nano_vm nanoisa_dump
	python3 -m unittest -v tests.test_effect_binding_metadata

test-local-binding-metadata: test-local-binding-alloc
.PHONY: test-local-binding-alloc
test-local-binding-alloc: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o $(OBJ_DIR)/test_local_bindings_alloc tests/nanoisa/test_local_bindings_alloc.c $(filter-out $(OBJ_DIR)/nanoisa/nvm_format.o $(OBJ_DIR)/nanoisa/local_bindings.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8) $(LDFLAGS)
	@$(OBJ_DIR)/test_local_bindings_alloc

test-local-binding-metadata: test-local-marker-alloc
.PHONY: test-local-marker-alloc
test-local-marker-alloc: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o $(OBJ_DIR)/test_local_markers_alloc tests/nanoisa/test_local_markers_alloc.c $(filter-out $(OBJ_DIR)/nanoisa/assembler.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8) $(LDFLAGS)
	@$(OBJ_DIR)/test_local_markers_alloc
.PHONY: test-native-referenced-labels
test-native-referenced-labels: nvm2c nanoisa_dump nano_vm
	python3 -m unittest -v tests.test_native_referenced_labels
test-units: test-native-referenced-labels

.PHONY: test-native-scalar-rot3
test-native-scalar-rot3: nvm2c nanoisa_dump nano_vm
	python3 -m unittest -v tests.test_native_scalar_rot3

.PHONY: test-native-total-arithmetic
test-native-total-arithmetic: nvm2c nano_vm nanoisa_dump
	python3 -m unittest -v tests.test_native_total_arithmetic
test-units: test-native-total-arithmetic

.PHONY: test-native-generic-arithmetic
test-native-generic-arithmetic: nvm2c nanoisa_dump nano_vm
	python3 -m unittest -v tests.test_native_generic_arithmetic

test-units: test-native-generic-arithmetic

.PHONY: test-native-invariant-diagnostics
test-native-invariant-diagnostics: nvm2c nanoisa_dump nano_vm
	python3 -m unittest -v tests.test_native_invariant_diagnostics
test-units: test-native-invariant-diagnostics

.PHONY: test-native-tagged-arithmetic
test-native-tagged-arithmetic: nvm2c nanoisa_dump nano_vm
	python3 -m unittest -v tests.test_native_tagged_arithmetic

test-units: test-native-tagged-arithmetic

.PHONY: test-native-numeric-union
test-native-numeric-union: nvm2c nanoisa_dump nano_vm test-nvm2c-shapes
	python3 -m unittest -v tests.test_native_numeric_union

test-units: test-native-numeric-union

.PHONY: test-native-enum-scalars
test-native-enum-scalars: nvm2c nanoisa_dump nano_vm
	python3 -m unittest -v tests.test_native_enum_scalars

test-units: test-native-enum-scalars

.PHONY: test-native-u8-tail-results
test-native-u8-tail-results: nvm2c nanoisa_dump nano_vm
	python3 -m unittest -v tests.test_native_u8_tail_results

test-units: test-native-u8-tail-results

.PHONY: test-native-typed-enum
test-native-typed-enum: nvm2c nanoisa_dump nano_vm
	python3 -m unittest -v tests.test_native_typed_enum

test-units: test-native-typed-enum

.PHONY: test-native-string-equality-guards
test-native-string-equality-guards: nvm2c nanoisa_dump nano_vm
	python3 -m unittest -v tests.test_native_string_equality_guards

test-units: test-native-string-equality-guards

.PHONY: test-native-optional-float-calls
test-native-optional-float-calls: nanoisa_dump nano_vm nvm2c
	python3 -m unittest -v tests.test_native_optional_float_calls
test-units: test-native-optional-float-calls
.PHONY: test-nanoisa-functional-arrays
test-nanoisa-functional-arrays: nanoisa_emit nano_virt nanoisa_dump nano_vm nvm2c
	python3 -m unittest -v tests.test_nanoisa_functional_arrays
test-units: test-nanoisa-functional-arrays

.PHONY: test-native-float-arrays
test-native-float-arrays: nanoisa_emit nano_virt nanoisa_dump nano_vm nvm2c
	python3 -m unittest -v tests.test_native_float_arrays
test-units: test-native-float-arrays

.PHONY: test-native-optional-array-reads
test-native-optional-array-reads: nanoisa_dump nano_vm nvm2c
	python3 -m unittest tests.test_native_optional_array_reads -v
.PHONY: test-constructor-call-context
test-constructor-call-context: bootstrap
	python3 -m unittest -v tests.test_constructor_call_context

test-units: test-constructor-call-context

.PHONY: test-conditional-field-types
test-conditional-field-types: bootstrap nano_virt nano_vm
	python3 -m unittest -v tests.test_conditional_field_types

test-units: test-conditional-field-types

.PHONY: test-debug-text
test-units: test-debug-text
test-debug-text: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o $(OBJ_DIR)/test_debug_text tests/nanoisa/test_debug_text.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS)
	@$(OBJ_DIR)/test_debug_text
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o $(OBJ_DIR)/test_debug_alloc tests/nanoisa/test_debug_alloc.c $(filter-out $(OBJ_DIR)/nanoisa/nvm_format.o $(OBJ_DIR)/nanoisa/nvm_v2_convert.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8) $(LDFLAGS)
	@$(OBJ_DIR)/test_debug_alloc

	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o $(OBJ_DIR)/test_debug_asm_alloc tests/nanoisa/test_debug_asm_alloc.c $(filter-out $(OBJ_DIR)/nanoisa/assembler.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8) $(LDFLAGS)
	@$(OBJ_DIR)/test_debug_asm_alloc
test-units: test-native-optional-array-reads

.PHONY: test-cseed-union-signatures
test-cseed-union-signatures: $(COMPILER_C)
	@python3 -m unittest -v tests.test_cseed_union_signatures

test-units: test-cseed-union-signatures

.PHONY: test-cseed-imported-unions
test-cseed-imported-unions: $(COMPILER_C)
	@python3 -m unittest -v tests.test_cseed_imported_unions

test-units: test-cseed-imported-unions

.PHONY: test-native-nominal-context test-cseed-single-letter-nominals
test-native-nominal-context: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -UNDEBUG -o $(OBJ_DIR)/test_native_nominal_context tests/test_native_nominal_context.c $(filter-out $(OBJ_DIR)/transpiler.o,$(COMMON_OBJECTS)) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(OBJ_DIR)/test_native_nominal_context

test-cseed-single-letter-nominals: $(COMPILER_C) test-native-nominal-context
	@python3 -m unittest -v tests.test_cseed_single_letter_nominals tests.acceptance_cseed_single_letter_union

test-units: test-cseed-single-letter-nominals

.PHONY: test-cseed-single-letter-enums
test-cseed-single-letter-enums: $(COMPILER_C) test-native-nominal-context
	@python3 -m unittest -v tests.test_cseed_single_letter_enums

test-units: test-cseed-single-letter-enums

.PHONY: test-native-record-array-scalar-tags
test-native-record-array-scalar-tags: nvm2c nanoisa_dump nano_vm
	python3 -m unittest -v tests.test_native_record_array_scalar_tags
test-units: test-native-record-array-scalar-tags

.PHONY: test-canonical-string-builtins
test-canonical-string-builtins: bootstrap nano_vm nvm2c nvm2c-runtime
	python3 -m unittest -v tests.test_canonical_string_builtins
test-units: test-canonical-string-builtins
# I qualify finite variant payloads separately from compiler bootstrap.
.PHONY: test-native-variant-array-carriers
test-native-variant-array-carriers: nvm2c nanoisa_dump nano_vm test-nvm2c-shapes
	CC="$(CC)" python3 -m unittest tests.test_native_variant_array_carriers tests.test_native_variant_scalar_carriers

.PHONY: test-native-generic-scalar-array
test-native-generic-scalar-array: nvm2c nano_vm
	python3 -m unittest tests.test_native_generic_scalar_array

.PHONY: test-native-variant-scalar-carriers
test-native-variant-scalar-carriers: nvm2c nanoisa_dump nano_vm test-nvm2c-shapes
	python3 -m unittest -v tests.test_native_variant_scalar_carriers
test-units: test-native-variant-scalar-carriers

.PHONY: test-native-union-padding
test-native-union-padding: nvm2c nanoisa_dump nano_vm
	CC="$(CC)" python3 -m unittest -v tests.test_native_union_padding
test-nvm2c: test-native-variant-array-carriers test-native-union-padding

.PHONY: test-canonical-filesystem
test-canonical-filesystem: bootstrap nano_vm nvm2c nvm2c-runtime
	python3 -m unittest -v tests.test_canonical_filesystem
test-units: test-canonical-filesystem
.PHONY: test-nested-union-native
test-nested-union-native: nano_virt nano_vm nvm2c
	CC="$(CC)" python3 -m unittest -v tests.test_scalar_union_emission.NestedUnionNative

test-units: test-nested-union-native

.PHONY: test-scalar-union-emission
test-scalar-union-emission: bootstrap nanoisa_emit nano_virt nano_vm nvm2c nanoisa_dump
	python3 -m unittest -v tests.test_scalar_union_emission

.PHONY: test-match-expression-scope
test-match-expression-scope: bootstrap nano_virt nano_vm
	python3 -m unittest -v tests.test_match_expression_scope

.PHONY: test-native-false-assert
test-native-false-assert: nvm2c nano_vm nanoisa_dump
	python3 -m unittest -v tests.test_native_false_assert
.PHONY: test-scalar-match-values
test-scalar-match-values: bootstrap nanoisa_emit nano_virt nano_vm nvm2c nanoisa_dump
	python3 -m unittest -v tests.test_scalar_match_values

.PHONY: test-canonical-prefix-conversion
test-canonical-prefix-conversion: bootstrap nano_virt nano_vm nvm2c
	python3 -m unittest -v tests.test_canonical_prefix_conversion
test-units: test-canonical-prefix-conversion
.PHONY: test-generic-union-emission
test-units: test-generic-union-emission
test-generic-union-emission: bootstrap nanoisa_emit nano_virt nano_vm nvm2c nanoisa_dump
	@python3 -m unittest -v tests.test_generic_union_emission

.PHONY: test-explicit-generic-constructors
test-units: test-explicit-generic-constructors
test-explicit-generic-constructors: bootstrap nanoisa_emit nano_virt nano_vm nvm2c nanoisa_dump
	python3 -m unittest -v tests.test_explicit_generic_constructors

.PHONY: test-integer-pair-verification
test-units: test-integer-pair-verification
test-integer-pair-verification: $(NANOISA_OBJECTS) $(NANOISA_UTF8) nanoisa_dump nano_vm nvm2c
	$(CC) $(CFLAGS) -o obj/test_integer_pair_type_rules tests/nanoisa/test_integer_pair_type_rules.c $(filter-out $(OBJ_DIR)/nanoisa/verifier_types.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8) $(LDFLAGS)
	./obj/test_integer_pair_type_rules
	python3 -m unittest -v tests.test_integer_pair_verification

.PHONY: test-helper-local-owners
test-units: test-helper-local-owners
test-helper-local-owners: $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) nano_vm nvm2c
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_helper_local_owners tests/nanoisa/test_helper_local_owners.c $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	$(CC) $(CFLAGS) -Dmalloc=helper_heap_malloc -Dcalloc=helper_heap_calloc -Drealloc=helper_heap_realloc -c src/nanovm/heap.c -o obj/test_helper_local_owner_heap.o
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_helper_local_owner_alloc tests/nanoisa/test_helper_local_owner_alloc.c obj/test_helper_local_owner_heap.o $(filter-out obj/nanovm/heap.o,$(NANOVM_OBJECTS)) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	./obj/test_helper_local_owner_alloc
	python3 -m unittest -v tests.test_helper_local_owners

.PHONY: test-consuming-calls
test-units: test-consuming-calls
test-consuming-calls: $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) nano_vm nvm2c
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_consuming_calls tests/nanoisa/test_consuming_calls.c $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	$(CC) $(CFLAGS) -Dmalloc=helper_heap_malloc -Dcalloc=helper_heap_calloc -Drealloc=helper_heap_realloc -c src/nanovm/heap.c -o obj/test_consuming_call_heap.o
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_consuming_call_alloc tests/nanoisa/test_consuming_call_alloc.c obj/test_consuming_call_heap.o $(filter-out obj/nanovm/heap.o,$(NANOVM_OBJECTS)) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	./obj/test_consuming_call_alloc
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_consuming_call_preflight tests/nanoisa/test_consuming_call_preflight.c $(filter-out obj/nanovm/vm.o,$(NANOVM_OBJECTS)) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	./obj/test_consuming_call_preflight
	python3 -m unittest -v tests.test_consuming_calls

.PHONY: test-multiple-consuming-calls
test-units: test-multiple-consuming-calls
test-multiple-consuming-calls: $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) nano_vm nvm2c
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_multiple_consuming_calls tests/nanoisa/test_multiple_consuming_calls.c $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	$(CC) $(CFLAGS) -Dmalloc=helper_heap_malloc -Dcalloc=helper_heap_calloc -Drealloc=helper_heap_realloc -c src/nanovm/heap.c -o obj/test_multiple_consuming_heap.o
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_multiple_consuming_alloc tests/nanoisa/test_multiple_consuming_alloc.c obj/test_multiple_consuming_heap.o $(filter-out obj/nanovm/heap.o,$(NANOVM_OBJECTS)) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	./obj/test_multiple_consuming_alloc
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_multiple_consuming_preflight tests/nanoisa/test_multiple_consuming_preflight.c $(filter-out obj/nanovm/vm.o,$(NANOVM_OBJECTS)) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	./obj/test_multiple_consuming_preflight
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_multiple_consuming_refusals tests/nanoisa/test_multiple_consuming_refusals.c $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	python3 -m unittest -v tests.test_multiple_consuming_calls

.PHONY: test-owned-value-graphs
test-units: test-owned-value-graphs
test-owned-value-graphs: $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) nano_vm nvm2c
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_owned_value_graphs tests/nanoisa/test_owned_value_graphs.c $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_owned_value_graph_preflight tests/nanoisa/test_owned_value_graph_preflight.c $(filter-out obj/nanovm/vm.o,$(NANOVM_OBJECTS)) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	./obj/test_owned_value_graph_preflight
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_owned_invocation_proof tests/nanoisa/test_owned_invocation_proof.c $(filter-out obj/nanovm/vm.o,$(NANOVM_OBJECTS)) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	./obj/test_owned_invocation_proof
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_owned_verification_reuse tests/nanoisa/test_owned_verification_reuse.c $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	./obj/test_owned_verification_reuse
	python3 -m unittest -v tests.test_owned_value_graphs

# I rebuild scalar dispatch when its reviewed arithmetic policy changes.
$(OBJ_DIR)/nanovm/vm.o: src/binary64_arithmetic.h
$(OBJ_DIR)/nanovm/vm.o: CFLAGS += -ffp-contract=off -fno-fast-math

.PHONY: test-owned-result-descriptors
test-units: test-owned-result-descriptors
test-owned-result-descriptors: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_owned_result_descriptors tests/nanoisa/test_owned_result_descriptors.c $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	./obj/test_owned_result_descriptors

.PHONY: test-nested-owned-results
test-units: test-nested-owned-results
test-nested-owned-results: $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) nano_vm nvm2c
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -Dcalloc=nested_query_calloc -c src/nanoisa/affine_state.c -o obj/test_nested_result_state.o
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_nested_result_descriptors tests/nanoisa/test_nested_result_descriptors.c obj/test_nested_result_state.o $(filter-out obj/nanoisa/affine_state.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8)
	./obj/test_nested_result_descriptors
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_nested_owned_results tests/nanoisa/test_nested_owned_results.c $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	$(CC) $(CFLAGS) -Dmalloc=result_heap_malloc -Dcalloc=result_heap_calloc -Drealloc=result_heap_realloc -c src/nanovm/heap.c -o obj/test_nested_result_heap.o
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_nested_result_alloc tests/nanoisa/test_nested_result_alloc.c obj/test_nested_result_heap.o $(filter-out obj/nanovm/heap.o,$(NANOVM_OBJECTS)) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	./obj/test_nested_result_alloc
	python3 -m unittest -v tests.test_nested_owned_results

.PHONY: test-owned-value-results
test-units: test-owned-value-results
test-owned-value-results: $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) nano_vm nvm2c
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_owned_value_results tests/nanoisa/test_owned_value_results.c $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	$(CC) $(CFLAGS) -Dmalloc=result_heap_malloc -Dcalloc=result_heap_calloc -Drealloc=result_heap_realloc -c src/nanovm/heap.c -o obj/test_owned_result_heap.o
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_owned_result_alloc tests/nanoisa/test_owned_result_alloc.c obj/test_owned_result_heap.o $(filter-out obj/nanovm/heap.o,$(NANOVM_OBJECTS)) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	./obj/test_owned_result_alloc
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_owned_result_preflight tests/nanoisa/test_owned_result_preflight.c $(filter-out obj/nanovm/vm.o,$(NANOVM_OBJECTS)) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	./obj/test_owned_result_preflight
	python3 -m unittest -v tests.test_owned_value_results

.PHONY: test-owned-string-print
test-units: test-owned-string-print
test-owned-string-print: $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) nano_vm nvm2c
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_owned_string_print tests/nanoisa/test_owned_string_print.c $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	$(CC) $(CFLAGS) -Dmalloc=result_heap_malloc -Dcalloc=result_heap_calloc -Drealloc=result_heap_realloc -c src/nanovm/heap.c -o obj/test_owned_string_heap.o
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_owned_string_alloc tests/nanoisa/test_owned_string_alloc.c obj/test_owned_string_heap.o $(filter-out obj/nanovm/heap.o,$(NANOVM_OBJECTS)) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	./obj/test_owned_string_alloc
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_owned_string_proof tests/nanoisa/test_owned_string_proof.c $(filter-out obj/nanovm/vm.o,$(NANOVM_OBJECTS)) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	./obj/test_owned_string_proof
	python3 -m unittest -v tests.test_owned_string_print

# I retain scalar arithmetic policy dependencies in source execution/emission.
$(OBJ_DIR)/eval.o: src/binary64_arithmetic.h
$(OBJ_DIR)/eval.o: CFLAGS += -ffp-contract=off -fno-fast-math
$(OBJ_DIR)/stdlib_runtime.o: src/binary64_arithmetic_source.h

$(OBJ_DIR)/nanovm/heap.o $(OBJ_DIR)/nanovm/value.o $(OBJ_DIR)/nanoisa/nvm2c.o: src/binary64_format.h

$(OBJ_DIR)/eval.o $(OBJ_DIR)/stdlib_runtime.o: src/binary64_format.h

.PHONY: test-checked-owner-selection
test-units: test-checked-owner-selection
test-checked-owner-selection: bootstrap nanoisa_dump nano_vm nvm2c
	python3 -m unittest -v tests.test_checked_owner_selection.CheckedOwnerSelection

.PHONY: test-nanoisa-array-slice
test-nanoisa-array-slice: stage1 nano_virt nano_vm nanoisa_dump nvm2c
	CC="$(CC)" python3 -m unittest -v tests.test_nanoisa_array_slice
.PHONY: test-nanoisa-list-remove
test-nanoisa-list-remove: stage1 nano_virt nano_vm nanoisa_dump nvm2c
	CC="$(CC)" python3 -m unittest -v tests.test_nanoisa_list_remove

.PHONY: test-nanoisa-list-insert
test-nanoisa-list-insert: stage1 nano_virt nano_vm nanoisa_dump nvm2c
	CC="$(CC)" python3 -m unittest -v tests.test_nanoisa_list_insert

.PHONY: test-selfhost-native-array-slice
test-selfhost-native-array-slice: bootstrap nano_virt nano_vm nvm2c
	python3 -m unittest -v tests.test_selfhost_native_array_slice

.PHONY: test-owned-binary64
test-units: test-owned-binary64
test-owned-binary64: $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) nano_vm nvm2c
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_owned_binary64 tests/nanoisa/test_owned_binary64.c $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	python3 -m unittest -v tests.test_owned_binary64

.PHONY: test-mixed-layout-view
test-units: test-mixed-layout-view
test-mixed-layout-view: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	MIXED_LINK_OBJECTS="$(filter-out $(OBJ_DIR)/nanoisa/retained_layouts.o $(OBJ_DIR)/nanoisa/nvm_v2_layouts.o $(OBJ_DIR)/nanoisa/nvm_v2_cursor.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8)" python3 -m unittest -v tests.test_mixed_layout_view

.PHONY: test-mixed-float-proof
test-units: test-mixed-float-proof
test-mixed-float-proof: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	MIXED_PROOF_LINK_OBJECTS="$(filter-out $(OBJ_DIR)/nanoisa/mixed_float_proof.o $(OBJ_DIR)/nanoisa/retained_layouts.o $(OBJ_DIR)/nanoisa/nvm_v2_layouts.o $(OBJ_DIR)/nanoisa/nvm_v2_cursor.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8)" python3 -m unittest -v tests.test_mixed_float_proof

.PHONY: test-owned-string-fields
test-units: test-owned-string-fields
test-owned-string-fields: $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) nano_vm nvm2c
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_owned_string_fields tests/nanoisa/test_owned_string_fields.c $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	$(CC) $(CFLAGS) -Dmalloc=result_heap_malloc -Dcalloc=result_heap_calloc -Drealloc=result_heap_realloc -c src/nanovm/heap.c -o obj/test_owned_string_fields_heap.o
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_owned_string_fields_alloc tests/nanoisa/test_owned_string_fields_alloc.c obj/test_owned_string_fields_heap.o $(filter-out obj/nanovm/heap.o,$(NANOVM_OBJECTS)) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	./obj/test_owned_string_fields_alloc
	python3 -m unittest -v tests.test_owned_string_fields

.PHONY: test-owned-string-joins
test-units: test-owned-string-joins
test-owned-string-joins: $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) nano_vm nvm2c
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_owned_string_joins tests/nanoisa/test_owned_string_joins.c $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	python3 -m unittest -v tests.test_owned_string_joins
.PHONY: test-mixed-samples
test-units: test-mixed-samples
test-mixed-samples: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	MIXED_SAMPLES_LINK_OBJECTS="$(filter-out $(OBJ_DIR)/nanoisa/mixed_float_proof.o $(OBJ_DIR)/nanoisa/affine_state.o $(OBJ_DIR)/nanoisa/retained_layouts.o $(OBJ_DIR)/nanoisa/nvm_v2_layouts.o $(OBJ_DIR)/nanoisa/nvm_v2_cursor.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8)" MIXED_SAMPLES_LDFLAGS="$(LDFLAGS)" python3 -m unittest -v tests.test_mixed_samples

.PHONY: test-service-module
# I exercise real container/consumer objects; only the allocation-prefix variant
# replaces three translation units with named malloc/calloc/realloc hooks.
# I put archives after instrumented users appended by the Python drivers.
SERVICE_MODULE_TEST_OBJECTS = $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
SERVICE_MODULE_TEST_PROVIDERS = $(filter-out %.a,$(SERVICE_MODULE_TEST_OBJECTS))
SERVICE_MODULE_TEST_LIBRARIES = $(filter %.a,$(SERVICE_MODULE_TEST_OBJECTS))
test-service-module: $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) nvm2llvm nvm2hl nvm2c
	NANO_SERVICE_MODULE_TEST_CC="$(CC)" SERVICE_MODULE_OBJECTS="$(OBJ_DIR)/nanoisa/nvm2llvm.o $(SERVICE_MODULE_TEST_PROVIDERS)" SERVICE_MODULE_LDFLAGS="$(SERVICE_MODULE_TEST_LIBRARIES) $(LDFLAGS)" python3 -m unittest -f -v tests.test_service_bindings_module
.PHONY: mixed-samples-runtime-fixture
mixed-samples-runtime-fixture: $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) nano_vm nvm2c
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_mixed_samples_runtime tests/nanoisa/test_mixed_samples_runtime.c $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)

.PHONY: test-mixed-samples-runtime
test-mixed-samples-runtime: mixed-samples-runtime-fixture
	python3 -m unittest -fv tests.test_mixed_samples_runtime

.PHONY: test-mixed-samples-runtime-alloc
test-mixed-samples-runtime-alloc: $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -Dmalloc=mixed_heap_malloc -Dcalloc=mixed_heap_calloc -Drealloc=mixed_heap_realloc -c src/nanovm/heap.c -o obj/test_mixed_samples_heap.o
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_mixed_samples_runtime_alloc tests/nanoisa/test_mixed_samples_runtime_alloc.c obj/test_mixed_samples_heap.o $(filter-out obj/nanovm/heap.o,$(NANOVM_OBJECTS)) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	./obj/test_mixed_samples_runtime_alloc

.PHONY: test-mixed-samples-admission
test-mixed-samples-admission: $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -Dmalloc=mixed_admit_malloc -Dcalloc=mixed_admit_calloc -c src/nanoisa/verifier.c -o obj/test_mixed_samples_verifier.o
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_mixed_samples_admission tests/nanoisa/test_mixed_samples_admission.c obj/test_mixed_samples_verifier.o $(NANOVM_OBJECTS) $(filter-out obj/nanoisa/verifier.o,$(NANOISA_OBJECTS)) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	./obj/test_mixed_samples_admission

test-units: test-mixed-samples-runtime test-mixed-samples-runtime-alloc test-mixed-samples-admission

# I run real GPU lifecycle only through this explicit opt-in target.
.PHONY: test-nsi-gpu-private
test-nsi-gpu-private:
	python3 tests/test_nsi_gpu.py --real-gpu --compiler "$(CC)" --output "$(OBJ_DIR)/private-gpu-gate"

.PHONY: test-owned-array-layouts
test-units: test-owned-array-layouts
test-owned-array-layouts: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	OWNED_ARRAY_LAYOUT_LINK_OBJECTS="$(filter-out $(OBJ_DIR)/nanoisa/retained_layouts.o $(OBJ_DIR)/nanoisa/nvm_v2_layouts.o $(OBJ_DIR)/nanoisa/nvm_v2_cursor.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8)" python3 -m unittest -v tests.test_owned_array_layouts

.PHONY: test-file-nominal test-file-nominal-sanitizers
test-file-nominal: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	$(CC) $(CFLAGS) -std=c11 -D_DEFAULT_SOURCE -Wall -Wextra -Werror -DNOMINAL_INSTRUMENT tests/nanoisa/test_file_nominal.c src/nanoisa/service_file_nominal.c $(filter-out $(OBJ_DIR)/nanoisa/service_file_nominal.o $(OBJ_DIR)/nanoisa/service_file_nominal_plan.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8) $(LDFLAGS) -o obj/test_file_nominal_instrumented
	./obj/test_file_nominal_instrumented
	$(CC) $(CFLAGS) -std=c11 -D_DEFAULT_SOURCE -Wall -Wextra -Werror tests/nanoisa/test_file_nominal.c src/nanoisa/service_file_nominal.c src/nanoisa/service_file_nominal_plan.c $(filter-out $(OBJ_DIR)/nanoisa/service_file_nominal.o $(OBJ_DIR)/nanoisa/service_file_nominal_plan.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8) $(LDFLAGS) -o obj/test_file_nominal_linked
	./obj/test_file_nominal_linked

test-units: test-file-nominal
test-file-nominal-sanitizers: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	FILE_NOMINAL_OBJECTS="$(filter-out $(OBJ_DIR)/nanoisa/service_file_nominal.o $(OBJ_DIR)/nanoisa/service_file_nominal_plan.o $(OBJ_DIR)/nsi_file_plan.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8)" FILE_NOMINAL_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_file_nominal
.PHONY: test-owned-array-origins
test-units: test-owned-array-origins
test-owned-array-origins: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	OWNED_ARRAY_ORIGIN_LINK_OBJECTS="$(filter-out $(OBJ_DIR)/nanoisa/retained_layouts.o $(OBJ_DIR)/nanoisa/nvm_v2_layouts.o $(OBJ_DIR)/nanoisa/nvm_v2_cursor.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8)" python3 -m unittest -v tests.test_owned_array_origins

.PHONY: test-file-nominal-module
test-file-nominal-module: $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) nvm2llvm nvm2hl nvm2c
	NANO_SERVICE_MODULE_TEST_CC="$(CC)" SERVICE_MODULE_OBJECTS="$(OBJ_DIR)/nanoisa/nvm2llvm.o $(SERVICE_MODULE_TEST_PROVIDERS)" SERVICE_MODULE_LDFLAGS="$(SERVICE_MODULE_TEST_LIBRARIES) $(LDFLAGS)" python3 -m unittest -f -v tests.test_file_nominal_module

.PHONY: test-owned-array-authority
test-units: test-owned-array-authority
test-owned-array-authority: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	OWNED_ARRAY_AUTHORITY_LINK_OBJECTS="$(filter-out $(OBJ_DIR)/nanoisa/retained_layouts.o $(OBJ_DIR)/nanoisa/nvm_v2_layouts.o $(OBJ_DIR)/nanoisa/nvm_v2_cursor.o $(OBJ_DIR)/nanoisa/affine_state.o $(OBJ_DIR)/nanoisa/verifier.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8)" OWNED_ARRAY_AUTHORITY_LDFLAGS="$(LDFLAGS)" python3 -m unittest -v tests.test_owned_array_authority

.PHONY: test-file-flow test-file-flow-sanitizers
test-file-flow: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	$(CC) $(CFLAGS) -std=c11 -D_DEFAULT_SOURCE -Wall -Wextra -Werror -DFLOW_INSTRUMENT tests/nanoisa/test_file_flow.c $(filter-out $(OBJ_DIR)/nanoisa/file_flow.o $(OBJ_DIR)/nanoisa/service_file_nominal_plan.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8) $(LDFLAGS) -o obj/test_file_flow_instrumented
	./obj/test_file_flow_instrumented
	$(CC) $(CFLAGS) -std=c11 -D_DEFAULT_SOURCE -Wall -Wextra -Werror tests/nanoisa/test_file_flow.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS) -o obj/test_file_flow_linked
	./obj/test_file_flow_linked
test-units: test-file-flow
test-file-flow-sanitizers: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	FILE_FLOW_OBJECTS="$(filter-out $(OBJ_DIR)/nanoisa/file_flow.o $(OBJ_DIR)/nanoisa/service_file_nominal.o $(OBJ_DIR)/nanoisa/service_file_nominal_plan.o $(OBJ_DIR)/nsi_file_plan.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8)" FILE_FLOW_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_file_flow
.PHONY: test-private-owned-array-runtime
# I keep this pending profile outside default test-units/public execution.
test-private-owned-array-runtime: $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	PRIVATE_OWNER_ARRAY_OBJECTS="$(filter-out obj/nanovm/vm.o obj/nanovm/heap.o obj/nanoisa/nvm2c.o,$(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS))" PRIVATE_OWNER_ARRAY_LDFLAGS="$(LDFLAGS)" python3 -m unittest -fv tests.test_private_owned_array_runtime
.PHONY: test-owned-array-public-runtime
# I explicitly exercise normal public adapters after complete authority admission.
test-owned-array-public-runtime: $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) nvm2c nvm2llvm nvm2wasm nvm2hl
	NANO_OWNER_ARRAY_PUBLIC_TEST=1 PRIVATE_OWNER_ARRAY_OBJECTS="$(filter-out obj/nanovm/vm.o obj/nanovm/heap.o obj/nanoisa/nvm2c.o,$(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS))" PRIVATE_OWNER_ARRAY_LDFLAGS="$(LDFLAGS)" python3 -m unittest -fv tests.test_private_owned_array_runtime

.PHONY: test-file-opcodes
test-file-opcodes: $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(OBJ_DIR)/nanovirt/wrapper_gen.o nvm2llvm nvm2hl nvm2c
	NANO_FILE_OPCODE_TEST_CC="$(CC)" NANO_FILE_OPCODE_TEST_CFLAGS="$(CFLAGS)" FILE_OPCODE_OBJECTS="$(OBJ_DIR)/nanovirt/wrapper_gen.o $(OBJ_DIR)/nanoisa/nvm2llvm.o $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)" FILE_OPCODE_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_file_opcodes

.PHONY: test-file-code test-file-code-sanitizers
test-units: test-file-code
test-file-code: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	$(CC) $(CFLAGS) -std=c11 -D_DEFAULT_SOURCE -Wall -Wextra -Werror -DFLOW_INSTRUMENT tests/nanoisa/test_file_code.c $(filter-out $(OBJ_DIR)/nanoisa/file_flow.o $(OBJ_DIR)/nanoisa/service_file_nominal_plan.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8) $(LDFLAGS) -o obj/test_file_code_instrumented
	./obj/test_file_code_instrumented
	$(CC) $(CFLAGS) -std=c11 -D_DEFAULT_SOURCE -Wall -Wextra -Werror tests/nanoisa/test_file_code.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS) -o obj/test_file_code_linked
	./obj/test_file_code_linked
test-file-code-sanitizers: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	FILE_CODE_OBJECTS="$(filter-out $(OBJ_DIR)/nanoisa/file_flow.o $(OBJ_DIR)/nanoisa/service_file_nominal.o $(OBJ_DIR)/nanoisa/service_file_nominal_plan.o $(OBJ_DIR)/nsi_file_plan.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8)" FILE_CODE_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_file_code

.PHONY: test-file-body test-file-body-sanitizers
test-units: test-file-body
test-file-body: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	$(CC) $(CFLAGS) -std=c11 -D_DEFAULT_SOURCE -Wall -Wextra -Werror -DFLOW_INSTRUMENT tests/nanoisa/test_file_body.c $(filter-out $(OBJ_DIR)/nanoisa/file_flow.o $(OBJ_DIR)/nanoisa/service_file_nominal_plan.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8) $(LDFLAGS) -o obj/test_file_body_instrumented
	./obj/test_file_body_instrumented
	$(CC) $(CFLAGS) -std=c11 -D_DEFAULT_SOURCE -Wall -Wextra -Werror tests/nanoisa/test_file_body.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS) -o obj/test_file_body_linked
	./obj/test_file_body_linked
test-file-body-sanitizers: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	FILE_BODY_OBJECTS="$(filter-out $(OBJ_DIR)/nanoisa/file_flow.o $(OBJ_DIR)/nanoisa/service_file_nominal.o $(OBJ_DIR)/nanoisa/service_file_nominal_plan.o $(OBJ_DIR)/nsi_file_plan.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8)" FILE_BODY_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_file_body
.PHONY: test-owned-array-mutation-runtime
test-owned-array-mutation-runtime: $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	PRIVATE_OWNER_ARRAY_OBJECTS="$(filter-out obj/nanovm/vm.o obj/nanovm/heap.o obj/nanoisa/nvm2c.o,$(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS))" PRIVATE_OWNER_ARRAY_LDFLAGS="$(LDFLAGS)" python3 -m unittest -fv tests.test_owned_array_mutation_runtime

.PHONY: test-file-hosted test-file-hosted-sanitizers
test-units: test-file-hosted
test-file-hosted: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	NANO_FILE_HOSTED_CC="$(CC)" NANO_FILE_HOSTED_CFLAGS="$(CFLAGS)" NANO_FILE_HOSTED_SANITIZERS=0 FILE_HOSTED_OBJECTS="$(NANOISA_OBJECTS) $(NANOISA_UTF8)" FILE_HOSTED_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_file_hosted
test-file-hosted-sanitizers: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	FILE_HOSTED_OBJECTS="$(NANOISA_OBJECTS) $(NANOISA_UTF8)" FILE_HOSTED_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_file_hosted

.PHONY: test-owned-array-bits-boundaries
test-owned-array-bits-boundaries: $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	PRIVATE_OWNER_ARRAY_OBJECTS="$(filter-out obj/nanovm/vm.o obj/nanovm/heap.o obj/nanoisa/nvm2c.o,$(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS))" PRIVATE_OWNER_ARRAY_LDFLAGS="$(LDFLAGS)" python3 -m unittest -fv tests.test_owned_array_bits_boundaries

.PHONY: test-nvm-v2-code-publication
test-nvm-v2-code-publication: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	CODE_PUBLICATION_OBJECTS="$(filter-out $(OBJ_DIR)/nanoisa/nvm_format.o $(OBJ_DIR)/nanoisa/nvm_v2_convert.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8)" CODE_PUBLICATION_LDFLAGS="$(LDFLAGS)" python3 -m unittest -fv tests.test_nvm_v2_code_publication

# I keep private carrier execution explicit until its full fixture review.
.PHONY: test-file-runtime test-file-runtime-sanitizers
test-file-runtime: $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	NANO_FILE_RUNTIME_CC="$(CC)" NANO_FILE_RUNTIME_CFLAGS="$(CFLAGS)" NANO_FILE_RUNTIME_SANITIZERS=0 FILE_RUNTIME_OBJECTS="$(FILE_RUNTIME_TEST_OBJECTS)" FILE_RUNTIME_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_file_runtime
test-file-runtime-sanitizers: $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	FILE_RUNTIME_OBJECTS="$(FILE_RUNTIME_TEST_OBJECTS)" FILE_RUNTIME_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_file_runtime

.PHONY: test-owned-array-overwrite
test-owned-array-overwrite: $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	CC="$(CC)" PRIVATE_OWNER_ARRAY_OBJECTS="$(filter-out obj/nanovm/vm.o obj/nanovm/heap.o obj/nanoisa/nvm2c.o,$(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS))" PRIVATE_OWNER_ARRAY_LDFLAGS="$(LDFLAGS)" python3 -m unittest -fv tests.test_owned_array_overwrite

.PHONY: test-union-metadata-ownership
test-union-metadata-ownership: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_union_metadata_ownership tests/test_union_metadata_ownership.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	$(OBJ_DIR)/test_union_metadata_ownership

.PHONY: test-file-runtime-frames test-file-runtime-frames-sanitizers
test-file-runtime-frames: $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	NANO_FILE_RUNTIME_CC="$(CC)" NANO_FILE_RUNTIME_CFLAGS="$(CFLAGS)" NANO_FILE_RUNTIME_SANITIZERS=0 FILE_RUNTIME_OBJECTS="$(FILE_RUNTIME_TEST_OBJECTS)" FILE_RUNTIME_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_file_runtime_frames
test-file-runtime-frames-sanitizers: $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	FILE_RUNTIME_OBJECTS="$(FILE_RUNTIME_TEST_OBJECTS)" FILE_RUNTIME_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_file_runtime_frames

.PHONY: test-file-cyclic-runtime test-file-cyclic-runtime-sanitizers
test-file-cyclic-runtime: $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	LSAN_OPTIONS= NANO_FILE_RUNTIME_CC="$(CC)" NANO_FILE_RUNTIME_CFLAGS="$(CFLAGS)" NANO_FILE_RUNTIME_SANITIZERS=0 FILE_RUNTIME_OBJECTS="$(FILE_RUNTIME_TEST_OBJECTS)" FILE_RUNTIME_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_file_cyclic_runtime
test-file-cyclic-runtime-sanitizers: $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	LSAN_OPTIONS= FILE_RUNTIME_OBJECTS="$(FILE_RUNTIME_TEST_OBJECTS)" FILE_RUNTIME_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_file_cyclic_runtime

.PHONY: test-file-indirect-runtime test-file-indirect-runtime-sanitizers
test-file-indirect-runtime: $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	LSAN_OPTIONS= NANO_FILE_RUNTIME_CC="$(CC)" NANO_FILE_RUNTIME_CFLAGS="$(CFLAGS)" NANO_FILE_RUNTIME_SANITIZERS=0 FILE_RUNTIME_OBJECTS="$(FILE_RUNTIME_TEST_OBJECTS)" FILE_RUNTIME_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_file_indirect_runtime
test-file-indirect-runtime-sanitizers: $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	LSAN_OPTIONS= NANO_FILE_RUNTIME_CC="$(CC)" NANO_FILE_RUNTIME_CFLAGS="$(CFLAGS)" NANO_FILE_RUNTIME_SANITIZERS=1 FILE_RUNTIME_OBJECTS="$(FILE_RUNTIME_TEST_OBJECTS)" FILE_RUNTIME_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_file_indirect_runtime

.PHONY: test-file-private-vm test-file-private-vm-sanitizers
test-file-private-vm: $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	NANO_FILE_RUNTIME_CC="$(CC)" NANO_FILE_RUNTIME_CFLAGS="$(CFLAGS)" NANO_FILE_RUNTIME_SANITIZERS=0 FILE_RUNTIME_OBJECTS="$(FILE_RUNTIME_TEST_OBJECTS)" FILE_RUNTIME_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_file_private_vm
test-file-private-vm-sanitizers: $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	FILE_RUNTIME_OBJECTS="$(FILE_RUNTIME_TEST_OBJECTS)" FILE_RUNTIME_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_file_private_vm

# I keep the preparatory grant outside default providers until joint admission.
FILE_HOST_GRANT_OBJECT = $(OBJ_DIR)/nanoisa/file_host_grant.o
.PHONY: file-host-grant test-file-host-grant
file-host-grant: $(FILE_HOST_GRANT_OBJECT)
$(FILE_HOST_GRANT_OBJECT): $(NANOISA_DIR)/file_host_grant.c $(NANOISA_DIR)/file_host_grant.h $(NANOISA_DIR)/file_host_grant_internal.h | $(OBJ_DIR)/nanoisa
	$(CC) $(CPPFLAGS) $(CFLAGS) -I$(NANOISA_DIR) -std=c11 -c $< -o $@
test-file-host-grant: file-host-grant
	NANO_FILE_HOST_GRANT_CC="$(CC)" NANO_FILE_HOST_GRANT_CPPFLAGS="$(CPPFLAGS)" NANO_FILE_HOST_GRANT_CFLAGS="$(CFLAGS)" NANO_FILE_HOST_GRANT_LDFLAGS="$(LDFLAGS)" NANO_FILE_HOST_GRANT_OBJECT="$(FILE_HOST_GRANT_OBJECT)" python3 -m unittest -f -v tests.test_file_host_grant


.PHONY: test-file-public test-file-public-sanitizers
test-file-public: $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	NANO_FILE_RUNTIME_CC="$(CC)" NANO_FILE_RUNTIME_CFLAGS="$(CFLAGS)" NANO_FILE_RUNTIME_SANITIZERS=0 FILE_RUNTIME_OBJECTS="$(FILE_RUNTIME_TEST_OBJECTS)" FILE_RUNTIME_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_file_public
test-file-public-sanitizers: $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	NANO_FILE_RUNTIME_CC="$(CC)" NANO_FILE_RUNTIME_CFLAGS="$(CFLAGS)" NANO_FILE_RUNTIME_SANITIZERS=1 FILE_RUNTIME_OBJECTS="$(FILE_RUNTIME_TEST_OBJECTS)" FILE_RUNTIME_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_file_public
# I inspect cyclic proof facts only; no pending File module executes.
.PHONY: test-file-cyclic
test-file-cyclic: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	FILE_CYCLIC_OBJECTS="$(filter-out $(OBJ_DIR)/nanoisa/file_flow.o $(OBJ_DIR)/nanoisa/service_file_nominal.o $(OBJ_DIR)/nanoisa/service_file_nominal_plan.o $(OBJ_DIR)/nsi_file_plan.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8)" FILE_CYCLIC_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_file_cyclic

# I prepare descriptive source plans only; existing compiler selection is unchanged.
.PHONY: file-source-plan
file-source-plan: $(OBJ_DIR)/nsi_websocket_plan.o $(OBJ_DIR)/nsi_socket_plan.o $(OBJ_DIR)/nanoisa/file_source_plan.o $(OBJ_DIR)/nanoisa/file_source_catalog.o $(OBJ_DIR)/nsi_file_plan.o
$(OBJ_DIR)/nanoisa/file_source_plan.o $(OBJ_DIR)/nanoisa/file_source_catalog.o: $(NANOISA_DIR)/file_source_plan.h $(SRC_DIR)/nsi_file_catalog.h $(SRC_DIR)/nsi_file_plan.h

# I qualify explicit descriptive requests; no File source lowering is selected.
.PHONY: test-file-source-plan test-file-source-plan-sanitizers
test-file-source-plan: bootstrap3
	NANO_FILE_SOURCE_CC="$(CC)" NANO_FILE_SOURCE_CFLAGS="$(CFLAGS)" NANO_FILE_SOURCE_SANITIZERS=0 python3 -m unittest -f -v tests.test_file_source_plan
test-file-source-plan-sanitizers:
	NANO_FILE_SOURCE_CC="$(CC)" NANO_FILE_SOURCE_CFLAGS="$(CFLAGS)" NANO_FILE_SOURCE_SANITIZERS=1 python3 -m unittest -f -v tests.test_file_source_plan.FileSourcePlan.test_c_ownership_allocation_and_exact_budget

.PHONY: test-file-cyclic-hosted
# I rebuild allocating reader/bridge/query providers inside the retained runner.
test-file-cyclic-hosted: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	NANO_FILE_CYCLIC_HOSTED_CC="$(CC)" NANO_FILE_CYCLIC_HOSTED_CFLAGS="$(CFLAGS)" FILE_CYCLIC_HOSTED_OBJECTS="$(NANOISA_OBJECTS) $(NANOISA_UTF8)" FILE_CYCLIC_HOSTED_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_file_cyclic_hosted

# I describe read-text imports privately; these controls perform no host reads.
.PHONY: test-portable-read-plan
test-portable-read-plan: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	PORTABLE_READ_OBJECTS="$(filter-out $(OBJ_DIR)/nanoisa/verifier.o $(OBJ_DIR)/nanoisa/verifier_types.o $(VM_DECODE_OBJECT),$(NANOISA_OBJECTS)) $(NANOISA_UTF8)" PORTABLE_READ_LDFLAGS="$(LDFLAGS)" python3 -m unittest -v tests.test_portable_host_plan

# I build private adapter objects afresh; no profile or default provider changes.
.PHONY: test-portable-read-adapters
test-portable-read-adapters:
	PORTABLE_ADAPTER_CC="$(CC)" PORTABLE_ADAPTER_CFLAGS="$(CFLAGS)" python3 -m unittest -f -v tests.test_portable_read_adapters

# I keep private indirect target facts in the qualified File declaration unit.
$(OBJ_DIR)/nanoisa/file_flow.o: $(NANOISA_DIR)/file_indirect_targets.h $(NANOISA_DIR)/file_indirect_targets.inc

.PHONY: test-file-indirect-targets
test-file-indirect-targets: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	NANO_FILE_INDIRECT_TARGETS_CC="$(CC)" NANO_FILE_INDIRECT_TARGETS_CFLAGS="$(CFLAGS)" FILE_INDIRECT_TARGETS_OBJECTS="$(filter-out $(OBJ_DIR)/nanoisa/file_flow.o $(OBJ_DIR)/nanoisa/service_file_nominal.o $(OBJ_DIR)/nanoisa/service_file_nominal_plan.o $(OBJ_DIR)/nsi_file_plan.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8)" FILE_INDIRECT_TARGETS_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_file_indirect_targets

# My matched cyclic dispatch remains source-private and opt-in.
.PHONY: test-file-cyclic-dispatch test-file-cyclic-dispatch-sanitize
test-file-cyclic-dispatch: $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(FILE_CYCLIC_PRIVATE_PROVIDERS) $(NANOISA_UTF8)
	LSAN_OPTIONS= NANO_FILE_RUNTIME_CC="$(CC)" NANO_FILE_RUNTIME_CFLAGS="$(CFLAGS)" NANO_FILE_RUNTIME_SANITIZERS=0 FILE_RUNTIME_OBJECTS="$(FILE_RUNTIME_TEST_OBJECTS)" FILE_CYCLIC_NATIVE_LINK_OBJECTS="$(FILE_CYCLIC_PRIVATE_PROVIDERS) $(NANOISA_UTF8)" FILE_RUNTIME_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_file_cyclic_dispatch
test-file-cyclic-dispatch-sanitize: $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(FILE_CYCLIC_PRIVATE_PROVIDERS) $(NANOISA_UTF8)
	LSAN_OPTIONS= NANO_FILE_RUNTIME_CC="$(CC)" NANO_FILE_RUNTIME_CFLAGS="$(CFLAGS)" NANO_FILE_RUNTIME_SANITIZERS=1 FILE_RUNTIME_OBJECTS="$(FILE_RUNTIME_TEST_OBJECTS)" FILE_CYCLIC_NATIVE_LINK_OBJECTS="$(FILE_CYCLIC_PRIVATE_PROVIDERS) $(NANOISA_UTF8)" FILE_RUNTIME_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_file_cyclic_dispatch

.PHONY: test-file-indirect-dispatch test-file-indirect-dispatch-sanitize
test-file-indirect-dispatch: $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(FILE_CYCLIC_PRIVATE_PROVIDERS) $(NANOISA_UTF8)
	LSAN_OPTIONS= NANO_FILE_RUNTIME_CC="$(CC)" NANO_FILE_RUNTIME_CFLAGS="$(CFLAGS)" NANO_FILE_RUNTIME_SANITIZERS=0 FILE_RUNTIME_OBJECTS="$(FILE_RUNTIME_TEST_OBJECTS)" FILE_INDIRECT_NATIVE_LINK_OBJECTS="$(FILE_CYCLIC_PRIVATE_PROVIDERS) $(NANOISA_UTF8)" FILE_RUNTIME_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_file_indirect_dispatch
test-file-indirect-dispatch-sanitize: $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(FILE_CYCLIC_PRIVATE_PROVIDERS) $(NANOISA_UTF8)
	LSAN_OPTIONS= NANO_FILE_RUNTIME_CC="$(CC)" NANO_FILE_RUNTIME_CFLAGS="$(CFLAGS)" NANO_FILE_RUNTIME_SANITIZERS=1 FILE_RUNTIME_OBJECTS="$(FILE_RUNTIME_TEST_OBJECTS)" FILE_INDIRECT_NATIVE_LINK_OBJECTS="$(FILE_CYCLIC_PRIVATE_PROVIDERS) $(NANOISA_UTF8)" FILE_RUNTIME_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_file_indirect_dispatch

# I prepare strict immutable File binding bytes without publishing or executing.
.PHONY: file-binding-plan
file-binding-plan: $(OBJ_DIR)/nsi_file_binding.o $(OBJ_DIR)/nsi_file_plan.o $(OBJ_DIR)/nsi.o $(OBJ_DIR)/utf8.o $(OBJ_DIR)/cJSON.o
$(OBJ_DIR)/nsi_file_binding.o: $(SRC_DIR)/nsi_binding.h $(SRC_DIR)/nsi_binding_impl.inc $(SRC_DIR)/nsi_file_binding.h $(SRC_DIR)/nsi_internal.h $(SRC_DIR)/nsi_file_plan.h $(SRC_DIR)/nsi.h $(SRC_DIR)/cJSON.h $(SRC_DIR)/utf8.h
$(OBJ_DIR)/nsi.o: $(SRC_DIR)/nsi_internal.h

.PHONY: test-file-binding-plan test-file-binding-plan-sanitizers
test-file-binding-plan:
	NANO_FILE_BINDING_CC="$(CC)" NANO_FILE_BINDING_CFLAGS="$(CFLAGS)" NANO_FILE_BINDING_LDFLAGS="$(LDFLAGS)" NANO_FILE_BINDING_SANITIZERS=0 python3 -m unittest -f -v tests.test_nsi_file_binding
test-file-binding-plan-sanitizers:
	NANO_FILE_BINDING_CC="$(CC)" NANO_FILE_BINDING_CFLAGS="$(CFLAGS)" NANO_FILE_BINDING_LDFLAGS="$(LDFLAGS)" NANO_FILE_BINDING_SANITIZERS=1 python3 -m unittest -f -v tests.test_nsi_file_binding
# I compose target and ownership facts only through a separate private entry.
$(OBJ_DIR)/nanoisa/file_flow.o: $(NANOISA_DIR)/file_indirect_flow.h $(NANOISA_DIR)/file_indirect_flow.inc

.PHONY: test-file-indirect-flow test-file-indirect-queries
test-file-indirect-flow: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	NANO_FILE_INDIRECT_FLOW_CC="$(CC)" NANO_FILE_INDIRECT_FLOW_CFLAGS="$(CFLAGS)" FILE_INDIRECT_FLOW_OBJECTS="$(filter-out $(OBJ_DIR)/nanoisa/file_flow.o $(OBJ_DIR)/nanoisa/service_file_nominal.o $(OBJ_DIR)/nanoisa/service_file_nominal_plan.o $(OBJ_DIR)/nsi_file_plan.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8)" FILE_INDIRECT_FLOW_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_file_indirect_flow

# I qualify all three nonexecuting layers in one Make invocation.
test-file-indirect-queries: test-file-indirect-targets test-file-indirect-flow test-file-indirect-hosted


.PHONY: test-file-cyclic-public test-file-cyclic-public-sanitize
test-file-cyclic-public: $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(FILE_CYCLIC_PRIVATE_PROVIDERS) $(NANOISA_UTF8)
	LSAN_OPTIONS= NANO_FILE_RUNTIME_CC="$(CC)" NANO_FILE_RUNTIME_CFLAGS="$(CFLAGS)" NANO_FILE_RUNTIME_SANITIZERS=0 FILE_RUNTIME_OBJECTS="$(FILE_RUNTIME_TEST_OBJECTS)" FILE_RUNTIME_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_file_cyclic_public
test-file-cyclic-public-sanitize: $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(FILE_CYCLIC_PRIVATE_PROVIDERS) $(NANOISA_UTF8)
	LSAN_OPTIONS= NANO_FILE_RUNTIME_CC="$(CC)" NANO_FILE_RUNTIME_CFLAGS="$(CFLAGS)" NANO_FILE_RUNTIME_SANITIZERS=1 FILE_RUNTIME_OBJECTS="$(FILE_RUNTIME_TEST_OBJECTS)" FILE_RUNTIME_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_file_cyclic_public
# I publish only through this explicit tool; default/install lists stay separate.
FILE_BINDING_PUBLISH_DIR = $(OBJ_DIR)/file-binding-publisher
FILE_BINDING_PUBLISH_NAMES = nsi_file_binding_main nsi_file_publish nsi_file_binding nsi_file_plan nsi cJSON utf8
FILE_BINDING_PUBLISH_OBJECTS = $(addprefix $(FILE_BINDING_PUBLISH_DIR)/,$(addsuffix .o,$(FILE_BINDING_PUBLISH_NAMES)))
FILE_BINDING_PUBLISH_HEADERS = $(addprefix $(SRC_DIR)/,nsi_file_publish.h nsi_file_binding.h nsi_binding.h nsi_binding_impl.inc nsi_file_plan.h nsi_service_catalog.h nsi_service_catalog_internal.h nsi_file_catalog.h nsi_cap.h nsi_internal.h nsi.h cJSON.h utf8.h)
.PHONY: nsi-file-binding
nsi-file-binding: $(BIN_DIR)/nsi-file-binding
$(BIN_DIR)/nsi-file-binding: $(FILE_BINDING_PUBLISH_OBJECTS) | $(BIN_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -o $@ $^ $(LDFLAGS)
$(FILE_BINDING_PUBLISH_DIR):
	mkdir -p "$@"
$(FILE_BINDING_PUBLISH_DIR)/%.o: $(SRC_DIR)/%.c $(FILE_BINDING_PUBLISH_HEADERS) | $(FILE_BINDING_PUBLISH_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -c "$<" -o "$@"

.PHONY: test-file-binding-publisher test-file-binding-publisher-sanitizers
test-file-binding-publisher:
	NANO_FILE_PUBLISH_CC="$(CC)" NANO_FILE_PUBLISH_CFLAGS="$(CFLAGS)" NANO_FILE_PUBLISH_LDFLAGS="$(LDFLAGS)" NANO_FILE_PUBLISH_SANITIZERS=0 python3 -m unittest -f -v tests.test_nsi_file_publish
test-file-binding-publisher-sanitizers:
	NANO_FILE_PUBLISH_CC="$(CC)" NANO_FILE_PUBLISH_CFLAGS="$(CFLAGS)" NANO_FILE_PUBLISH_LDFLAGS="$(LDFLAGS)" NANO_FILE_PUBLISH_SANITIZERS=1 python3 -m unittest -f -v tests.test_nsi_file_publish

# I rebuild the token ABI closure before paired lexer metadata qualification.
.PHONY: test-token-value-bytes test-token-value-bytes-sanitizers
test-token-value-bytes: bootstrap3
	NANO_TOKEN_CC="$(CC)" NANO_TOKEN_CFLAGS="$(CFLAGS)" NANO_TOKEN_SANITIZERS=0 python3 -m unittest -f -v tests.test_token_value_bytes
test-token-value-bytes-sanitizers:
	NANO_TOKEN_CC="$(CC)" NANO_TOKEN_CFLAGS="$(CFLAGS)" NANO_TOKEN_SANITIZERS=1 python3 -m unittest -f -v tests.test_token_value_bytes.TokenValueBytes.test_c_counts_decoder_and_bridges
# I require explicit real-engine/compiler/wheel selections for this private ABI.
.PHONY: test-portable-read-wasm
test-portable-read-wasm:
	python3 -m unittest -f -v tests.test_portable_read_wasm

# I keep the ordinary admission observer inside its own VM translation unit.
.PHONY: test-vm-ordinary-admission
test-vm-ordinary-admission: $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	ORDINARY_ADMISSION_CC='$(CC)' \
	ORDINARY_ADMISSION_OBJECTS='$(filter-out $(OBJ_DIR)/nanovm/vm.o,$(NANOVM_OBJECTS)) $(filter-out $(OBJ_DIR)/nanoisa/service_bindings_module.o,$(NANOISA_OBJECTS)) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)' \
	ORDINARY_ADMISSION_LDFLAGS='$(LDFLAGS)' \
	python3 -m unittest tests.test_vm_ordinary_admission

# I rebuild the owning query TU for the private indirect hosted conjunction.
$(OBJ_DIR)/nanoisa/file_flow.o: $(NANOISA_DIR)/file_indirect_hosted.h $(NANOISA_DIR)/file_indirect_hosted.inc

.PHONY: test-file-indirect-hosted
# I query copied indirect plans; no callable or service executes.
test-file-indirect-hosted: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	NANO_FILE_INDIRECT_HOSTED_CC="$(CC)" NANO_FILE_INDIRECT_HOSTED_CFLAGS="$(CFLAGS)" FILE_INDIRECT_HOSTED_OBJECTS="$(NANOISA_OBJECTS) $(NANOISA_UTF8)" FILE_INDIRECT_HOSTED_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_file_indirect_hosted

# I keep private array declaration decoding separate from public layout policy.
$(OBJ_DIR)/nanoisa/nvm_v2_layouts.o: $(NANOISA_DIR)/ownership_layouts_private.h

# I rebuild my shared reader for private array grammar changes.
$(OBJ_DIR)/nanoisa/ownership_contracts.o: $(NANOISA_DIR)/ordinary_array_authority.h $(NANOISA_DIR)/ownership_array_fields.inc $(NANOISA_DIR)/ordinary_array_authority.inc $(NANOISA_DIR)/ownership_layouts_private.h

# I exercise private constructors without exposing new production APIs.
.PHONY: test-affine-private-variants
test-affine-private-variants: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	AFFINE_VARIANTS_CC='$(CC)' AFFINE_VARIANTS_CFLAGS='$(CFLAGS)' \
	AFFINE_VARIANTS_OBJECTS='$(filter-out $(OBJ_DIR)/nanoisa/affine_state.o $(OBJ_DIR)/nanoisa/nvm_v2_layouts.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8)' \
	AFFINE_VARIANTS_LDFLAGS='$(LDFLAGS)' python3 -m unittest -v tests.test_affine_private_variants
# I rebuild the shared declaration owner for complete mixed copied facts.
$(OBJ_DIR)/nanoisa/ownership_contracts.o: $(NANOISA_DIR)/ownership_declaration_projection.h $(NANOISA_DIR)/ownership_declaration_projection.inc

.PHONY: test-ownership-declaration-projection
# I qualify copied mixed declarations, not executable admission.
test-ownership-declaration-projection: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	DECLARATION_CC="$(CC)" DECLARATION_CFLAGS="$(CFLAGS)" DECLARATION_OBJECTS="$(filter-out $(OBJ_DIR)/nanoisa/ownership_contracts.o $(OBJ_DIR)/nanoisa/nvm_v2_layouts.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8)" DECLARATION_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_ownership_declaration_projection

.PHONY: test-record-array-global-flow
# I qualify private path globals without executing bytecode or opening admission.
test-record-array-global-flow: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	RECORD_ARRAY_CC="$(CC)" RECORD_ARRAY_CFLAGS="$(CFLAGS)" RECORD_ARRAY_OBJECTS="$(NANOISA_OBJECTS) $(NANOISA_UTF8)" RECORD_ARRAY_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_record_array_global_flow

.PHONY: test-record-array-origins
# I inspect private mixed origins; this target never executes a module.
test-record-array-origins: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	RECORD_ARRAY_CC="$(CC)" RECORD_ARRAY_CFLAGS="$(CFLAGS)" RECORD_ARRAY_OBJECTS="$(NANOISA_OBJECTS) $(NANOISA_UTF8)" RECORD_ARRAY_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_record_array_origins

# I exercise raw byte conversion under both VM dispatch implementations.
.PHONY: test-cast-u8
test-cast-u8: $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	CAST_U8_CC="$(CC)" CAST_U8_CFLAGS="$(CFLAGS)" \
	CAST_U8_OBJECTS="$(filter-out $(OBJ_DIR)/nanovm/vm.o,$(NANOVM_OBJECTS)) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)" \
	CAST_U8_LDFLAGS="$(LDFLAGS)" python3 -m unittest -v tests.test_cast_u8

# I qualify private counted adapters without selecting mixed program execution.
.PHONY: test-mixed-counted-runtime
test-mixed-counted-runtime: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	MC_COUNTED_CC="$(CC)" MC_COUNTED_CFLAGS="$(CFLAGS)" RECORD_ARRAY_OBJECTS="$(NANOISA_OBJECTS) $(NANOISA_UTF8)" RECORD_ARRAY_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_mixed_counted_runtime

.PHONY: test-record-array-execution
# I prepare copied execution facts without opening a runtime route.
test-record-array-execution: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	RECORD_ARRAY_CC="$(CC)" RECORD_ARRAY_CFLAGS="$(CFLAGS)" RECORD_ARRAY_OBJECTS="$(NANOISA_OBJECTS) $(NANOISA_UTF8)" RECORD_ARRAY_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_record_array_execution

# I require fresh schema ABI products before actual paired service parser gates.
.PHONY: test-file-service-parser test-file-service-parser-sanitizers
test-file-service-parser: bootstrap3 nano_virt
	NANO_SERVICE_PARSER_CC="$(CC)" NANO_SERVICE_PARSER_CFLAGS="$(CFLAGS)" NANO_SERVICE_PARSER_LDFLAGS="$(LDFLAGS)" NANO_SERVICE_PARSER_OBJECTS="$(filter-out $(OBJ_DIR)/parser.o $(OBJ_DIR)/env.o $(OBJ_DIR)/nominal_types.o $(OBJ_DIR)/lexer.o $(OBJ_DIR)/utf8.o $(OBJ_DIR)/eval.o $(OBJ_DIR)/transpiler.o,$(sort $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(NANOVIRT_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS)))" python3 -m unittest -f -v tests.test_file_service_parser
test-file-service-parser-sanitizers: nano_virt
	NANO_SERVICE_PARSER_CC="$(CC)" NANO_SERVICE_PARSER_CFLAGS="$(CFLAGS)" NANO_SERVICE_PARSER_LDFLAGS="$(LDFLAGS)" NANO_SERVICE_PARSER_OBJECTS="$(filter-out $(OBJ_DIR)/parser.o $(OBJ_DIR)/env.o $(OBJ_DIR)/nominal_types.o $(OBJ_DIR)/lexer.o $(OBJ_DIR)/utf8.o $(OBJ_DIR)/eval.o $(OBJ_DIR)/transpiler.o,$(sort $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(NANOVIRT_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS)))" NANO_SERVICE_PARSER_SANITIZERS=1 python3 -m unittest -f -v tests.test_file_service_parser.FileServiceParser.test_c_ownership_and_refusal

.PHONY: test-record-array-vm
# I rebuild every VM-layout-dependent TU with the distinct private heap layout.
test-record-array-vm: $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	LSAN_OPTIONS= RECORD_ARRAY_VM_CC="$(CC)" RECORD_ARRAY_VM_CFLAGS="$(CFLAGS)" RECORD_ARRAY_VM_OBJECTS="$(sort $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS))" RECORD_ARRAY_VM_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_record_array_vm

.PHONY: test-native-mutable-record-arrays
test-native-mutable-record-arrays: nano_virt nano_vm nvm2c nvm2c-runtime
	python3 -m unittest tests.test_native_mutable_record_arrays

# I retain old entry points; all reporting uses GitHub Issues.
.PHONY: test-with-github test-github examples-github test-github-ci examples-github-ci test-with-mac test-mac examples-mac test-mac-ci examples-mac-ci
test-with-mac test-mac: test-with-github
examples-mac: examples-github
test-mac-ci: test-github-ci
examples-mac-ci: examples-github-ci

.PHONY: test-github-issues
test-github-issues:
	python3 -m unittest -v tests.test_github_issue_tracking

test-quick test-units: test-github-issues

# I retain checked contextual byte-array storage through both C producers.
.PHONY: test-byte-array-literals
test-byte-array-literals: $(COMPILER_C) nano_virt nano_vm
	python3 -m unittest -v tests.test_byte_array_literals
test-units: test-byte-array-literals

.PHONY: test-nanoisa-byte-arrays
test-nanoisa-byte-arrays: $(COMPILER_C) nano_vm nanoisa_dump
	python3 -m unittest -v tests.test_nanoisa_byte_arrays
test-units: test-nanoisa-byte-arrays

.PHONY: test-selfhost-opaque-imports
test-selfhost-opaque-imports: bootstrap3
	python3 -m unittest -v tests.test_selfhost_opaque_imports
test-units: test-selfhost-opaque-imports

.PHONY: test-selfhost-sqlite-artifacts
test-selfhost-sqlite-artifacts: bootstrap3 nano_virt nano_vm nanoisa_dump nvm2c nvm2c-runtime
	ASAN_OPTIONS=halt_on_error=1 python3 -m unittest -v tests.test_selfhost_sqlite_artifacts
test-units: test-selfhost-sqlite-artifacts

.PHONY: test-selfhost-json-artifacts
test-selfhost-json-artifacts: bootstrap3 nano_virt nano_vm nanoisa_dump nvm2c nvm2c-runtime
	ASAN_OPTIONS=halt_on_error=1 python3 -m unittest -v tests.test_selfhost_json_artifacts
test-units: test-selfhost-json-artifacts

.PHONY: test-native-byte-arrays
test-native-byte-arrays: nano_vm nanoisa_dump nvm2c
	ASAN_OPTIONS=halt_on_error=1 python3 -m unittest -v tests.test_native_byte_arrays
test-units: test-native-byte-arrays

.PHONY: test-native-nested-arrays
test-native-nested-arrays: nano_vm nanoisa_dump nvm2c
	ASAN_OPTIONS=halt_on_error=1 python3 -m unittest -v tests.test_native_nested_arrays
test-units: test-native-nested-arrays

.PHONY: test-native-record-field-transport
test-native-record-field-transport: nano_vm nanoisa_dump nvm2c
	ASAN_OPTIONS=halt_on_error=1 python3 -m unittest -v tests.test_native_record_field_transport
test-units: test-native-record-field-transport

.PHONY: test-native-array-identity
test-native-array-identity: nano_vm nanoisa_dump nvm2c
	CC="$(CC)" python3 -m unittest -v tests.test_native_array_identity
test-units: test-native-array-identity

.PHONY: test-selfhost-array-literal-context
test-selfhost-array-literal-context: $(BIN_DIR)/nanoc_c nano_vm nanoisa_dump nvm2c
	CC="$(CC)" python3 -m unittest -v tests.test_selfhost_array_literal_context
test-units: test-selfhost-array-literal-context

.PHONY: test-nanoisa-match-guards
test-nanoisa-match-guards: $(BIN_DIR)/nanoc_c nano_virt nano_vm nanoisa_dump nvm2c
	CC="$(CC)" python3 -m unittest -v tests.test_nanoisa_match_guards
test-units: test-nanoisa-match-guards

.PHONY: test-canonical-match-guards
test-canonical-match-guards: bootstrap3 nano_virt nano_vm nanoisa_dump nvm2c
	NANOLANG_GUARD_SAN_CC="$(CC)" python3 -m unittest -v tests.test_canonical_match_guards
test-units: test-canonical-match-guards

.PHONY: test-owned-union-runtime
test-units: test-owned-union-runtime
test-owned-union-runtime: $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) nano_vm nvm2c
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_owned_union_runtime tests/nanoisa/test_owned_union_runtime.c $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	$(CC) $(CFLAGS) -Dmalloc=owned_heap_malloc -Dcalloc=owned_heap_calloc -Drealloc=owned_heap_realloc -c src/nanovm/heap.c -o obj/test_owned_union_heap_alloc.o
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_owned_union_runtime_alloc tests/nanoisa/test_owned_union_runtime_alloc.c obj/test_owned_union_heap_alloc.o $(filter-out obj/nanovm/heap.o,$(NANOVM_OBJECTS)) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	./obj/test_owned_union_runtime_alloc
	python3 -m unittest -v tests.test_owned_union_runtime

.PHONY: test-owned-union-c-source
test-units: test-owned-union-c-source
test-owned-union-c-source: nano_virt nano_vm nvm2c
	python3 -m unittest -v tests.test_owned_union_c_source tests.test_owned_union_boundaries.UnionBoundaryC

.PHONY: test-owned-global-runtime
test-units: test-owned-global-runtime
test-owned-global-runtime: $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) nano_vm nvm2c
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_owned_global_runtime tests/nanoisa/test_owned_global_runtime.c $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	$(CC) $(CFLAGS) -Dmalloc=owned_heap_malloc -Dcalloc=owned_heap_calloc -Drealloc=owned_heap_realloc -c src/nanovm/heap.c -o obj/test_owned_global_heap_alloc.o
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o obj/test_owned_global_runtime_alloc tests/nanoisa/test_owned_global_runtime_alloc.c obj/test_owned_global_heap_alloc.o $(filter-out obj/nanovm/heap.o,$(NANOVM_OBJECTS)) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	./obj/test_owned_global_runtime_alloc
	python3 -m unittest -v tests.test_owned_global_runtime

.PHONY: test-owned-global-source
test-units: test-owned-global-source
test-owned-global-source: nano_virt nano_vm nvm2c
	python3 -m unittest -v tests.test_owned_global_source

.PHONY: test-owned-global-producer
test-owned-global-producer: nanoisa_emit nanoisa_dump nano_vm nvm2c
	python3 -m unittest -v tests.test_owned_global_producer
test-units: test-owned-global-producer

.PHONY: test-owned-global-installed
test-owned-global-installed: bootstrap nano_vm nvm2c
	python3 -m unittest -v tests.test_owned_global_installed
test-units: test-owned-global-installed

.PHONY: test-owned-union-producer test-owned-union-installed
test-owned-union-producer: nanoisa_emit nanoisa_dump nano_vm nvm2c
	python3 -m unittest -v tests.test_owned_union_producer tests.test_owned_union_boundaries.UnionBoundaryProducer
test-owned-union-installed: bootstrap nano_vm nvm2c
	python3 -m unittest -v tests.test_owned_union_installed tests.test_owned_union_boundaries.UnionBoundaryStage1 tests.test_owned_union_boundaries.UnionBoundaryStage2
test-units: test-owned-union-producer test-owned-union-installed

.PHONY: test-public-global-declarations
test-public-global-declarations: nano_virt nano_vm nvm2c bin/nano_aot_runtime.o
	python3 -m unittest -v tests.test_public_global_declarations

test-units: test-public-global-declarations

.PHONY: test-selfhost-imported-globals
test-selfhost-imported-globals: bootstrap nano_vm nvm2c bin/nano_aot_runtime.o
	python3 -m unittest -v tests.test_imported_globals

test-units: test-selfhost-imported-globals

.PHONY: test-cseed-global-identity
test-cseed-global-identity: nano_virt nano_vm nvm2c bin/nano_aot_runtime.o
	python3 -m unittest -v tests.test_cseed_global_identity

test-units: test-cseed-global-identity

.PHONY: test-cseed-imported-globals
test-cseed-imported-globals: nano_virt nano_vm nvm2c bin/nano_aot_runtime.o
	NANO_IMPORTED_GLOBAL_COMPILER=$(CURDIR)/bin/nano_virt python3 -m unittest -v tests.test_imported_globals

test-units: test-cseed-imported-globals

.PHONY: test-native-imported-constants
test-native-imported-constants: bin/nanoc_c
	python3 -m unittest -v tests.test_native_imported_constants

test-units: test-native-imported-constants

.PHONY: test-cseed-shadow-trace
test-cseed-shadow-trace: bin/nanoc_c
	python3 -m unittest -v tests.test_cseed_shadow_trace

test-units: test-cseed-shadow-trace

.PHONY: test-shadow-completion-observation
test-shadow-completion-observation: bin/nanoc_c bin/nano_virt
	@mkdir -p .test_output
	python3 -m unittest -v tests.test_shadow_completion_observation tests.test_cseed_shadow_trace tests.test_shadow_reap_deadline

test-units: test-shadow-completion-observation

.PHONY: test-native-record-globals test-selfhost-native-link-flags
test-native-record-globals: nano_vm nanoisa_dump nvm2c
	python3 -m unittest -v tests.test_native_record_globals

test-selfhost-native-link-flags: bootstrap nano_vm nvm2c
	python3 -m unittest -v tests.test_selfhost_native_link_flags

test-units: test-native-record-globals test-selfhost-native-link-flags

.PHONY: test-affine-ordinary-records
test-affine-ordinary-records: nano_vm nvm2c nanoisa_dump
	python3 -m unittest -v tests.test_affine_ordinary_records

test-units: test-affine-ordinary-records

.PHONY: test-file-source-snapshots test-file-source-snapshots-sanitize
test-file-source-snapshots:
	python3 -m unittest -v tests.test_file_source_snapshot
test-file-source-snapshots-sanitize:
	NANO_FILE_SNAPSHOT_SANITIZERS=1 python3 -m unittest -v tests.test_file_source_snapshot
test-units: test-file-source-snapshots

.PHONY: test-service-origins
$(OBJ_DIR)/test_service_origins: tests/test_service_origins.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -o $@ $< $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)

test-service-origins: $(OBJ_DIR)/test_service_origins nano_virt nano_vm bootstrap
	python3 -m unittest -v tests.test_service_origins

test-units: test-service-origins

.PHONY: test-file-source-inputs
test-file-source-inputs: bin/nanoc_c nano_virt nano_vm nvm2c bin/nanoisa bootstrap
	python3 -m unittest -v tests.test_file_source_inputs

test-units: test-file-source-inputs

.PHONY: test-service-inputs
test-service-inputs: nano_virt nano_vm bin/nanoisa nvm2c bootstrap
	python3 -m unittest -v tests.test_service_inputs

test-units: test-service-inputs

# I retain one strict companion provider closure for common and standalone users.
$(COMPILER_INPUT_ARCHIVE): $(COMPILER_INPUT_OBJECTS)
	@mkdir -p $(@D)
	$(AR) rcs $@ $(COMPILER_INPUT_OBJECTS)

.PHONY: test-c-service-inputs
test-c-service-inputs: bin/nanoc_c nano_virt $(OBJ_DIR)/test_service_origins
	python3 -m unittest -v tests.test_service_origins.ServiceOrigins.test_c_loader_canonical_origin_lifetime tests.test_c_service_inputs

test-units: test-c-service-inputs

.PHONY: test-c-service-inputs-sanitize
test-c-service-inputs-sanitize: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) $(SANITIZE_FLAGS) -fno-sanitize-recover=all -o $(OBJ_DIR)/test_service_inputs_sanitize tests/test_service_origins.c src/module.c src/env.c src/nanoisa/file_source_plan.c src/nanoisa/file_source_catalog.c src/nanoisa/file_source_snapshot.c src/nsi_websocket_binding.c src/nsi_websocket_plan.c src/nsi_socket_binding.c src/nsi_socket_plan.c src/nsi_file_binding.c src/nsi.c src/nsi_file_plan.c src/cJSON.c src/utf8.c $(filter-out $(COMPILER_INPUT_ARCHIVE) $(OBJ_DIR)/module.o $(OBJ_DIR)/env.o $(OBJ_DIR)/cJSON.o $(OBJ_DIR)/utf8.o,$(COMMON_OBJECTS)) $(RUNTIME_OBJECTS) $(LDFLAGS)
	NANO_C_SERVICE_ORIGIN_RUNNER="$(CURDIR)/$(OBJ_DIR)/test_service_inputs_sanitize" python3 -m unittest -v tests.test_service_origins.ServiceOrigins.test_c_loader_canonical_origin_lifetime

.PHONY: test-service-namespace
$(OBJ_DIR)/test_service_namespace: tests/test_service_namespace.c src/service_namespace.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -o $@ $< $(filter-out $(OBJ_DIR)/service_namespace.o,$(COMMON_OBJECTS)) $(RUNTIME_OBJECTS) $(LDFLAGS)
test-service-namespace: $(OBJ_DIR)/test_service_namespace bin/nanoc_c nano_virt
	python3 -m unittest -v tests.test_service_namespace

.PHONY: test-service-namespace-sanitize
test-service-namespace-sanitize: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) $(SANITIZE_FLAGS) -fno-sanitize-recover=all -o $(OBJ_DIR)/test_service_namespace_sanitize tests/test_service_namespace.c $(filter-out $(OBJ_DIR)/service_namespace.o,$(COMMON_OBJECTS)) $(RUNTIME_OBJECTS) $(LDFLAGS)
	NANO_C_SERVICE_NAMESPACE_RUNNER="$(CURDIR)/$(OBJ_DIR)/test_service_namespace_sanitize" python3 -m unittest -v tests.test_service_namespace.ServiceNamespace.test_graph_namespace_and_driver_refusals

$(OBJ_DIR)/test_service_bodies: tests/test_service_bodies.c src/service_bodies.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -o $@ $< $(filter-out $(OBJ_DIR)/service_bodies.o,$(COMMON_OBJECTS)) $(RUNTIME_OBJECTS) $(LDFLAGS)
.PHONY: test-service-bodies
test-service-bodies: $(OBJ_DIR)/test_service_bodies $(COMPILER_C) nano_virt nano_vm nvm2c nsi-file-binding
	python3 -m unittest -v tests.test_service_bodies

test-units: test-service-bodies

.PHONY: test-service-bodies-sanitize
test-service-bodies-sanitize: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(COMPILER_C) nano_virt nano_vm nvm2c nsi-file-binding
	$(CC) $(CFLAGS) $(SANITIZE_FLAGS) -fno-sanitize-recover=all -o $(OBJ_DIR)/test_service_bodies_sanitize tests/test_service_bodies.c src/parser.c $(filter-out $(OBJ_DIR)/service_bodies.o $(OBJ_DIR)/parser.o,$(COMMON_OBJECTS)) $(RUNTIME_OBJECTS) $(LDFLAGS)
	NANO_SERVICE_BODY_C_RUNNER="$(CURDIR)/$(OBJ_DIR)/test_service_bodies_sanitize" python3 -m unittest -v tests.test_service_bodies

$(OBJ_DIR)/test_service_ownership: tests/test_service_ownership.c src/service_ownership.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -o $@ $< $(filter-out $(OBJ_DIR)/service_ownership.o,$(COMMON_OBJECTS)) $(RUNTIME_OBJECTS) $(LDFLAGS)
.PHONY: test-service-ownership test-service-ownership-sanitize
test-service-ownership: $(OBJ_DIR)/test_service_ownership $(COMPILER_C) nano_virt nano_vm nvm2c nsi-file-binding
	python3 -m unittest -v tests.test_service_ownership
test-service-ownership-sanitize: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(COMPILER_C) nano_virt nano_vm nvm2c nsi-file-binding
	$(CC) $(CFLAGS) $(SANITIZE_FLAGS) -fno-sanitize-recover=all -o $(OBJ_DIR)/test_service_ownership_sanitize tests/test_service_ownership.c $(filter-out $(OBJ_DIR)/service_ownership.o,$(COMMON_OBJECTS)) $(RUNTIME_OBJECTS) $(LDFLAGS)
	NANO_SERVICE_OWNERSHIP_C_RUNNER="$(CURDIR)/$(OBJ_DIR)/test_service_ownership_sanitize" python3 -m unittest -v tests.test_service_ownership
test-units: test-service-ownership

$(OBJ_DIR)/test_service_lowering: tests/test_service_lowering.c src/service_lowering.c src/service_lowering.h src/runtime/service_shadows.c src/runtime/service_shadows.h $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(FILE_PUBLIC_LIBRARY) lib/libnano_socket_runtime.a lib/libnano_services_runtime.a lib/libnano_websocket_runtime.a
	$(CC) $(CFLAGS) -o $@ tests/test_service_lowering.c src/runtime/service_shadows.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(FILE_PUBLIC_LIBRARY) lib/libnano_socket_runtime.a lib/libnano_services_runtime.a lib/libnano_websocket_runtime.a $(LDFLAGS)
.PHONY: test-service-lowering
test-service-lowering: $(OBJ_DIR)/test_service_lowering
	python3 -m unittest -v tests.test_service_lowering

.PHONY: test-service-lowering-sanitize
$(OBJ_DIR)/test_service_lowering_sanitize: tests/test_service_lowering.c src/service_lowering.c src/service_lowering.h src/runtime/service_shadows.c src/runtime/service_shadows.h $(NANOISA_DIR)/file_flow.c $(NANOISA_DIR)/file_runtime.c $(NANOISA_DIR)/file_runtime_frames.inc $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(FILE_PUBLIC_LIBRARY) lib/libnano_socket_runtime.a lib/libnano_services_runtime.a lib/libnano_websocket_runtime.a
	$(CC) $(CFLAGS) $(SANITIZE_FLAGS) -fno-sanitize-recover=all -DNVM_FILE_PUBLIC_ENGINE -o $(OBJ_DIR)/test_service_lowering_sanitize tests/test_service_lowering.c src/runtime/service_shadows.c $(NANOISA_DIR)/file_flow.c $(NANOISA_DIR)/file_runtime.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(FILE_PUBLIC_LIBRARY) lib/libnano_socket_runtime.a lib/libnano_services_runtime.a lib/libnano_websocket_runtime.a $(LDFLAGS)
test-service-lowering-sanitize: $(OBJ_DIR)/test_service_lowering_sanitize
	NANO_SERVICE_LOWERING_RUNNER="$(CURDIR)/$(OBJ_DIR)/test_service_lowering_sanitize" python3 -m unittest -v tests.test_service_lowering

test-units: test-service-lowering

.PHONY: test-service-wire test-service-lowering-nano
test-service-wire: $(BIN_DIR)/nano_virt $(BIN_DIR)/nano_vm $(BIN_DIR)/nvm2c $(FILE_PUBLIC_LIBRARY)
	NANO_NATIVE_TEST_CC="$(CC)" python3 -m unittest -v tests.test_service_wire
test-service-lowering-nano: $(OBJ_DIR)/test_service_lowering $(BIN_DIR)/nano_virt $(BIN_DIR)/nano_vm $(BIN_DIR)/nvm2c $(FILE_PUBLIC_LIBRARY)
	NANO_NATIVE_TEST_CC="$(CC)" python3 -m unittest -v tests.test_service_lowering_nano

test-units: test-service-wire test-service-lowering-nano test-service-shadows

.PHONY: test-service-shadows
$(OBJ_DIR)/test_service_shadows: tests/test_service_shadows.c src/runtime/service_shadows.c src/runtime/service_shadows.h src/runtime/service_policy.h
	$(CC) $(CFLAGS) -o $@ tests/test_service_shadows.c src/runtime/service_shadows.c
test-service-shadows: $(OBJ_DIR)/test_service_shadows
	./$(OBJ_DIR)/test_service_shadows

.PHONY: test-service-drivers
test-service-drivers: $(COMPILER_C) $(BIN_DIR)/nano_virt $(BIN_DIR)/nano_vm
	NANO_NATIVE_TEST_CC="$(CC)" python3 -m unittest -v tests.test_service_drivers
test-units: test-service-drivers

.PHONY: test-service-drivers-sanitize
$(OBJ_DIR)/nano_virt_file_sanitize: src/nanovirt/main.c src/module.c src/service_driver.c src/service_lowering.c src/runtime/service_product.c src/runtime/service_policy.c src/runtime/service_shadows.c $(NANOVIRT_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(FILE_PUBLIC_LIBRARY) lib/libnano_socket_runtime.a lib/libnano_services_runtime.a lib/libnano_websocket_runtime.a
	$(CC) $(CFLAGS) $(SANITIZE_FLAGS) -fno-sanitize-recover=all -o $@ src/nanovirt/main.c src/module.c src/service_driver.c src/service_lowering.c src/runtime/service_product.c src/runtime/service_policy.c src/runtime/service_shadows.c $(NANOVIRT_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(filter-out $(OBJ_DIR)/module.o,$(COMMON_OBJECTS)) $(RUNTIME_OBJECTS) $(FILE_PUBLIC_LIBRARY) lib/libnano_socket_runtime.a lib/libnano_services_runtime.a lib/libnano_websocket_runtime.a $(LDFLAGS)
test-service-drivers-sanitize: $(OBJ_DIR)/nano_virt_file_sanitize $(COMPILER_C) $(BIN_DIR)/nano_vm
	NANO_SERVICE_DRIVER_VIRT="$(CURDIR)/$(OBJ_DIR)/nano_virt_file_sanitize" NANO_NATIVE_TEST_CC="$(CC)" python3 -m unittest -v tests.test_service_drivers

.PHONY: test-file-product-bridge
$(OBJ_DIR)/test_file_product_bridge: tests/test_file_product_bridge.c modules/file_product/file_product.c modules/file_product/file_product.h src/runtime/service_product.h
	$(CC) $(CFLAGS) -o $@ tests/test_file_product_bridge.c
test-file-product-bridge: $(OBJ_DIR)/test_file_product_bridge
	./$(OBJ_DIR)/test_file_product_bridge
test-units: test-file-product-bridge

.PHONY: test-nano-service-driver
test-nano-service-driver: bootstrap3 $(FILE_PUBLIC_LIBRARY) lib/libnano_socket_runtime.a lib/libnano_services_runtime.a lib/libnano_websocket_runtime.a
	$(MAKE) -f Makefile.gnu CC="$(CC)" PREFIX="$(MIXED_SERVICE_TEST_PREFIX)" install-services-public-runtime
	@set -e; for generation in 1 2; do \
	  NANO_FILE_DRIVER_MODULE="$(CURDIR)/$(BIN_DIR)/nanoc_stage$${generation}.nvm" NANO_FILE_DRIVER_NATIVE="$(CURDIR)/$(BIN_DIR)/nanoc_stage$${generation}" NANO_NATIVE_TEST_CC="$(CC)" python3 -m unittest -v tests.test_nano_service_driver.NanoServiceDriver; \
	  NANO_TCP_DRIVER_MODULE="$(CURDIR)/$(BIN_DIR)/nanoc_stage$${generation}.nvm" NANO_TCP_DRIVER_NATIVE="$(CURDIR)/$(BIN_DIR)/nanoc_stage$${generation}" NANO_NATIVE_TEST_CC="$(CC)" python3 -m unittest -v tests.test_socket_service_drivers.SocketServiceDrivers; \
	  NANO_TCP_DRIVER_MODULE="$(CURDIR)/$(BIN_DIR)/nanoc_stage$${generation}.nvm" NANO_TCP_DRIVER_NATIVE="$(CURDIR)/$(BIN_DIR)/nanoc_stage$${generation}" NANO_MIXED_INSTALL_PREFIX="$(MIXED_SERVICE_TEST_PREFIX)" NANO_NATIVE_TEST_CC="$(CC)" python3 -m unittest -v tests.test_mixed_service_drivers.MixedServiceDrivers; \
	  NANO_WEBSOCKET_DRIVER_MODULE="$(CURDIR)/$(BIN_DIR)/nanoc_stage$${generation}.nvm" NANO_WEBSOCKET_DRIVER_NATIVE="$(CURDIR)/$(BIN_DIR)/nanoc_stage$${generation}" NANO_NATIVE_TEST_CC="$(CC)" python3 -m unittest -v tests.test_websocket_service_drivers tests.test_websocket_service_network tests.test_mixed_websocket_source.MixedWebSocketProducts; \
	done

$(OBJ_DIR)/nvm2c_artifact_sanitize: $(NANOISA_DIR)/nvm2c.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(NVM2C_MAIN_OBJECT) $(FILE_CLI_OBJECT) $(FILE_PUBLIC_LIBRARY) lib/libnano_socket_runtime.a lib/libnano_services_runtime.a lib/libnano_websocket_runtime.a
	$(CC) $(CFLAGS) $(SANITIZE_FLAGS) -fno-sanitize-recover=all -o $@ $(NANOISA_DIR)/nvm2c.c $(filter-out $(OBJ_DIR)/nanoisa/nvm2c.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8) $(NVM2C_MAIN_OBJECT) $(FILE_CLI_OBJECT) $(FILE_PUBLIC_LIBRARY) lib/libnano_socket_runtime.a lib/libnano_services_runtime.a lib/libnano_websocket_runtime.a $(LDFLAGS)

$(OBJ_DIR)/nanovm/file_indirect_public_vm.o: $(SRC_DIR)/nanovm/file_vm_indirect_engine.inc $(NANOISA_DIR)/file_indirect_dispatch.inc
$(OBJ_DIR)/nanoisa/file_indirect_public_native.o: $(NANOISA_DIR)/file_indirect_native_emit.inc $(NANOISA_DIR)/file_indirect_dispatch.inc

.PHONY: install-file-public-runtime
install-file-public-runtime: file-public-runtime
	install -d "$(PREFIX)/lib"
	install -m 644 "$(FILE_PUBLIC_LIBRARY)" "$(PREFIX)/lib/libnano_file_runtime.a"
	@set -e; for header in $(FILE_PUBLIC_HEADERS); do \
		install -d "$(PREFIX)/include/nanolang/file/$$(dirname "$$header")"; \
		install -m 644 "$(SRC_DIR)/$$header" "$(PREFIX)/include/nanolang/file/$$header"; \
	done

.PHONY: test-file-indirect-public test-file-indirect-public-sanitize
test-file-indirect-public: $(BIN_DIR)/nano_vm $(BIN_DIR)/nvm2c $(FILE_PUBLIC_LIBRARY) $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(FILE_CYCLIC_PRIVATE_PROVIDERS) $(NANOISA_UTF8)
	LSAN_OPTIONS= NANO_FILE_RUNTIME_CC="$(CC)" NANO_FILE_RUNTIME_CFLAGS="$(CFLAGS)" NANO_FILE_RUNTIME_SANITIZERS=0 FILE_RUNTIME_OBJECTS="$(FILE_RUNTIME_TEST_OBJECTS)" FILE_INDIRECT_NATIVE_LINK_OBJECTS="$(FILE_CYCLIC_PRIVATE_PROVIDERS) $(NANOISA_UTF8)" FILE_RUNTIME_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_file_indirect_public
test-file-indirect-public-sanitize: $(BIN_DIR)/nano_vm $(BIN_DIR)/nvm2c $(FILE_PUBLIC_LIBRARY) $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(FILE_CYCLIC_PRIVATE_PROVIDERS) $(NANOISA_UTF8)
	LSAN_OPTIONS= NANO_FILE_RUNTIME_CC="$(CC)" NANO_FILE_RUNTIME_CFLAGS="$(CFLAGS)" NANO_FILE_RUNTIME_SANITIZERS=1 FILE_RUNTIME_OBJECTS="$(FILE_RUNTIME_TEST_OBJECTS)" FILE_INDIRECT_NATIVE_LINK_OBJECTS="$(FILE_CYCLIC_PRIVATE_PROVIDERS) $(NANOISA_UTF8)" FILE_RUNTIME_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_file_indirect_public

.PHONY: test-nsi-socket-binding
test-nsi-socket-binding:
	NANO_FILE_BINDING_CC="$(CC)" NANO_FILE_BINDING_CFLAGS="$(CFLAGS)" NANO_FILE_BINDING_LDFLAGS="$(LDFLAGS)" python3 -m unittest tests.test_nsi_socket_binding

test-units: test-nsi-socket-binding

# I compare TCP body/ownership facts before admitting its wire/runtime profile.
.PHONY: test-socket-service-source
test-socket-service-source: $(OBJ_DIR)/test_service_bodies $(OBJ_DIR)/test_service_ownership $(COMPILER_C) nano_virt nano_vm nvm2c
	NANO_NATIVE_TEST_CC="$(CC)" python3 -m unittest -v tests.test_socket_service_source

test-units: test-socket-service-source

# I rebuild both exact nominal validators when their shared engine changes.
$(OBJ_DIR)/nanoisa/service_file_nominal.o $(OBJ_DIR)/nanoisa/service_socket_nominal.o: src/nanoisa/service_nominal_codec.inc src/nanoisa/service_file_nominal_config.h src/nanoisa/service_socket_nominal_config.h
$(OBJ_DIR)/nanoisa/service_file_nominal_plan.o $(OBJ_DIR)/nanoisa/service_socket_nominal_plan.o: src/nanoisa/service_nominal_plan.inc src/nanoisa/service_file_nominal_config.h src/nanoisa/service_socket_nominal_config.h

.PHONY: test-socket-nominal
# I exercise the TCP map with sanitizers and both linked/allocation-failure modes.
test-socket-nominal: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	NANO_SOCKET_NOMINAL_CC="$(CC)" SOCKET_NOMINAL_OBJECTS="$(NANOISA_OBJECTS) $(NANOISA_UTF8)" SOCKET_NOMINAL_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_socket_nominal

test-units: test-socket-nominal

.PHONY: test-websocket-nominal
test-websocket-nominal:
	@mkdir -p $(OBJ_DIR)
	$(CC) $(CFLAGS) -std=c11 -D_DEFAULT_SOURCE -Wall -Wextra -Werror -DNOMINAL_INSTRUMENT tests/nanoisa/test_websocket_nominal.c src/nanoisa/service_websocket_nominal.c src/nanoisa/service_file_nominal.c src/nanoisa/service_socket_nominal.c src/nanoisa/nvm_v2_cursor.c src/nsi_websocket_plan.c -o $(OBJ_DIR)/test_websocket_nominal_instrumented $(LDFLAGS)
	@$(OBJ_DIR)/test_websocket_nominal_instrumented
	$(CC) $(CFLAGS) -std=c11 -D_DEFAULT_SOURCE -Wall -Wextra -Werror tests/nanoisa/test_websocket_nominal.c src/nanoisa/service_websocket_nominal.c src/nanoisa/service_websocket_nominal_plan.c src/nanoisa/service_file_nominal.c src/nanoisa/service_socket_nominal.c src/nanoisa/nvm_v2_cursor.c src/nsi_websocket_plan.c -o $(OBJ_DIR)/test_websocket_nominal_linked $(LDFLAGS)
	@$(OBJ_DIR)/test_websocket_nominal_linked

test-units: test-websocket-nominal

.PHONY: test-websocket-flow
test-websocket-flow: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	@mkdir -p $(OBJ_DIR)
	$(CC) $(CFLAGS) -std=c11 -Wall -Wextra -Werror tests/nanoisa/test_websocket_flow.c src/nanoisa/websocket_flow.c src/nanoisa/service_websocket_nominal.c src/nanoisa/service_websocket_nominal_plan.c src/nsi_websocket_plan.c src/nanoisa/websocket_codec.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) -o $(OBJ_DIR)/test_websocket_flow $(LDFLAGS)
	@$(OBJ_DIR)/test_websocket_flow
	$(CC) $(CFLAGS) -std=c11 -Wall -Wextra -Werror -DFLOW_INSTRUMENT tests/nanoisa/test_websocket_flow.c src/nanoisa/service_websocket_nominal.c src/nanoisa/service_websocket_nominal_plan.c src/nsi_websocket_plan.c src/nanoisa/websocket_codec.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) -o $(OBJ_DIR)/test_websocket_flow_instrumented $(LDFLAGS)
	@$(OBJ_DIR)/test_websocket_flow_instrumented

test-units: test-websocket-flow test-websocket-body

.PHONY: test-websocket-body
test-websocket-body: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	@mkdir -p $(OBJ_DIR)
	$(CC) $(CFLAGS) -std=c11 -Wall -Wextra -Werror tests/nanoisa/test_websocket_body.c src/nanoisa/websocket_flow.c src/nanoisa/service_websocket_nominal.c src/nanoisa/service_websocket_nominal_plan.c src/nsi_websocket_plan.c src/nanoisa/websocket_codec.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) -o $(OBJ_DIR)/test_websocket_body $(LDFLAGS)
	@$(OBJ_DIR)/test_websocket_body
	$(CC) $(CFLAGS) -std=c11 -Wall -Wextra -Werror -DFLOW_INSTRUMENT tests/nanoisa/test_websocket_body.c src/nanoisa/service_websocket_nominal.c src/nanoisa/service_websocket_nominal_plan.c src/nsi_websocket_plan.c src/nanoisa/websocket_codec.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) -o $(OBJ_DIR)/test_websocket_body_instrumented $(LDFLAGS)
	@$(OBJ_DIR)/test_websocket_body_instrumented



.PHONY: test-websocket-hosted
test-websocket-hosted: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	@mkdir -p $(OBJ_DIR)
	$(CC) $(CFLAGS) -std=c11 -Wall -Wextra -Werror tests/nanoisa/test_websocket_hosted.c src/nanoisa/websocket_flow.c src/nanoisa/service_websocket_nominal.c src/nanoisa/service_websocket_nominal_plan.c src/nsi_websocket_plan.c src/nanoisa/websocket_codec.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) -o $(OBJ_DIR)/test_websocket_hosted $(LDFLAGS)
	@$(OBJ_DIR)/test_websocket_hosted
	$(CC) $(CFLAGS) -std=c11 -Wall -Wextra -Werror -DFLOW_INSTRUMENT tests/nanoisa/test_websocket_hosted.c src/nanoisa/service_websocket_nominal.c src/nanoisa/service_websocket_nominal_plan.c src/nsi_websocket_plan.c src/nanoisa/websocket_codec.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) -o $(OBJ_DIR)/test_websocket_hosted_instrumented $(LDFLAGS)
	@$(OBJ_DIR)/test_websocket_hosted_instrumented



test-units: test-websocket-hosted

.PHONY: test-websocket-runtime
test-websocket-runtime: $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(BIN_DIR)/nano-resolver
	$(CC) $(CFLAGS) -std=c11 -D_GNU_SOURCE -Wall -Wextra -Werror tests/nanoisa/test_websocket_runtime.c src/nanoisa/websocket_flow.c src/nanoisa/websocket_codec.c src/nanoisa/service_websocket_nominal.c src/nanoisa/service_websocket_nominal_plan.c src/nsi_websocket_plan.c src/nsi_websocket_values.c src/nsi_websocket_transport.c src/nsi_websocket_protocol.c src/nsi_socket.c src/nsi_socket_resolver.c src/nsi_cap.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS) src/nanoisa/websocket_runtime.c -o $(OBJ_DIR)/test_websocket_runtime
	NANO_WEBSOCKET_RUNTIME=$(abspath $(OBJ_DIR)/test_websocket_runtime) python3 -m unittest -v tests.test_websocket_runtime
	$(CC) $(CFLAGS) -std=c11 -D_GNU_SOURCE -Wall -Wextra -Werror tests/nanoisa/test_websocket_runtime.c src/nanoisa/websocket_flow.c src/nanoisa/websocket_codec.c src/nanoisa/service_websocket_nominal.c src/nanoisa/service_websocket_nominal_plan.c src/nsi_websocket_plan.c src/nsi_websocket_values.c src/nsi_websocket_transport.c src/nsi_websocket_protocol.c src/nsi_socket.c src/nsi_socket_resolver.c src/nsi_cap.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS) -DWS_RUNTIME_INSTRUMENT -o $(OBJ_DIR)/test_websocket_runtime_instrumented
	NANO_WEBSOCKET_RUNTIME=$(abspath $(OBJ_DIR)/test_websocket_runtime_instrumented) python3 -m unittest -v tests.test_websocket_runtime

test-units: test-websocket-runtime

.PHONY: test-websocket-dispatch
test-websocket-dispatch: $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(BIN_DIR)/nano-resolver
	NANO_WEBSOCKET_CC="$(CC)" NANO_WEBSOCKET_CFLAGS="$(CFLAGS)" WEBSOCKET_DISPATCH_OBJECTS="$(NANOISA_OBJECTS) $(NANOISA_UTF8)" WEBSOCKET_DISPATCH_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_websocket_dispatch

test-units: test-websocket-dispatch

.PHONY: test-websocket-nominal-boundary
test-websocket-nominal-boundary: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	$(CC) $(CFLAGS) -std=c11 -D_DEFAULT_SOURCE -Wall -Wextra -Werror -DNOMINAL_PUBLIC_TEST tests/nanoisa/test_websocket_nominal.c src/nanoisa/service_websocket_nominal.c src/nanoisa/service_websocket_nominal_plan.c src/nsi_websocket_plan.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS) -o $(OBJ_DIR)/test_websocket_nominal_boundary
	@$(OBJ_DIR)/test_websocket_nominal_boundary

test-units: test-websocket-nominal-boundary

$(OBJ_DIR)/nanoisa/file_flow.o: src/nanoisa/service_flow.inc src/nanoisa/file_flow_config.h src/nanoisa/service_file_nominal_config.h

.PHONY: test-socket-flow
test-socket-flow: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	NANO_SOCKET_FLOW_CC="$(CC)" SOCKET_FLOW_OBJECTS="$(NANOISA_OBJECTS) $(NANOISA_UTF8)" SOCKET_FLOW_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_socket_flow

test-units: test-socket-flow

$(OBJ_DIR)/nanoisa/file_flow.o: src/nanoisa/service_code.inc src/nanoisa/service_body.inc

.PHONY: test-socket-code
test-socket-code: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	NANO_SOCKET_CODE_CC="$(CC)" SOCKET_CODE_OBJECTS="$(NANOISA_OBJECTS) $(NANOISA_UTF8)" SOCKET_CODE_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_socket_code

test-units: test-socket-code

.PHONY: test-socket-body
test-socket-body: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	NANO_SOCKET_BODY_CC="$(CC)" SOCKET_BODY_OBJECTS="$(NANOISA_OBJECTS) $(NANOISA_UTF8)" SOCKET_BODY_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_socket_body

test-units: test-socket-body

.PHONY: test-socket-nominal-module
test-socket-nominal-module: $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) nvm2llvm nvm2hl nvm2c
	NANO_SERVICE_MODULE_TEST_CC="$(CC)" SERVICE_MODULE_OBJECTS="$(OBJ_DIR)/nanoisa/nvm2llvm.o $(SERVICE_MODULE_TEST_PROVIDERS)" SERVICE_MODULE_LDFLAGS="$(SERVICE_MODULE_TEST_LIBRARIES) $(LDFLAGS)" python3 -m unittest -f -v tests.test_socket_nominal_module

test-units: test-socket-nominal-module

$(OBJ_DIR)/nanoisa/file_flow.o: src/nanoisa/service_hosted.inc src/nanoisa/service_cyclic.inc src/nanoisa/service_cyclic_hosted.inc src/nanoisa/service_indirect_targets.inc src/nanoisa/service_indirect_flow.inc src/nanoisa/service_indirect_hosted.inc

.PHONY: test-socket-hosted
test-socket-hosted: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	NANO_SOCKET_HOSTED_CC="$(CC)" SOCKET_HOSTED_OBJECTS="$(NANOISA_OBJECTS) $(NANOISA_UTF8)" SOCKET_HOSTED_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_socket_hosted

test-units: test-socket-hosted

# I rebuild both private carriers when shared protocol or value adapters change.
$(OBJ_DIR)/nanoisa/file_runtime.o $(OBJ_DIR)/nanoisa/file_runtime_public.o $(OBJ_DIR)/nanoisa/socket_runtime.o: $(wildcard $(NANOISA_DIR)/service_*runtime*.inc) $(NANOISA_DIR)/file_runtime_config.h $(NANOISA_DIR)/file_runtime_values.inc $(NANOISA_DIR)/socket_runtime_config.h $(NANOISA_DIR)/socket_runtime_values.inc

.PHONY: test-socket-runtime
test-socket-runtime: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	NANO_SOCKET_RUNTIME_CC="$(CC)" SOCKET_RUNTIME_OBJECTS="$(NANOISA_OBJECTS) $(NANOISA_UTF8)" SOCKET_RUNTIME_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_socket_runtime

test-units: test-socket-runtime

$(OBJ_DIR)/nanovm/file_indirect_public_vm.o: $(SRC_DIR)/nanovm/service_vm_indirect_engine.inc $(NANOISA_DIR)/service_indirect_dispatch.inc $(NANOISA_DIR)/file_dispatch_config.h
$(OBJ_DIR)/nanoisa/file_indirect_public_native.o: $(NANOISA_DIR)/service_indirect_native_emit.inc $(NANOISA_DIR)/service_indirect_dispatch.inc $(NANOISA_DIR)/file_dispatch_config.h
.PHONY: test-socket-dispatch
test-socket-dispatch: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	NANO_SOCKET_DISPATCH_CC="$(CC)" SOCKET_DISPATCH_OBJECTS="$(NANOISA_OBJECTS) $(NANOISA_UTF8)" SOCKET_DISPATCH_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_socket_dispatch

test-units: test-socket-dispatch

# I package explicit TCP policy, checked execution and generated-native providers.
SOCKET_PUBLIC_LIBRARY = lib/libnano_socket_runtime.a
SOCKET_PUBLIC_STEMS = $(FILE_PUBLIC_QUERY_STEMS) nanoisa/socket_runtime \
 nanoisa/file_host_grant nanoisa/socket_host_grant nanoisa/socket_indirect_public_native \
 nanoisa/socket_indirect_public_abi nanovm/socket_indirect_public_vm nsi_cap nsi_socket nsi_socket_values
SOCKET_PUBLIC_OBJECTS = $(addprefix $(OBJ_DIR)/,$(addsuffix .o,$(SOCKET_PUBLIC_STEMS)))
SOCKET_PUBLIC_HEADERS = nanoisa/generated_schema.h \
 nanoisa/isa.h \
 nanoisa/nvm_format.h \
 nanoisa/nvm_format_v2.h \
 nanoisa/nvm_v2_sections.h \
 nanoisa/service_bindings.h \
 nanoisa/service_socket_nominal.h \
 nanoisa/socket_body.h \
 nanoisa/socket_code.h \
 nanoisa/socket_cyclic.h \
 nanoisa/socket_flow.h \
 nanoisa/socket_host_grant.h \
 nanoisa/socket_host_grant_internal.h \
 nanoisa/socket_hosted.h \
 nanoisa/socket_indirect_flow.h \
 nanoisa/socket_indirect_hosted.h \
 nanoisa/socket_indirect_native_abi.h \
 nanoisa/socket_indirect_native_public.h \
 nanoisa/socket_indirect_public.h \
 nanoisa/socket_indirect_public_internal.h \
 nanoisa/socket_indirect_report.h \
 nanoisa/socket_indirect_runtime.h \
 nanoisa/socket_indirect_targets.h \
 nanoisa/socket_public.h \
 nanoisa/socket_public_internal.h \
 nanoisa/socket_runtime.h \
 nanoisa/socket_runtime_frames.h \
 nsi_cap.h \
 nsi_socket.h \
 nsi_socket_values.h
.PHONY: socket-public-runtime install-socket-public-runtime
socket-public-runtime: $(SOCKET_PUBLIC_LIBRARY) $(addprefix $(SRC_DIR)/,$(SOCKET_PUBLIC_HEADERS))
$(SOCKET_PUBLIC_OBJECTS): $(addprefix $(SRC_DIR)/,$(SOCKET_PUBLIC_HEADERS))
$(SOCKET_PUBLIC_LIBRARY): $(SOCKET_PUBLIC_OBJECTS) Makefile.gnu
	@mkdir -p "$(@D)"
	@set -e; socket_archive_dir=$$(mktemp -d "$(@D)/.socket-runtime.XXXXXX"); \
	trap 'rm -rf "$$socket_archive_dir"' EXIT; \
	$(AR) rcs "$$socket_archive_dir/runtime.a" $(SOCKET_PUBLIC_OBJECTS); \
	mv "$$socket_archive_dir/runtime.a" "$@"
$(OBJ_DIR)/nanovm/socket_indirect_public_vm.o: $(SRC_DIR)/nanovm/socket_vm_indirect_engine.inc $(SRC_DIR)/nanovm/service_vm_indirect_engine.inc $(NANOISA_DIR)/service_indirect_dispatch.inc $(NANOISA_DIR)/socket_dispatch_config.h
$(OBJ_DIR)/nanoisa/socket_indirect_public_native.o: $(NANOISA_DIR)/socket_indirect_native_emit.inc $(NANOISA_DIR)/service_indirect_native_emit.inc $(NANOISA_DIR)/service_indirect_dispatch.inc $(NANOISA_DIR)/socket_dispatch_config.h
install-socket-public-runtime: socket-public-runtime
	install -d "$(PREFIX)/lib"
	install -m 644 "$(SOCKET_PUBLIC_LIBRARY)" "$(PREFIX)/lib/libnano_socket_runtime.a"
	@set -e; for header in $(SOCKET_PUBLIC_HEADERS); do \
		install -d "$(PREFIX)/include/nanolang/socket/$$(dirname "$$header")"; \
		install -m 644 "$(SRC_DIR)/$$header" "$(PREFIX)/include/nanolang/socket/$$header"; \
	done

SOCKET_PUBLIC_TEST_PREFIX ?= $(CURDIR)/obj/socket-public-test-install
.PHONY: test-socket-public
test-socket-public: $(NANOISA_OBJECTS) $(NANOISA_UTF8) socket-public-runtime
	$(MAKE) -f Makefile.gnu CC="$(CC)" PREFIX="$(SOCKET_PUBLIC_TEST_PREFIX)" install-socket-public-runtime
	NANO_SOCKET_DISPATCH_CC="$(CC)" SOCKET_DISPATCH_OBJECTS="$(NANOISA_OBJECTS) $(NANOISA_UTF8)" SOCKET_DISPATCH_LDFLAGS="$(LDFLAGS)" SOCKET_PUBLIC_TEST_PREFIX="$(SOCKET_PUBLIC_TEST_PREFIX)" python3 -m unittest -f -v tests.test_socket_public

test-units: test-socket-public

.PHONY: test-socket-service-drivers
test-socket-service-drivers: $(COMPILER_C) $(BIN_DIR)/nano_virt $(BIN_DIR)/nano_vm $(BIN_DIR)/nvm2c
	NANO_NATIVE_TEST_CC="$(CC)" python3 -m unittest -f -v tests.test_socket_service_drivers

test-units: test-socket-service-drivers

.PHONY: test-multi-nominal
test-multi-nominal: $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	NANO_SERVICE_MODULE_TEST_CC="$(CC)" SERVICE_MODULE_OBJECTS="$(SERVICE_MODULE_TEST_PROVIDERS)" SERVICE_MODULE_LDFLAGS="$(SERVICE_MODULE_TEST_LIBRARIES) $(LDFLAGS)" python3 -m unittest -v tests.test_multi_nominal

test-units: test-multi-nominal

$(OBJ_DIR)/nanoisa/file_flow.o $(OBJ_DIR)/nanoisa/socket_flow.o $(OBJ_DIR)/nanoisa/services_flow.o: src/nanoisa/service_flow_catalog.inc
$(OBJ_DIR)/nanoisa/services_flow.o: $(wildcard src/nanoisa/service_*.inc) $(wildcard src/nanoisa/services_*.h)

.PHONY: test-services-flow
test-services-flow: lib/libnano_services_runtime.a $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	NANO_SERVICE_MODULE_TEST_CC="$(CC)" SERVICE_MODULE_OBJECTS="$(SERVICE_MODULE_TEST_PROVIDERS)" SERVICE_MODULE_LDFLAGS="$(SERVICE_MODULE_TEST_LIBRARIES) $(LDFLAGS)" python3 -m unittest -v tests.test_services_flow

test-units: test-services-flow

.PHONY: test-services-values
test-services-values:
	CC="$(CC)" python3 -m unittest tests.test_services_values -v

test-units: test-services-values

# I rebuild every catalog consumer when shared runtime/dispatch contracts change.
$(OBJ_DIR)/nanoisa/file_runtime.o $(OBJ_DIR)/nanoisa/socket_runtime.o $(OBJ_DIR)/nanoisa/services_runtime.o: src/nanoisa/service_runtime_catalog.inc
$(OBJ_DIR)/nanoisa/services_runtime.o: $(wildcard src/nanoisa/service_*runtime*.inc) $(wildcard src/nanoisa/services_*.h) src/nanoisa/services_runtime_values.inc
$(OBJ_DIR)/nanovm/file_indirect_public_vm.o $(OBJ_DIR)/nanovm/socket_indirect_public_vm.o $(OBJ_DIR)/nanoisa/file_indirect_public_native.o $(OBJ_DIR)/nanoisa/socket_indirect_public_native.o: src/nanoisa/service_dispatch_catalog.inc
.PHONY: test-services-dispatch
test-services-dispatch: $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	NANO_SOCKET_DISPATCH_CC="$(CC)" SOCKET_DISPATCH_OBJECTS="$(NANOISA_OBJECTS) $(NANOISA_UTF8)" SOCKET_DISPATCH_LDFLAGS="$(LDFLAGS)" SERVICES_VM_OBJECTS="$(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)" python3 -m unittest -f -v tests.test_services_dispatch

test-units: test-services-dispatch

SERVICES_PUBLIC_HEADERS = nanoisa/generated_schema.h nanoisa/isa.h nanoisa/nvm_format.h nanoisa/nvm_format_v2.h nanoisa/nvm_v2_sections.h nanoisa/service_bindings.h nanoisa/service_multi_nominal.h nanoisa/services_body.h nanoisa/services_code.h nanoisa/services_cyclic.h nanoisa/services_flow.h nanoisa/services_host_grant.h nanoisa/services_host_grant_internal.h nanoisa/services_hosted.h nanoisa/services_indirect_flow.h nanoisa/services_indirect_hosted.h nanoisa/services_indirect_native_abi.h nanoisa/services_indirect_native_public.h nanoisa/services_indirect_public.h nanoisa/services_indirect_public_internal.h nanoisa/services_indirect_report.h nanoisa/services_indirect_runtime.h nanoisa/services_indirect_targets.h nanoisa/services_nominal.h nanoisa/services_public.h nanoisa/services_public_internal.h nanoisa/services_runtime.h nanoisa/services_runtime_frames.h nsi.h nsi_cap.h nsi_file.h nsi_file_catalog.h nsi_file_plan.h nsi_file_values.h nsi_service_catalog.h nsi_services_values.h nsi_socket.h nsi_socket_plan.h nsi_socket_values.h nsi_websocket_values.h nsi_websocket_transport.h
# I package the mixed runtime with its single shared public-call gate.
SERVICES_PUBLIC_LIBRARY = lib/libnano_services_runtime.a
SERVICES_PUBLIC_STEMS = $(FILE_PUBLIC_QUERY_STEMS) runtime/service_policy nanoisa/services_runtime \
 nanoisa/file_host_grant nanoisa/services_host_grant nanoisa/services_indirect_public_native \
 nanoisa/services_indirect_public_abi nanovm/services_indirect_public_vm nsi_cap nsi_file nsi_file_values nsi_socket nsi_socket_values nsi_services_values \
 nsi_websocket_values nsi_websocket_transport nsi_websocket_protocol nsi_socket_resolver utf8
SERVICES_PUBLIC_OBJECTS = $(addprefix $(OBJ_DIR)/,$(addsuffix .o,$(SERVICES_PUBLIC_STEMS)))
.PHONY: services-public-runtime install-services-public-runtime
services-public-runtime: $(SERVICES_PUBLIC_LIBRARY) $(addprefix $(SRC_DIR)/,$(SERVICES_PUBLIC_HEADERS))
$(SERVICES_PUBLIC_OBJECTS): $(addprefix $(SRC_DIR)/,$(SERVICES_PUBLIC_HEADERS))
$(SERVICES_PUBLIC_LIBRARY): $(SERVICES_PUBLIC_OBJECTS) Makefile.gnu
	@mkdir -p "$(@D)"
	@set -e; services_archive_dir=$$(mktemp -d "$(@D)/.services-runtime.XXXXXX"); \
	trap 'rm -rf "$$services_archive_dir"' EXIT; \
	$(AR) rcs "$$services_archive_dir/runtime.a" $(SERVICES_PUBLIC_OBJECTS); \
	mv "$$services_archive_dir/runtime.a" "$@"
$(OBJ_DIR)/nanovm/services_indirect_public_vm.o: src/nanovm/service_vm_indirect_engine.inc src/nanoisa/service_indirect_dispatch.inc src/nanoisa/service_dispatch_catalog.inc src/nanoisa/services_dispatch_config.h
$(OBJ_DIR)/nanoisa/services_indirect_public_native.o: src/nanoisa/service_indirect_native_emit.inc src/nanoisa/service_indirect_dispatch.inc src/nanoisa/service_dispatch_catalog.inc src/nanoisa/services_dispatch_config.h
install-services-public-runtime: services-public-runtime
	install -d "$(PREFIX)/lib"
	install -m 644 "$(SERVICES_PUBLIC_LIBRARY)" "$(PREFIX)/lib/libnano_services_runtime.a"
	@set -e; for header in $(SERVICES_PUBLIC_HEADERS); do \
		install -d "$(PREFIX)/include/nanolang/services/$$(dirname "$$header")"; \
		install -m 644 "$(SRC_DIR)/$$header" "$(PREFIX)/include/nanolang/services/$$header"; \
	done
SERVICES_PUBLIC_TEST_PREFIX ?= $(CURDIR)/obj/services-public-test-install
.PHONY: test-services-public
test-services-public: $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) services-public-runtime
	$(MAKE) -f Makefile.gnu CC="$(CC)" PREFIX="$(SERVICES_PUBLIC_TEST_PREFIX)" install-services-public-runtime
	NANO_SOCKET_DISPATCH_CC="$(CC)" SOCKET_DISPATCH_OBJECTS="$(NANOISA_OBJECTS) $(NANOISA_UTF8)" SOCKET_DISPATCH_LDFLAGS="$(LDFLAGS)" SERVICES_VM_OBJECTS="$(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)" SERVICES_PUBLIC_TEST_PREFIX="$(SERVICES_PUBLIC_TEST_PREFIX)" python3 -m unittest -f -v tests.test_services_public

test-units: test-services-public

.PHONY: test-mixed-service-drivers
MIXED_SERVICE_TEST_PREFIX ?= $(CURDIR)/obj/mixed-service-test-install
test-mixed-service-drivers: $(COMPILER_C) $(BIN_DIR)/nano_virt $(BIN_DIR)/nano_vm $(BIN_DIR)/nvm2c $(SERVICES_PUBLIC_LIBRARY)
	$(MAKE) -f Makefile.gnu CC="$(CC)" PREFIX="$(MIXED_SERVICE_TEST_PREFIX)" install-services-public-runtime
	NANO_MIXED_INSTALL_PREFIX="$(MIXED_SERVICE_TEST_PREFIX)" NANO_NATIVE_TEST_CC="$(CC)" python3 -m unittest -f -v tests.test_mixed_service_drivers
test-units: test-mixed-service-drivers

.PHONY: test-service-strings
test-service-strings: $(COMPILER_C) nano_virt nano_vm nvm2c
	NANO_NATIVE_TEST_CC="$(CC)" python3 -m unittest -v tests.test_service_strings

test-units: test-service-strings

# I install my explicit WebSocket grants and matched public providers.
WEBSOCKET_PUBLIC_LIBRARY = lib/libnano_websocket_runtime.a
WEBSOCKET_PUBLIC_STEMS = $(FILE_PUBLIC_QUERY_STEMS) utf8 nanoisa/websocket_flow nanoisa/websocket_codec \
 nanoisa/service_websocket_nominal nanoisa/service_websocket_nominal_plan nanoisa/websocket_runtime \
 nanoisa/file_host_grant nanoisa/websocket_host_grant nanoisa/websocket_indirect_public_native \
 nanoisa/websocket_indirect_public_abi nanovm/websocket_indirect_public_vm nsi_cap nsi_socket \
 nsi_socket_resolver nsi_websocket_values nsi_websocket_transport nsi_websocket_protocol
WEBSOCKET_PUBLIC_OBJECTS = $(addprefix $(OBJ_DIR)/,$(addsuffix .o,$(WEBSOCKET_PUBLIC_STEMS)))
WEBSOCKET_PUBLIC_HEADERS = nanoisa/generated_schema.h \
 nanoisa/isa.h \
 nanoisa/nvm_format.h \
 nanoisa/nvm_format_v2.h \
 nanoisa/nvm_v2_sections.h \
 nanoisa/service_bindings.h \
 nanoisa/service_websocket_nominal.h \
 nanoisa/websocket_body.h \
 nanoisa/websocket_code.h \
 nanoisa/websocket_cyclic.h \
 nanoisa/websocket_flow.h \
 nanoisa/websocket_host_grant.h \
 nanoisa/websocket_host_grant_internal.h \
 nanoisa/websocket_hosted.h \
 nanoisa/websocket_indirect_flow.h \
 nanoisa/websocket_indirect_hosted.h \
 nanoisa/websocket_indirect_native_abi.h \
 nanoisa/websocket_indirect_native_public.h \
 nanoisa/websocket_indirect_public.h \
 nanoisa/websocket_indirect_public_internal.h \
 nanoisa/websocket_indirect_report.h \
 nanoisa/websocket_indirect_runtime.h \
 nanoisa/websocket_indirect_targets.h \
 nanoisa/websocket_public.h \
 nanoisa/websocket_public_internal.h \
 nanoisa/websocket_runtime.h \
 nanoisa/websocket_runtime_frames.h \
 nsi_websocket_transport.h \
 nsi_websocket_values.h
.PHONY: websocket-public-runtime install-websocket-public-runtime
websocket-public-runtime: $(WEBSOCKET_PUBLIC_LIBRARY) $(addprefix $(SRC_DIR)/,$(WEBSOCKET_PUBLIC_HEADERS))
$(WEBSOCKET_PUBLIC_OBJECTS): $(addprefix $(SRC_DIR)/,$(WEBSOCKET_PUBLIC_HEADERS))
$(WEBSOCKET_PUBLIC_LIBRARY): $(WEBSOCKET_PUBLIC_OBJECTS) Makefile.gnu
	@mkdir -p "$(@D)"
	@set -e; websocket_archive_dir=$$(mktemp -d "$(@D)/.websocket-runtime.XXXXXX"); \
	trap 'rm -rf "$$websocket_archive_dir"' EXIT; \
	$(AR) rcs "$$websocket_archive_dir/runtime.a" $(WEBSOCKET_PUBLIC_OBJECTS); \
	mv "$$websocket_archive_dir/runtime.a" "$@"
$(OBJ_DIR)/nanovm/websocket_indirect_public_vm.o: $(SRC_DIR)/nanovm/service_vm_indirect_engine.inc $(NANOISA_DIR)/service_indirect_dispatch.inc $(NANOISA_DIR)/websocket_dispatch_config.h
$(OBJ_DIR)/nanoisa/websocket_indirect_public_native.o: $(NANOISA_DIR)/service_indirect_native_emit.inc $(NANOISA_DIR)/service_indirect_dispatch.inc $(NANOISA_DIR)/websocket_dispatch_config.h
install-websocket-public-runtime: websocket-public-runtime
	install -d "$(PREFIX)/lib"
	install -m 644 "$(WEBSOCKET_PUBLIC_LIBRARY)" "$(PREFIX)/lib/libnano_websocket_runtime.a"
	@set -e; for header in $(WEBSOCKET_PUBLIC_HEADERS); do \
		install -d "$(PREFIX)/include/nanolang/websocket/$$(dirname "$$header")"; \
		install -m 644 "$(SRC_DIR)/$$header" "$(PREFIX)/include/nanolang/websocket/$$header"; \
	done

WEBSOCKET_PUBLIC_TEST_PREFIX ?= $(CURDIR)/obj/websocket-public-test-install
.PHONY: test-websocket-public
test-websocket-public: $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(BIN_DIR)/nano-resolver websocket-public-runtime
	$(MAKE) -f Makefile.gnu CC="$(CC)" PREFIX="$(WEBSOCKET_PUBLIC_TEST_PREFIX)" install-websocket-public-runtime
	$(CC) -std=c99 -Wall -Wextra -Werror -I"$(WEBSOCKET_PUBLIC_TEST_PREFIX)/include" tests/nanoisa/test_websocket_public_grant.c "$(WEBSOCKET_PUBLIC_TEST_PREFIX)/lib/libnano_websocket_runtime.a" $(LDFLAGS) -pthread -o $(OBJ_DIR)/test_websocket_public_grant
	$(OBJ_DIR)/test_websocket_public_grant
	NANO_WEBSOCKET_CC="$(CC)" NANO_WEBSOCKET_CFLAGS="$(CFLAGS)" WEBSOCKET_DISPATCH_OBJECTS="$(NANOISA_OBJECTS) $(NANOISA_UTF8)" WEBSOCKET_DISPATCH_LDFLAGS="$(LDFLAGS)" WEBSOCKET_PUBLIC_TEST_PREFIX="$(WEBSOCKET_PUBLIC_TEST_PREFIX)" python3 -m unittest -f -v tests.test_websocket_public

test-units: test-websocket-public

# I rebuild my providers when their included service implementations change.
$(OBJ_DIR)/nanoisa/websocket_runtime.o: $(wildcard $(NANOISA_DIR)/service_*runtime*.inc) $(wildcard $(NANOISA_DIR)/websocket_runtime*.inc) $(NANOISA_DIR)/websocket_runtime_config.h
$(OBJ_DIR)/nanoisa/websocket_flow.o: $(wildcard $(NANOISA_DIR)/service_*.inc) $(wildcard $(NANOISA_DIR)/websocket_*.h)

$(OBJ_DIR)/nsi_websocket_binding.o: $(SRC_DIR)/nsi_binding.h $(SRC_DIR)/nsi_binding_impl.inc $(SRC_DIR)/nsi_websocket_binding.h $(SRC_DIR)/nsi_websocket_plan.h $(SRC_DIR)/nsi_internal.h $(SRC_DIR)/utf8.h
.PHONY: test-websocket-source-binding
test-websocket-source-binding:
	NANO_FILE_BINDING_CC="$(CC)" NANO_FILE_BINDING_CFLAGS="$(CFLAGS)" NANO_FILE_BINDING_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_nsi_websocket_binding

test-units: test-websocket-source-binding

$(OBJ_DIR)/nanoisa/file_source_snapshot.o: $(SRC_DIR)/nsi_websocket_binding.h $(NANOISA_DIR)/service_source_catalog.h

$(OBJ_DIR)/nanoisa/file_source_catalog.o: $(SRC_DIR)/nsi_websocket_plan.h $(NANOISA_DIR)/service_source_catalog.h

.PHONY: test-websocket-service-source
test-websocket-service-source: $(OBJ_DIR)/test_service_ownership $(OBJ_DIR)/test_service_bodies $(COMPILER_C) nano_virt nano_vm nvm2c
	NANO_NATIVE_TEST_CC="$(CC)" python3 -m unittest -f -v tests.test_websocket_service_source

test-units: test-websocket-service-source

.PHONY: test-websocket-source-lowering
test-websocket-source-lowering: $(OBJ_DIR)/test_service_lowering $(BIN_DIR)/nano_virt $(BIN_DIR)/nano_vm $(BIN_DIR)/nvm2c lib/libnano_websocket_runtime.a
	NANO_NATIVE_TEST_CC="$(CC)" python3 -m unittest -v tests.test_websocket_source_lowering

test-units: test-websocket-source-lowering

.PHONY: test-websocket-service-drivers
test-websocket-service-drivers: $(COMPILER_C) nano_virt nano_vm nvm2c websocket-public-runtime
	NANO_NATIVE_TEST_CC="$(CC)" python3 -m unittest -f -v tests.test_websocket_service_drivers

test-units: test-websocket-service-drivers

.PHONY: test-service-link-flags
test-service-link-flags: $(COMPILER_C) nano_virt websocket-public-runtime
	@python3 -m unittest -v tests.test_service_link_flags

test-quick: test-service-link-flags

.PHONY: test-websocket-service-network
test-websocket-service-network: test-websocket-service-drivers $(BIN_DIR)/nano-resolver
	NANO_NATIVE_TEST_CC="$(CC)" python3 -m unittest -f -v tests.test_websocket_service_network

test-units: test-websocket-service-network

.PHONY: test-mixed-websocket-values
test-mixed-websocket-values: $(BIN_DIR)/nano-resolver
	CC="$(CC)" python3 -m unittest -v tests.test_mixed_websocket_values

test-units: test-mixed-websocket-values

.PHONY: test-mixed-websocket-runtime
test-mixed-websocket-runtime: lib/libnano_services_runtime.a $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	NANO_SERVICE_MODULE_TEST_CC="$(CC)" SERVICE_MODULE_OBJECTS="$(SERVICE_MODULE_TEST_PROVIDERS)" SERVICE_MODULE_LDFLAGS="$(SERVICE_MODULE_TEST_LIBRARIES) $(LDFLAGS)" python3 -m unittest -v tests.test_mixed_websocket_runtime

test-units: test-mixed-websocket-runtime

.PHONY: test-mixed-websocket-source
test-mixed-websocket-source: $(OBJ_DIR)/test_service_lowering $(COMPILER_C) nano_virt nano_vm nvm2c $(SERVICES_PUBLIC_LIBRARY) $(BIN_DIR)/nano-resolver
	NANO_NATIVE_TEST_CC="$(CC)" python3 -m unittest -v tests.test_mixed_websocket_source

test-units: test-mixed-websocket-source

# I link portable read authority only when the embedding explicitly binds it.
PORTABLE_READ_RUNTIME_OBJECTS = $(addprefix $(OBJ_DIR)/nanoisa/,portable_read_module.o portable_read_managed.o portable_read_host.o)
PORTABLE_READ_PACKAGE = portable_read_module.h portable_read_module.c portable_read_wasm.h portable_read_wasm.c portable_read_managed.h portable_read_host.h managed_strings.h
.PHONY: portable-read-runtime install-portable-read-runtime
portable-read-runtime: lib/libnano_portable_read.a
lib/libnano_portable_read.a: $(PORTABLE_READ_RUNTIME_OBJECTS)
	mkdir -p lib
	$(AR) rcs $@ $^
install-portable-read-runtime: portable-read-runtime nvm2wasm
	install -d "$(PREFIX)/lib" "$(PREFIX)/include/nanolang/nanoisa" "$(PREFIX)/share/nanolang/portable-read" "$(PREFIX)/bin"
	install -m 644 lib/libnano_portable_read.a "$(PREFIX)/lib/"
	install -m 644 $(addprefix src/nanoisa/,$(filter %.h,$(PORTABLE_READ_PACKAGE))) "$(PREFIX)/include/nanolang/nanoisa/"
	install -m 644 $(addprefix src/nanoisa/,$(PORTABLE_READ_PACKAGE)) "$(PREFIX)/share/nanolang/portable-read/"
	install -m 755 bin/nvm2llvm bin/nvm2wasm "$(PREFIX)/bin/"
	install -m 644 src/runtime/portable_read_node.mjs src/runtime/portable_read_wasmtime.py "$(PREFIX)/share/nanolang/portable-read/"

.PHONY: test-portable-read-execution
test-portable-read-execution: portable-read-runtime nvm2wasm nanoisa_dump nano_vm nvm2c nano_virt
	python3 -m unittest -v tests.test_portable_read_execution

test-nvm2wasm: test-portable-read-execution

.PHONY: test-portable-bytes-execution
test-portable-bytes-execution: portable-read-runtime nvm2wasm nanoisa_dump nano_vm nvm2c nano_virt
	python3 -m unittest -v tests.test_portable_bytes_execution
test-nvm2wasm: test-portable-bytes-execution

.PHONY: test-selfhost-effects
test-selfhost-effects: bootstrap nano_virt nano_vm
	python3 tests/test_selfhost_effects.py
test-units: test-selfhost-effects

.PHONY: test-function-purity-metadata
test-units: test-function-purity-metadata
test-function-purity-metadata: nano_virt nanoisa_dump nano_vm nvm2c
	python3 -m unittest -v tests.test_function_purity_metadata

.PHONY: test-generic-binding-metadata
test-units: test-generic-binding-metadata
test-generic-binding-metadata: nano_virt nanoisa_dump nano_vm nvm2c
	python3 -m unittest -v tests.test_generic_binding_metadata

.PHONY: test-owned-effect-c-source
test-units: test-owned-effect-c-source
test-owned-effect-c-source: nano_virt nano_vm nvm2c
	python3 -m unittest -v tests.test_owned_effect_c_source

# I enforce rows 10685 and 10688: native NanoISA products carry no VM and no transpiler source exists.
# I run strict GCC and Clang product compiles, fixture/prerequisite checks and
# controls for my private-union and glibc formatting regressions before long jobs.
.PHONY: test-embedded-nano-identifiers
$(OBJ_DIR)/fixture_identifier_lexer: tests/nanoisa/fixture_identifier_lexer.c src/lexer.c src/utf8.c src/nanolang.h src/generated/compiler_schema.h src/string_literal_decode.h | $(OBJ_DIR)
	$(CC) $(CFLAGS) -o $@ tests/nanoisa/fixture_identifier_lexer.c src/lexer.c src/utf8.c

test-embedded-nano-identifiers: $(OBJ_DIR)/fixture_identifier_lexer
	NANO_FIXTURE_LEXER="$(abspath $(OBJ_DIR)/fixture_identifier_lexer)" python3 -m unittest -v tests.test_embedded_nano_identifiers
	python3 scripts/check_embedded_nano_identifiers.py --lexer "$(OBJ_DIR)/fixture_identifier_lexer"

.PHONY: check-fast
# I keep broader profiles opt-in until their full coverage and job budget qualify.
FAST_GATE_TEST_PROFILES ?= 0
check-fast: test-embedded-nano-identifiers
	python3 scripts/gen_reserved_builtins.py --check
	python3 -m unittest tests.test_make_prerequisites tests.test_wasmtime_prerequisite
	python3 -m unittest -v tests.test_fast_gate
	python3 scripts/fast_gate.py $(if $(filter 1,$(FAST_GATE_TEST_PROFILES)),--test-profiles --report .test_output/fast-gate-profiles.json)
	python3 -m unittest tests.test_bootstrap_tools

# I measure broader Make/private profiles separately while auditing the Python-built
# C inventory under #1046. I do not claim this target covers every CI configuration.
.PHONY: check-fast-profiles
check-fast-profiles:
	python3 scripts/fast_gate.py --test-profiles --report .test_output/fast-gate-profiles.json

.PHONY: test-make-prerequisites
test-quick test-units: test-make-prerequisites
test-make-prerequisites:
	python3 -m unittest -v tests.test_make_prerequisites

# I check my CLI runtime before the gates that execute generated Wasm.
test-binary64-arithmetic-backends test-binary64-bit-transport test-llvm-enum-scalars \
 test-llvm-generic-numeric test-llvm-literal-strings test-llvm-managed-records \
 test-llvm-managed-strings test-llvm-scalar-globals test-managed-array-copy-runtime \
 test-managed-array-graph-core test-managed-mutable-runtime test-managed-record-adapters \
 test-managed-record-core test-managed-record-eligibility test-managed-runtime-package \
 test-managed-string-array-core test-managed-string-core test-mixed-counted-runtime \
 test-nvm2wasm test-ordinary-record-authority: require-test-wasmtime

.PHONY: require-test-wasmtime install-test-wasmtime
test-units: require-test-wasmtime
require-test-wasmtime:
	python3 .github/containers/instrumented/install_wasmtime.py --check
install-test-wasmtime:
	python3 .github/containers/instrumented/install_wasmtime.py --prefix .test_output/test-tools
	@echo 'I use PATH="$(CURDIR)/.test_output/test-tools/bin:$$PATH" for my retained or direct test command.'

.PHONY: test-selfhost-product-derivation
test-selfhost-product-derivation: $(SENTINEL_BOOTSTRAP1) nano_vm nvm2c
	python3 -m unittest -v tests.test_selfhost_product_derivation

.PHONY: test-one-ir-product-invariants
# I attach this to test-quick too, because my hosted CI runs test-quick and not test-units; it takes under a second.
test-quick test-units: test-one-ir-product-invariants

# I gate the self-hosted lowering of the std/regex externs in test-quick as well (2026-10-14).
.PHONY: test-selfhost-regex-host-abi
test-quick test-units: test-selfhost-regex-host-abi
test-selfhost-regex-host-abi: $(SENTINEL_BOOTSTRAP1) nano_vm
	python3 -m unittest -v tests.test_selfhost_regex_host_abi

# I run my evaluator test in test-quick too (row 10494): it was a test-units prerequisite that no hosted job ran.
# It passes all 127 cases on Darwin and on Linux arm64 (GCC 13) in seconds.
.PHONY: test-eval
test-quick: test-eval
test-one-ir-product-invariants: nano_virt nvm2c nvm2c-runtime
	python3 -m unittest -v tests.test_one_ir_product_invariants

# I inspect typed-array producer facts without bypassing executable verification.
$(OBJ_DIR)/nanovirt/codegen_effect_arrays.o: $(NANOVIRT_DIR)/codegen.c | $(OBJ_DIR)/nanovirt
	$(CC) $(CFLAGS) -Dnvm_verify=effect_array_producer_verify -DNANOVIRT_TEST_CONTRACT_REALLOC -c $< -o $@
.PHONY: test-effect-array-producer
test-effect-array-producer: nano_virt $(OBJ_DIR)/nanovirt/codegen_effect_arrays.o $(filter-out $(OBJ_DIR)/nanovirt/codegen.o,$(NANOVIRT_OBJECTS)) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_effect_array_producer tests/nanovirt/test_effect_array_producer.c $(OBJ_DIR)/nanovirt/codegen_effect_arrays.o $(filter-out $(OBJ_DIR)/nanovirt/codegen.o,$(NANOVIRT_OBJECTS)) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	$(OBJ_DIR)/test_effect_array_producer
	python3 -m unittest -v tests.test_effect_array_producer

test-units: test-effect-array-producer

.PHONY: test-ordinary-declaration-provenance
test-ordinary-declaration-provenance: nano_virt nano_vm nanoisa_dump nvm2c
	python3 -m unittest -v tests.test_ordinary_declaration_provenance
test-quick test-units: test-ordinary-declaration-provenance

.PHONY: test-imported-ordinary-authority
test-imported-ordinary-authority: bootstrap3 nano_virt nano_vm nanoisa_dump nvm2c
	NANO_ORDINARY_COMPILERS=nano_virt,nanoc_stage1,nanoc_stage2 python3 -m unittest -v tests.test_ordinary_declaration_provenance
.PHONY: test-function-effects-metadata
test-units: test-function-effects-metadata
test-function-effects-metadata: nano_virt nanoisa_dump nano_vm nvm2c
	python3 -m unittest -v tests.test_function_effects_metadata

.PHONY: test-computed-u8-context
test-units: test-computed-u8-context
test-computed-u8-context: bootstrap nano_virt nanoisa_dump nano_vm nvm2c
	python3 -m unittest -v tests.test_computed_u8_context

.PHONY: test-match-coverage-metadata
test-units: test-match-coverage-metadata
test-match-coverage-metadata: nano_virt nanoisa_dump nano_vm nvm2c
	python3 -m unittest -v tests.test_match_coverage_metadata

.PHONY: test-shadow-trace-names
test-shadow-trace-names:
	python3 -m unittest -v tests.test_shadow_trace_names
test-units test-file-service-parser: test-shadow-trace-names

.PHONY: test-function-affine-metadata
test-units: test-function-affine-metadata
test-function-affine-metadata: $(COMPILER_C) nano_virt nanoisa_dump nano_vm nvm2c
	python3 -m unittest -v tests.test_function_affine_metadata

.PHONY: test-record-array-public-build
test-record-array-public-build: $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) nvm2c-runtime
	$(CC) $(CFLAGS) -Isrc -Isrc/nanoisa tests/nanoisa/test_record_array_public.c tests/nanoisa/record_array_alloc.c $(filter-out %.a,$(sort $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS))) $(filter %.a,$(sort $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS))) $(LDFLAGS) -o $(BIN_DIR)/test_record_array_public

.PHONY: test-record-array-public
test-record-array-public: test-record-array-public-build
	RECORD_ARRAY_PUBLIC_CC="$(CC)" RECORD_ARRAY_PUBLIC_CFLAGS="$(CFLAGS)" RECORD_ARRAY_PUBLIC_OBJECTS="$(filter-out %.a,$(sort $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS))) $(filter %.a,$(sort $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)))" RECORD_ARRAY_PUBLIC_LDFLAGS="$(LDFLAGS)" python3 -m unittest -v tests.test_record_array_public

test-units: test-record-array-public

.PHONY: test-native-process
test-native-process:
	python3 -m unittest -v tests.test_native_process tests.test_retained_process_evidence
test-one-ir-compiler test-units: test-native-process
# I expose the real host query to ctypes without assuming compiler imports
# generate a dynamic module cache (native products may link it statically).
$(BIN_DIR)/libnanoisa_query.so: $(NANOISA_OBJECTS) $(NANOISA_UTF8) | $(BIN_DIR)
	$(CC) $(CFLAGS) -fPIC $(if $(filter Darwin,$(UNAME_S)),-dynamiclib,-shared) -o $@ $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS)

.PHONY: test-flat-array-source-publication
test-flat-array-source-publication: $(BIN_DIR)/nanoc_c nano_virt nano_vm nanoisa_dump nvm2c
	CC="$(CC)" python3 -m unittest -v tests.test_flat_array_source_publication
test-units: test-flat-array-source-publication

.PHONY: test-publication-allocation
test-publication-allocation: nano_virt nanoisa_dump
	PUBLICATION_CC='$(CC)' PUBLICATION_CFLAGS='$(CFLAGS)' PUBLICATION_LDFLAGS='$(LDFLAGS)' PUBLICATION_OBJECTS='$(NANOVIRT_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(SERVICE_DRIVER_OBJECTS) $(FILE_PUBLIC_LIBRARY) lib/libnano_socket_runtime.a lib/libnano_services_runtime.a lib/libnano_websocket_runtime.a' python3 -m unittest -v tests.test_native_process tests.test_publication_allocation

test-units: test-publication-allocation

.PHONY: test-owned-reconstruction
test-owned-reconstruction: nvm2hl nano_virt nano_vm nvm2c
	$(RECONSTRUCTION_UNITTEST) -v tests.test_owned_reconstruction tests.test_owned_call_reconstruction tests.test_owned_branch_reconstruction tests.test_owned_loop_reconstruction tests.test_owned_void_reconstruction tests.test_owned_shared_reconstruction tests.test_owned_nested_reconstruction tests.test_owned_mixed_reconstruction tests.test_owned_observation_reconstruction tests.test_owned_wrapping_reconstruction tests.test_owned_exclusive_reconstruction tests.test_owned_extracted_reconstruction tests.test_owned_depth_three_reconstruction tests.test_owned_multi_reference_reconstruction tests.test_owned_nested_path_reconstruction tests.test_owned_shared_path_reconstruction tests.test_owned_call_pretest_reconstruction tests.test_owned_double_call_pretest_reconstruction tests.test_owned_loop_first_witness_reconstruction tests.test_owned_shared_control_reconstruction tests.test_owned_exclusive_control_reconstruction tests.test_owned_reassignment_reconstruction tests.test_owned_loop_exit_reconstruction tests.test_owned_string_reconstruction tests.test_owned_float_reconstruction tests.test_consuming_float_exits_reconstruction tests.test_owned_helper_local_witness tests.test_owned_helper_local_reconstruction tests.test_single_exclusive_helper_local_reconstruction tests.test_empty_owned_reconstruction tests.test_borrowed_empty_local_reconstruction tests.test_owned_wrapper_reconstruction tests.test_eight_shared_reconstruction tests.test_borrowed_float_local_reconstruction
test-units: test-owned-reconstruction

.PHONY: test-record-array-tail-build
test-record-array-tail-build: $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) nvm2c-runtime
	$(CC) $(CFLAGS) -Isrc -Isrc/nanoisa tests/nanoisa/test_record_array_tail.c tests/nanoisa/record_array_alloc.c $(filter-out %.a,$(sort $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS))) $(filter %.a,$(sort $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS))) $(LDFLAGS) -o $(BIN_DIR)/test_record_array_tail

.PHONY: test-record-array-tail
test-record-array-tail: test-record-array-tail-build
	RECORD_ARRAY_TAIL_CC="$(CC)" RECORD_ARRAY_TAIL_CFLAGS="$(CFLAGS)" RECORD_ARRAY_TAIL_OBJECTS="$(filter-out %.a,$(sort $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS))) $(filter %.a,$(sort $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)))" RECORD_ARRAY_TAIL_LDFLAGS="$(LDFLAGS)" python3 -m unittest -v tests.test_record_array_tail

test-units: test-record-array-tail

.PHONY: test-record-array-self-tail
test-record-array-self-tail: test-record-array-tail-build nano_virt nano_vm nanoisa_dump nvm2c
	RECORD_ARRAY_TAIL_CC="$(CC)" RECORD_ARRAY_TAIL_CFLAGS="$(CFLAGS)" RECORD_ARRAY_TAIL_OBJECTS="$(filter-out %.a,$(sort $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS))) $(filter %.a,$(sort $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)))" RECORD_ARRAY_TAIL_LDFLAGS="$(LDFLAGS)" python3 -m unittest -v tests.test_record_array_self_tail

test-units: test-record-array-self-tail

.PHONY: test-affine-use-metadata
test-affine-use-metadata: $(COMPILER_C) nano_virt nanoisa_dump nano_vm nvm2c
	python3 -m unittest -v tests.test_affine_use_metadata
test-units: test-affine-use-metadata

.PHONY: test-optional-record-join
test-optional-record-join: bootstrap3 nano_virt nano_vm nvm2c $(BIN_DIR)/nano_aot_runtime.o
	python3 -m unittest -v tests.test_optional_record_join

test-units: test-optional-record-join
test-file-service-parser: test-native-process
.PHONY: test-record-array-nested
test-record-array-nested: test-record-array-tail-build
	RECORD_ARRAY_NESTED_CC="$(CC)" RECORD_ARRAY_NESTED_CFLAGS="$(CFLAGS)" RECORD_ARRAY_NESTED_OBJECTS="$(filter-out %.a,$(sort $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS))) $(filter %.a,$(sort $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)))" RECORD_ARRAY_NESTED_LDFLAGS="$(LDFLAGS)" python3 -m unittest -v tests.test_record_array_nested

test-units: test-record-array-nested

.PHONY: test-ordinary-array-authority
test-ordinary-array-authority: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	ORDINARY_ARRAY_CC="$(CC)" ORDINARY_ARRAY_CFLAGS="$(CFLAGS)" ORDINARY_ARRAY_OBJECTS="$(filter-out $(OBJ_DIR)/nanoisa/ownership_contracts.o $(OBJ_DIR)/nanoisa/nvm_v2_layouts.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8)" ORDINARY_ARRAY_LDFLAGS="$(LDFLAGS)" python3 -m unittest -v tests.test_ordinary_array_authority

test-units: test-ordinary-array-authority

.PHONY: test-u8-record-fields
test-units: test-u8-record-fields
test-u8-record-fields: bootstrap3 bin/nanoc_c nano_virt nanoisa_dump nano_vm nvm2c
	python3 -m unittest -v tests.test_u8_record_fields tests.test_u8_field_context
.PHONY: test-record-array-nested-string
test-record-array-nested-string: test-record-array-tail-build
	RECORD_ARRAY_NESTED_CC="$(CC)" RECORD_ARRAY_NESTED_CFLAGS="$(CFLAGS)" RECORD_ARRAY_NESTED_OBJECTS="$(filter-out %.a,$(sort $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS))) $(filter %.a,$(sort $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)))" RECORD_ARRAY_NESTED_LDFLAGS="$(LDFLAGS)" python3 -m unittest -v tests.test_record_array_nested_string

test-units: test-record-array-nested-string

.PHONY: test-record-array-nested-primitive
test-record-array-nested-primitive: test-record-array-tail-build
	RECORD_ARRAY_NESTED_CC="$(CC)" RECORD_ARRAY_NESTED_CFLAGS="$(CFLAGS)" RECORD_ARRAY_NESTED_OBJECTS="$(filter-out %.a,$(sort $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS))) $(filter %.a,$(sort $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)))" RECORD_ARRAY_NESTED_LDFLAGS="$(LDFLAGS)" python3 -m unittest -v tests.test_record_array_nested_primitive

test-units: test-record-array-nested-primitive

.PHONY: test-record-array-depth-three
test-record-array-depth-three: test-record-array-tail-build
	RECORD_ARRAY_NESTED_CC="$(CC)" RECORD_ARRAY_NESTED_CFLAGS="$(CFLAGS)" RECORD_ARRAY_NESTED_OBJECTS="$(filter-out %.a,$(sort $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS))) $(filter %.a,$(sort $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)))" RECORD_ARRAY_NESTED_LDFLAGS="$(LDFLAGS)" python3 -m unittest -v tests.test_record_array_depth_three

test-units: test-record-array-depth-three

.PHONY: test-nested-array-mutation-context
test-nested-array-mutation-context: bootstrap3 nano_virt nano_vm nvm2c bin/nano_aot_runtime.o
	python3 -m unittest -v tests.test_nested_array_mutation_context
test-units: test-nested-array-mutation-context

.PHONY: test-checked-borrow-ledger
test-checked-borrow-ledger: | $(OBJ_DIR)
	$(CC) $(CFLAGS) -UNDEBUG -o $(OBJ_DIR)/test_checked_borrow_ledger tests/test_checked_borrow_ledger.c
	@$(OBJ_DIR)/test_checked_borrow_ledger

test-units test-quick: test-checked-borrow-ledger

.PHONY: test-checked-borrow-environment
test-checked-borrow-environment: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -UNDEBUG -DCHECKED_BORROW_ENV_LINK -o $(OBJ_DIR)/test_checked_borrow_environment tests/test_checked_borrow_ledger.c $(filter-out $(OBJ_DIR)/checked_borrow_facts.o,$(COMMON_OBJECTS)) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(OBJ_DIR)/test_checked_borrow_environment

test-units: test-checked-borrow-environment

.PHONY: test-checked-borrow-metadata
test-checked-borrow-metadata: bootstrap3 nano_virt nano_vm nanoisa_dump nvm2c nanoisa_emit
	python3 -m unittest -v tests.test_checked_borrow_metadata tests.test_source_borrow_emission.AffineComparisonIsolation

test-units: test-checked-borrow-metadata

# I qualify copied map declarations without executable admission.
$(OBJ_DIR)/nanoisa/ownership_contracts.o: $(NANOISA_DIR)/ownership_map_declarations.h $(NANOISA_DIR)/ownership_map_fields.inc $(NANOISA_DIR)/ownership_map_declarations.inc
.PHONY: test-map-declarations
test-map-declarations: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	DECLARATION_CC="$(CC)" DECLARATION_CFLAGS="$(CFLAGS)" DECLARATION_OBJECTS="$(filter-out $(OBJ_DIR)/nanoisa/ownership_contracts.o $(OBJ_DIR)/nanoisa/nvm_v2_layouts.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8)" DECLARATION_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_map_declarations
test-units: test-map-declarations

$(OBJ_DIR)/nanoisa/managed_array_shapes.o: $(NANOISA_DIR)/managed_record_map_origins.h $(NANOISA_DIR)/record_map_analysis.inc $(NANOISA_DIR)/record_map_frozen.inc $(NANOISA_DIR)/record_map_structure_private.h
$(OBJ_DIR)/nanoisa/verifier.o $(OBJ_DIR)/nanoisa/ownership_contracts.o: $(NANOISA_DIR)/record_map_structure_private.h

.PHONY: test-record-map-origins
test-record-map-origins: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	RECORD_ARRAY_CC="$(CC)" RECORD_ARRAY_CFLAGS="$(CFLAGS)" RECORD_ARRAY_OBJECTS="$(NANOISA_OBJECTS) $(NANOISA_UTF8)" RECORD_ARRAY_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_record_map_origins

test-units: test-record-map-origins

$(OBJ_DIR)/nanoisa/managed_array_shapes.o: $(NANOISA_DIR)/managed_record_map_execution.h $(NANOISA_DIR)/managed_record_map_execution.inc

.PHONY: test-record-map-execution
test-record-map-execution: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	RECORD_ARRAY_CC="$(CC)" RECORD_ARRAY_CFLAGS="$(CFLAGS)" RECORD_ARRAY_OBJECTS="$(NANOISA_OBJECTS) $(NANOISA_UTF8)" RECORD_ARRAY_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_record_map_execution

test-units: test-record-map-execution

$(OBJ_DIR)/nanoisa/ownership_contracts.o: $(NANOISA_DIR)/record_map_cost_private.h
$(OBJ_DIR)/nanoisa/managed_array_shapes.o: $(NANOISA_DIR)/record_map_cost_private.h $(NANOISA_DIR)/record_map_snapshot_private.h $(NANOISA_DIR)/record_map_snapshot.inc

.PHONY: test-record-map-image
test-record-map-image: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	RECORD_ARRAY_CC="$(CC)" RECORD_ARRAY_CFLAGS="$(CFLAGS)" RECORD_ARRAY_OBJECTS="$(NANOISA_OBJECTS) $(NANOISA_UTF8)" RECORD_ARRAY_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_record_map_image

test-units: test-record-map-image

.PHONY: test-record-map-preparation
# I qualify private map preparation only; no runtime entry is enabled.
test-record-map-preparation: $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	LSAN_OPTIONS= RECORD_ARRAY_VM_CC="$(CC)" RECORD_ARRAY_VM_CFLAGS="$(CFLAGS)" RECORD_ARRAY_VM_OBJECTS="$(sort $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS))" RECORD_ARRAY_VM_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_record_map_preparation

test-units: test-record-map-preparation

$(OBJ_DIR)/nanovm/heap.o: $(NANOVM_DIR)/record_map_heap_private.h $(NANOVM_DIR)/record_map_heap.inc

.PHONY: test-record-map-heap
# Direct private adapters and teardown; this target enables no VM admission.
test-record-map-heap:
	RECORD_ARRAY_VM_CC="$(CC)" RECORD_ARRAY_VM_CFLAGS="$(CFLAGS)" python3 -m unittest -f -v tests.test_record_map_heap

test-units: test-record-map-heap

.PHONY: test-record-map-runtime
# Private actual dispatch only; public/native/publisher admission remains closed.
test-record-map-runtime: $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	LSAN_OPTIONS= RECORD_ARRAY_VM_CC="$(CC)" RECORD_ARRAY_VM_CFLAGS="$(CFLAGS)" RECORD_ARRAY_VM_OBJECTS="$(sort $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS))" RECORD_ARRAY_VM_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_record_map_runtime

test-units: test-record-map-runtime

.PHONY: test-record-map-delete
# Selected DELETE public/private dispatch; optional independently annotated originals.
test-record-map-delete: $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	LSAN_OPTIONS= RECORD_ARRAY_VM_CC="$(CC)" RECORD_ARRAY_VM_CFLAGS="$(CFLAGS)" RECORD_ARRAY_VM_OBJECTS="$(sort $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS))" RECORD_ARRAY_VM_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_record_map_delete

test-units: test-record-map-delete

.PHONY: test-record-map-string
# Selected STRING map ownership, copied observations and native failure boundaries.
test-record-map-string: $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	LSAN_OPTIONS= RECORD_ARRAY_VM_CC="$(CC)" RECORD_ARRAY_VM_CFLAGS="$(CFLAGS)" RECORD_ARRAY_VM_OBJECTS="$(sort $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS))" RECORD_ARRAY_VM_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_record_map_string

test-units: test-record-map-string

.PHONY: test-record-map-observation
# Copied private observations; no public selector or trusted context escapes.
test-record-map-observation: $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	LSAN_OPTIONS= RECORD_ARRAY_VM_CC="$(CC)" RECORD_ARRAY_VM_CFLAGS="$(CFLAGS)" RECORD_ARRAY_VM_OBJECTS="$(sort $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS))" RECORD_ARRAY_VM_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_record_map_observation

test-units: test-record-map-observation

.PHONY: test-record-map-native
# Private module-taking native consumer; public selectors remain closed.
test-record-map-native: $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	LSAN_OPTIONS= RECORD_ARRAY_VM_CC="$(CC)" RECORD_ARRAY_VM_CFLAGS="$(CFLAGS)" RECORD_ARRAY_VM_OBJECTS="$(sort $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS))" RECORD_ARRAY_VM_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_record_map_native

test-units: test-record-map-native

$(OBJ_DIR)/nanoisa/managed_array_shapes.o: $(NANOISA_DIR)/managed_record_map_boundary.h $(NANOISA_DIR)/managed_record_map_boundary.inc

.PHONY: test-record-map-boundary
# Optional historical-global data only; no public execution admission.
test-record-map-boundary: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	RECORD_ARRAY_CC="$(CC)" RECORD_ARRAY_CFLAGS="$(CFLAGS)" RECORD_ARRAY_OBJECTS="$(NANOISA_OBJECTS) $(NANOISA_UTF8)" RECORD_ARRAY_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_record_map_boundary

test-units: test-record-map-boundary

$(OBJ_DIR)/nanovm/vm.o: $(NANOVM_DIR)/record_map_import_private.h $(NANOVM_DIR)/record_map_import.inc

.PHONY: test-record-map-import
# Read-only ordinary heap imports; no public selector or dispatch admission.
test-record-map-import: $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	LSAN_OPTIONS= RECORD_ARRAY_VM_CC="$(CC)" RECORD_ARRAY_VM_CFLAGS="$(CFLAGS)" RECORD_ARRAY_VM_OBJECTS="$(sort $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS))" RECORD_ARRAY_VM_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_record_map_import

test-units: test-record-map-import

# Immutable preparation only; selected map execution remains closed.
$(OBJ_DIR)/nanoisa/managed_array_shapes.o: $(NANOISA_DIR)/record_map_boundary_private.h
$(OBJ_DIR)/nanovm/vm.o: $(NANOVM_DIR)/record_map_public_prepare_private.h $(NANOVM_DIR)/record_map_public_prepare.inc
.PHONY: test-record-map-public-prepare
test-record-map-public-prepare: $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	RECORD_ARRAY_VM_CC="$(CC)" RECORD_ARRAY_VM_CFLAGS="$(CFLAGS)" RECORD_ARRAY_VM_OBJECTS="$(sort $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS))" RECORD_ARRAY_VM_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_record_map_public_prepare

test-units: test-record-map-public-prepare

.PHONY: test-record-map-ordinary-heap
# Direct ordinary adapters only; no activation or public selection.
test-record-map-ordinary-heap:
	RECORD_ARRAY_VM_CC="$(CC)" RECORD_ARRAY_VM_CFLAGS="$(CFLAGS)" python3 -m unittest -f -v tests.test_record_map_ordinary_heap

test-units: test-record-map-ordinary-heap

.PHONY: test-record-map-string-heap
# Fixed STRING-value ownership only; no selected VM enrollment.
test-record-map-string-heap:
	RECORD_ARRAY_VM_CC="$(CC)" RECORD_ARRAY_VM_CFLAGS="$(CFLAGS)" python3 -m unittest -f -v tests.test_record_map_string_heap

test-units: test-record-map-string-heap

$(OBJ_DIR)/nanovm/vm.o: $(NANOVM_DIR)/record_map_borrowed_types.inc $(NANOVM_DIR)/record_map_borrowed_context.inc $(NANOVM_DIR)/record_map_borrowed_run.inc $(NANOVM_DIR)/record_map_borrowed_private.h

.PHONY: test-record-map-borrowed
# Private module-taking borrowed execution; public selectors remain closed.
test-record-map-borrowed: $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	RECORD_ARRAY_VM_CC="$(CC)" RECORD_ARRAY_VM_CFLAGS="$(CFLAGS)" RECORD_ARRAY_VM_OBJECTS="$(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)" RECORD_ARRAY_VM_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_record_map_borrowed

test-units: test-record-map-borrowed

# Public map consumer selection; source publishers remain unchanged.
$(OBJ_DIR)/nanoisa/ownership_contracts.o: $(NANOISA_DIR)/record_map_admission.h $(NANOISA_DIR)/record_map_route.inc
$(OBJ_DIR)/nanoisa/managed_array_shapes.o: $(NANOISA_DIR)/record_map_admission.h $(NANOISA_DIR)/record_map_admission.inc
$(OBJ_DIR)/nanoisa/verifier.o $(OBJ_DIR)/nanoisa/nvm_v2_convert.o $(OBJ_DIR)/nanoisa/nvm_v2_module.o: $(NANOISA_DIR)/record_map_admission.h
$(OBJ_DIR)/nanovm/vm.o: $(NANOISA_DIR)/record_map_admission.h $(NANOVM_DIR)/record_map_common.inc
$(OBJ_DIR)/nanovm/heap.o $(OBJ_DIR)/nanoisa/nvm2c.o: $(NANOISA_DIR)/record_map_admission.h

.PHONY: test-record-map-public
# Actual exported transport/VM/native entrypoints; no source publication change.
test-record-map-public: $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	RECORD_ARRAY_VM_CC="$(CC)" RECORD_ARRAY_VM_CFLAGS="$(CFLAGS)" RECORD_ARRAY_VM_OBJECTS="$(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)" RECORD_ARRAY_VM_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_record_map_public

test-units: test-record-map-public

$(OBJ_DIR)/nanoisa/managed_array_shapes.o: $(NANOISA_DIR)/record_map_native_target_internal.h $(NANOISA_DIR)/record_map_native_target.inc $(NANOISA_DIR)/record_map_publication.h $(NANOISA_DIR)/record_map_publication.inc
$(OBJ_DIR)/nanoisa/nvm2c.o: $(NANOISA_DIR)/record_map_native_target_internal.h

.PHONY: test-record-map-publication
test-record-map-publication: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	RECORD_ARRAY_CC="$(CC)" RECORD_ARRAY_CFLAGS="$(CFLAGS)" RECORD_ARRAY_OBJECTS="$(NANOISA_OBJECTS) $(NANOISA_UTF8)" RECORD_ARRAY_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_record_map_publication

test-units: test-record-map-publication

# I require actual checked stage producers and separately built raw shadow producers.
# I normalize only the known repeated compiler-input archive, keeping it last.
MAP_FIELD_TEST_OBJECTS = $(filter-out $(COMPILER_INPUT_ARCHIVE),$(NANOVIRT_OBJECTS) $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(SERVICE_DRIVER_OBJECTS) $(FILE_PUBLIC_LIBRARY) lib/libnano_socket_runtime.a lib/libnano_services_runtime.a lib/libnano_websocket_runtime.a) $(COMPILER_INPUT_ARCHIVE)
.PHONY: test-map-field-publication
test-units: test-map-field-publication
test-map-field-publication: bootstrap nano_virt nano_vm nanoisa_dump nvm2c
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/borrow_shadow_names tests/nanovirt/borrow_shadow_names.c $(MAP_FIELD_TEST_OBJECTS) $(LDFLAGS)
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_map_publication tests/nanovirt/test_map_publication.c $(filter-out $(OBJ_DIR)/nanovirt/codegen.o,$(MAP_FIELD_TEST_OBJECTS)) $(LDFLAGS)
	$(OBJ_DIR)/test_map_publication tests/nanoisa/fixtures/map_record_fields.nano
	$(OBJ_DIR)/test_map_publication tests/unit/test_map_field_operations.nano --string
	MAP_PUBLICATION_CC="$(CC)" python3 -m unittest -f -v tests.test_map_field_publication

$(OBJ_DIR)/nanoisa/ownership_contracts.o: $(NANOISA_DIR)/ownership_union_fields_private.h $(NANOISA_DIR)/ownership_union_fields_private.inc

.PHONY: test-union-field-declarations
test-union-field-declarations: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	DECLARATION_CC="$(CC)" DECLARATION_CFLAGS="$(CFLAGS)" DECLARATION_OBJECTS="$(filter-out $(OBJ_DIR)/nanoisa/ownership_contracts.o $(OBJ_DIR)/nanoisa/nvm_v2_layouts.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8)" DECLARATION_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_union_field_declarations

test-units: test-union-field-declarations

# Private descriptive union proof; no public execution enrollment.
$(OBJ_DIR)/nanoisa/verifier.o: $(NANOISA_DIR)/record_union_structure_private.h $(NANOISA_DIR)/record_union_structure.inc $(NANOISA_DIR)/ownership_union_fields_private.h
$(OBJ_DIR)/nanoisa/managed_array_shapes.o: $(NANOISA_DIR)/record_union_structure_private.h $(NANOISA_DIR)/managed_union_field_proof_private.h $(NANOISA_DIR)/union_field_analysis.inc $(NANOISA_DIR)/ownership_union_fields_private.h

.PHONY: test-union-field-proof
test-units: test-union-field-proof
test-union-field-proof: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	RECORD_ARRAY_CC="$(CC)" RECORD_ARRAY_CFLAGS="$(CFLAGS)" RECORD_ARRAY_OBJECTS="$(NANOISA_OBJECTS) $(NANOISA_UTF8)" RECORD_ARRAY_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_union_field_proof

$(OBJ_DIR)/nanoisa/managed_array_shapes.o: $(NANOISA_DIR)/managed_union_field_execution_private.h $(NANOISA_DIR)/managed_union_field_execution.inc

.PHONY: test-union-field-execution
test-units: test-union-field-execution
test-union-field-execution: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	RECORD_ARRAY_CC="$(CC)" RECORD_ARRAY_CFLAGS="$(CFLAGS)" RECORD_ARRAY_OBJECTS="$(NANOISA_OBJECTS) $(NANOISA_UTF8)" RECORD_ARRAY_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_union_field_execution

$(OBJ_DIR)/nanoisa/managed_array_shapes.o $(OBJ_DIR)/nanoisa/ownership_contracts.o: $(NANOISA_DIR)/union_field_cost_private.h
$(OBJ_DIR)/nanoisa/managed_array_shapes.o: $(NANOISA_DIR)/union_field_cost.inc
$(OBJ_DIR)/nanoisa/managed_array_shapes.o: $(NANOISA_DIR)/union_field_snapshot_private.h $(NANOISA_DIR)/union_field_snapshot.inc

.PHONY: test-union-field-image
test-units: test-union-field-image
test-union-field-image: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	RECORD_ARRAY_CC="$(CC)" RECORD_ARRAY_CFLAGS="$(CFLAGS)" RECORD_ARRAY_OBJECTS="$(NANOISA_OBJECTS) $(NANOISA_UTF8)" RECORD_ARRAY_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_union_field_image

$(OBJ_DIR)/nanovm/vm.o: $(NANOVM_DIR)/union_field_runtime_private.h $(NANOVM_DIR)/union_field_vm_prepare.inc $(NANOVM_DIR)/union_field_vm_context.inc $(NANOVM_DIR)/union_field_vm_run.inc $(NANOISA_DIR)/union_field_vm_image_private.h
$(OBJ_DIR)/nanoisa/managed_array_shapes.o: $(NANOISA_DIR)/union_field_vm_image_private.h

.PHONY: test-union-field-preparation
test-units: test-union-field-preparation
test-union-field-preparation: $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	LSAN_OPTIONS= RECORD_ARRAY_VM_CC="$(CC)" RECORD_ARRAY_VM_CFLAGS="$(CFLAGS)" RECORD_ARRAY_VM_OBJECTS="$(sort $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS))" RECORD_ARRAY_VM_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_union_field_preparation

.PHONY: test-union-field-vm
test-units: test-union-field-vm
test-union-field-vm: $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	LSAN_OPTIONS= RECORD_ARRAY_VM_CC="$(CC)" RECORD_ARRAY_VM_CFLAGS="$(CFLAGS)" RECORD_ARRAY_VM_OBJECTS="$(sort $(NANOISA_OBJECTS) $(NANOVM_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS))" RECORD_ARRAY_VM_LDFLAGS="$(LDFLAGS)" python3 -m unittest -f -v tests.test_union_field_vm

$(OBJ_DIR)/nanoisa/nvm2c.o: $(NANOISA_DIR)/nvm2c_union_target_private.inc $(NANOISA_DIR)/union_field_vm_image_private.h $(NANOISA_DIR)/union_field_snapshot_private.h $(NANOISA_DIR)/managed_union_field_execution_private.h

.PHONY: test-union-field-native-target
test-units: test-union-field-native-target
test-union-field-native-target: $(NANOISA_OBJECTS) $(NANOISA_UTF8)
	RECORD_ARRAY_CC="$(CC)" RECORD_ARRAY_CFLAGS="$(CFLAGS)" RECORD_ARRAY_OBJECTS="$(NANOISA_OBJECTS) $(NANOISA_UTF8)" RECORD_ARRAY_LDFLAGS="$(LDFLAGS)" python3 -m unittest -v tests.test_union_field_native_target

.PHONY: test-comprehensive-run-contract
test-comprehensive-run-contract:
	python3 -m unittest -v tests.test_test_run_contract tests.test_junit_route_audit

check-fast test-units: test-comprehensive-run-contract

.PHONY: test-comprehensive-run-contract-native
test-comprehensive-run-contract-native: bootstrap3 nano_virt nano_vm
	python3 -m unittest -v tests.test_test_run_contract_native

.PHONY: test-numeric-builtin-selection
test-numeric-builtin-selection: bootstrap3 nano_virt nano_vm nvm2c nanoisa_dump nvm2c-runtime
	python3 -m unittest -v tests.test_numeric_builtin_selection

.PHONY: test-math-host-contracts
test-math-host-contracts: bootstrap3 nano_virt nano_vm nvm2c nanoisa_dump nvm2c-runtime
	python3 -m unittest -v tests.test_math_host_contracts

.PHONY: test-array-search-reverse-contracts
test-array-search-reverse-contracts: bootstrap3 nano_virt nano_vm nvm2c nanoisa_dump nvm2c-runtime
	python3 -m unittest -v tests.test_array_search_reverse_contracts

.PHONY: test-array-arithmetic-contracts
test-array-arithmetic-contracts: bootstrap3 nano_virt nano_vm nvm2c nanoisa_dump nvm2c-runtime
	python3 -m unittest -v tests.test_array_arithmetic_contracts

.PHONY: test-cast-float-contracts
test-cast-float-contracts: bootstrap3 nano_virt nano_vm nvm2c nanoisa_dump nvm2c-runtime
	python3 -m unittest -v tests.test_cast_float_contracts

.PHONY: test-dynamic-array-contracts
test-dynamic-array-contracts: bootstrap3 nano_virt nano_vm nvm2c nanoisa_dump nvm2c-runtime
	python3 -m unittest -v tests.test_dynamic_array_contracts

.PHONY: test-format-source-contracts
test-format-source-contracts: bootstrap3 nano_virt nano_vm nvm2c nanoisa_dump nvm2c-runtime
	python3 -m unittest -v tests.test_format_source_contracts

.PHONY: test-legacy-par-let-contracts
test-legacy-par-let-contracts: bootstrap3 nano_virt nano_vm nvm2c nanoisa_dump nvm2c-runtime
	python3 -m unittest -v tests.test_legacy_par_let_contracts

.PHONY: test-source-checker-component
test-source-checker-component: stage1
	python3 -m unittest -v tests.test_source_checker_component

.PHONY: test-anonymous-record-contracts
test-anonymous-record-contracts: bootstrap3 nano_virt nano_vm nvm2c nanoisa_dump nvm2c-runtime
	python3 -m unittest -v tests.test_anonymous_record_contracts

.PHONY: test-byte-alias-contracts
test-byte-alias-contracts: bootstrap3 nano_virt nano_vm nvm2c nanoisa_dump nvm2c-runtime
	python3 -m unittest -v tests.test_byte_alias_contracts

.PHONY: test-character-builtin-contracts
test-character-builtin-contracts: bootstrap3 nano_virt nano_vm nvm2c nanoisa_dump nvm2c-runtime
	python3 -m unittest -v tests.test_character_builtin_contracts

.PHONY: test-u8-argument-contracts
test-u8-argument-contracts: bootstrap3 nano_virt nano_vm nvm2c nanoisa_dump nvm2c-runtime
	python3 -m unittest -v tests.test_u8_argument_contracts

.PHONY: test-compiler-phase-marker-contracts
test-compiler-phase-marker-contracts: bootstrap3 nano_virt nano_vm nvm2c nanoisa_dump nvm2c-runtime
	python3 -m unittest -v tests.test_compiler_phase_marker_contracts

.PHONY: test-string-stdlib-contracts
test-string-stdlib-contracts: bootstrap3 nano_virt nano_vm nvm2c nanoisa_dump nvm2c-runtime
	python3 -m unittest -v tests.test_string_stdlib_contracts

.PHONY: test-uppercase-condition-contracts
test-uppercase-condition-contracts: bootstrap3 nano_virt nano_vm nvm2c nanoisa_dump nvm2c-runtime
	python3 -m unittest -v tests.test_uppercase_condition_contracts

.PHONY: test-legacy-bang-contracts
test-legacy-bang-contracts: bootstrap3 nano_virt nano_vm nvm2c nanoisa_dump nvm2c-runtime
	python3 -m unittest -v tests.test_legacy_bang_contracts

.PHONY: test-array-sort-contracts
test-array-sort-contracts: bootstrap3 nano_virt nano_vm nvm2c nanoisa_dump nvm2c-runtime
	python3 -m unittest -v tests.test_array_sort_contracts

# I retain one exact deployment loader in standalone generated products.
$(NANOISA_DIR)/host_artifact_source.h: scripts/embed_host_artifact_loader.py $(NANOISA_DIR)/host_artifact_digest.h $(NANOISA_DIR)/host_artifact_loader.h
	python3 scripts/embed_host_artifact_loader.py

$(OBJ_DIR)/nanoisa/nvm2c.o: $(NANOISA_DIR)/host_artifact_source.h $(NANOISA_DIR)/host_artifact_digest.h

.PHONY: test-host-artifact-deployment
test-host-artifact-deployment: nanoisa_dump nano_vm nano_virt nvm2c nvm2c-runtime
	python3 scripts/embed_host_artifact_loader.py --check
	python3 -m unittest -v tests.test_host_artifact_deployment

test-units: test-host-artifact-deployment

$(OBJ_DIR)/nvm2c_stack_types_reference: tests/nvm2c_stack_types_reference.c $(NANOISA_DIR)/verifier_types.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) | $(OBJ_DIR)
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -I$(NANOISA_MODULE_DIR) -o $@ $< $(filter-out $(OBJ_DIR)/nanoisa/verifier_types.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8) $(LDFLAGS)

.PHONY: test-nanolang-translator-stack-types
test-nanolang-translator-stack-types: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime $(OBJ_DIR)/nvm2c_stack_types_reference
	NANOLANG_STACK_TYPES_REFERENCE="$(OBJ_DIR)/nvm2c_stack_types_reference" python3 -m unittest -v tests.test_nanolang_translator_stack_types

# I compare ordinary height and explicit-retain dataflow with my shared helper.
$(OBJ_DIR)/nvm2c_stack_heights_reference: tests/nvm2c_stack_heights_reference.c $(NANOISA_DIR)/verifier.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) | $(OBJ_DIR)
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -I$(NANOISA_MODULE_DIR) -o $@ $< $(filter-out $(OBJ_DIR)/nanoisa/verifier.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8) $(LDFLAGS)

.PHONY: test-nanolang-translator-stack-heights
test-nanolang-translator-stack-heights: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime $(OBJ_DIR)/nvm2c_stack_heights_reference
	NANOLANG_STACK_HEIGHTS_REFERENCE="$(OBJ_DIR)/nvm2c_stack_heights_reference" python3 -m unittest -v tests.test_nanolang_translator_stack_heights

# I compose ordinary operand, height/retain and shallow type checks in order.
$(OBJ_DIR)/nvm2c_function_body_reference: tests/nvm2c_function_body_reference.c $(NANOISA_DIR)/verifier.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) | $(OBJ_DIR)
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -I$(NANOISA_MODULE_DIR) -o $@ $< $(filter-out $(OBJ_DIR)/nanoisa/verifier.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8) $(LDFLAGS)

.PHONY: test-nanolang-translator-function-body
test-nanolang-translator-function-body: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime $(OBJ_DIR)/nvm2c_function_body_reference
	NANOLANG_FUNCTION_BODY_REFERENCE="$(OBJ_DIR)/nvm2c_function_body_reference" python3 -m unittest -v tests.test_nanolang_translator_function_body

# I compose ordinary unlinked module structure, declared depths and bodies.
$(OBJ_DIR)/nvm2c_module_verifier_reference: tests/nvm2c_module_verifier_reference.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) | $(OBJ_DIR)
	$(CC) $(CFLAGS) -o $@ $< $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS)

.PHONY: test-nanolang-translator-module-verifier
test-nanolang-translator-module-verifier: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime $(OBJ_DIR)/nvm2c_module_verifier_reference
	python3 -m unittest -v tests.test_nanolang_translator_module_verifier

test-units: test-nanolang-translator-module-verifier

.PHONY: test-empty-function-results
test-empty-function-results: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime
	python3 -m unittest -v tests.test_empty_function_results

test-units: test-empty-function-results

# I compare ordinary linked roots and every present flat-graph target.
$(OBJ_DIR)/nvm2c_linked_module_verifier_reference: tests/nvm2c_linked_module_verifier_reference.c tests/nvm2c_module_verifier_reference.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) | $(OBJ_DIR)
	$(CC) $(CFLAGS) -o $@ $< $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS)

.PHONY: test-nanolang-translator-linked-module-verifier
test-nanolang-translator-linked-module-verifier: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime $(OBJ_DIR)/nvm2c_linked_module_verifier_reference
	python3 -m unittest -v tests.test_nanolang_translator_linked_module_verifier

test-units: test-nanolang-translator-linked-module-verifier

# I qualify the affine walk's place dependency before local/bytecode admission.
$(OBJ_DIR)/nvm2c_reference_places_reference: tests/nvm2c_reference_places_reference.c $(NANOISA_DIR)/reference_places.c $(NANOISA_DIR)/reference_places.h | $(OBJ_DIR)
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o $@ $< $(NANOISA_DIR)/reference_places.c $(LDFLAGS)

.PHONY: test-nanolang-translator-reference-places
test-nanolang-translator-reference-places: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime $(OBJ_DIR)/nvm2c_reference_places_reference
	NANOLANG_REFERENCE_PLACES_REFERENCE="$(OBJ_DIR)/nvm2c_reference_places_reference" python3 -m unittest -v tests.test_nanolang_translator_reference_places

test-units: test-nanolang-translator-reference-places

# I compare shared affine local transitions before bytecode/profile admission.
$(OBJ_DIR)/nvm2c_affine_state_reference: tests/nvm2c_affine_state_reference.c tests/nvm2c_affine_model_reader.h $(NANOISA_DIR)/affine_state.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) | $(OBJ_DIR)
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -I$(NANOISA_MODULE_DIR) -o $@ $< $(filter-out $(OBJ_DIR)/nanoisa/affine_state.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8) $(LDFLAGS)

.PHONY: test-nanolang-translator-affine-state
test-nanolang-translator-affine-state: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime $(OBJ_DIR)/nvm2c_affine_state_reference
	NANOLANG_AFFINE_STATE_REFERENCE="$(OBJ_DIR)/nvm2c_affine_state_reference" python3 -m unittest -v tests.test_nanolang_translator_affine_state

test-units: test-nanolang-translator-affine-state

# I require source-level nominal mutation checks before any product publication.
.PHONY: test-nominal-record-array-mutation
test-nominal-record-array-mutation: $(COMPILER_C) nano_virt nano_vm $(if $(NANOLANG_SELFHOST_COMPILER),,bootstrap3)
	python3 -m unittest -v tests.test_nominal_record_array_mutation

test-units: test-nominal-record-array-mutation

# I retain concrete storage at generic empty-array value joins.
.PHONY: test-generic-empty-array-values
test-generic-empty-array-values: $(COMPILER_C) nano_virt nano_vm $(if $(NANOLANG_SELFHOST_COMPILER),,bootstrap3)
	python3 -m unittest -v tests.test_generic_empty_array_values

test-units: test-generic-empty-array-values

.PHONY: test-nanolang-translator-affine-graph
$(OBJ_DIR)/nvm2c_affine_graph_reference: tests/nvm2c_affine_graph_reference.c tests/nvm2c_affine_model_reader.h $(NANOISA_OBJECTS) $(NANOISA_UTF8) | $(OBJ_DIR)
	$(CC) $(CFLAGS) -o $@ tests/nvm2c_affine_graph_reference.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) $(LDFLAGS) -lm

test-nanolang-translator-affine-graph: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime $(OBJ_DIR)/nvm2c_affine_graph_reference
	NANOLANG_AFFINE_GRAPH_REFERENCE="$(OBJ_DIR)/nvm2c_affine_graph_reference" python3 -m unittest -v tests.test_nanolang_translator_affine_graph

test-units: test-nanolang-translator-affine-graph

.PHONY: test-nanovirt-emission-scopes
test-nanovirt-emission-scopes: $(COMPILER_C) nano_virt nano_vm
	@if [ -z "$(NANOLANG_SELFHOST_COMPILER)" ]; then $(MAKE) --no-print-directory bootstrap3; fi
	python3 -m unittest -v tests.test_nanovirt_emission_scopes

test-units: test-nanovirt-emission-scopes

.PHONY: test-regex-replacement-runtime
test-regex-replacement-runtime:
	python3 -m unittest -v tests.test_regex_replace_all_runtime

test-units: test-regex-replacement-runtime

# I compare CFG frame primitives before whole-function affine admission.
.PHONY: test-nanolang-translator-affine-frame
$(OBJ_DIR)/nvm2c_affine_frame_reference: tests/nvm2c_affine_frame_reference.c tests/nvm2c_affine_model_reader.h src/nanoisa/affine_bytecode.c src/nanoisa/affine_global_flow.h $(NANOISA_OBJECTS) $(NANOISA_UTF8) | $(OBJ_DIR)
	$(CC) $(CFLAGS) -o $@ tests/nvm2c_affine_frame_reference.c $(filter-out $(OBJ_DIR)/nanoisa/affine_bytecode.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8) $(LDFLAGS) -lm

test-nanolang-translator-affine-frame: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime $(OBJ_DIR)/nvm2c_affine_frame_reference
	NANOLANG_AFFINE_FRAME_REFERENCE="$(OBJ_DIR)/nvm2c_affine_frame_reference" python3 -m unittest -v tests.test_nanolang_translator_affine_frame.AffineFrame

test-units: test-nanolang-translator-affine-frame

.PHONY: test-nanolang-translator-affine-flow
test-nanolang-translator-affine-flow: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime $(OBJ_DIR)/nvm2c_affine_frame_reference
	NANOLANG_AFFINE_FRAME_REFERENCE="$(OBJ_DIR)/nvm2c_affine_frame_reference" python3 -m unittest -v tests.test_nanolang_translator_affine_frame.AffineFlow

test-units: test-nanolang-translator-affine-flow

# I preserve exact producer refusals while characterizing inferred copy views.
.PHONY: test-nvm2c-scalar-copy-shapes
test-nvm2c-scalar-copy-shapes: | $(OBJ_DIR)
	$(CC) $(CFLAGS) -I$(NANOISA_DIR) -o $(OBJ_DIR)/test_inferred_scalar_copies tests/nanoisa/test_inferred_scalar_copies.c $(NANOISA_DIR)/nvm2c_shape.c
	@$(OBJ_DIR)/test_inferred_scalar_copies

test-units: test-nvm2c-scalar-copy-shapes

.PHONY: test-native-scalar-copy-inference
test-native-scalar-copy-inference: nano_virt nano_vm nanoisa_dump nvm2c
	python3 -m unittest -v tests.test_native_scalar_copy_inference

test-units: test-native-scalar-copy-inference

.PHONY: test-native-nested-array-results
test-native-nested-array-results: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime
	python3 -m unittest -v tests.test_native_nested_array_result_inference

test-units: test-native-nested-array-results

.PHONY: test-eval-legacy-list-free test-carrier-legacy-list-free
test-eval-legacy-list-free: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_eval_legacy_list_free tests/test_eval_legacy_list_free.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(OBJ_DIR)/test_eval_legacy_list_free

$(OBJ_DIR)/eval_carrier_list_free_test.o: src/eval/carrier_values.c src/eval/carrier_values.h src/eval/carrier_heap.h $(HEADERS) Makefile.gnu | $(OBJ_DIR)
	$(CC) $(CFLAGS) -Dlist_int_free=nano_test_list_int_free -c $< -o $@

test-carrier-legacy-list-free: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(OBJ_DIR)/eval_carrier_list_free_test.o
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_carrier_legacy_list_free tests/test_carrier_legacy_list_free.c $(filter-out %/carrier_values.o,$(COMMON_OBJECTS)) $(OBJ_DIR)/eval_carrier_list_free_test.o $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(OBJ_DIR)/test_carrier_legacy_list_free

test-units: test-eval-legacy-list-free test-carrier-legacy-list-free

.PHONY: test-eval-carrier-root-selection
test-eval-carrier-root-selection: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_eval_carrier_root_selection tests/test_eval_carrier_root_selection.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(OBJ_DIR)/test_eval_carrier_root_selection

test-units: test-eval-carrier-root-selection

.PHONY: test-eval-carrier-field-metadata
test-eval-carrier-field-metadata: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_eval_carrier_field_metadata tests/test_eval_carrier_field_metadata.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(OBJ_DIR)/test_eval_carrier_field_metadata

test-units: test-eval-carrier-field-metadata

.PHONY: test-eval-carrier-field-walk
test-eval-carrier-field-walk: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_eval_carrier_field_walk tests/test_eval_carrier_field_walk.c $(filter-out %/carrier_runtime.o,$(COMMON_OBJECTS)) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(OBJ_DIR)/test_eval_carrier_field_walk

test-units: test-eval-carrier-field-walk

.PHONY: test-eval-carrier-pressure
test-eval-carrier-pressure: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_eval_carrier_pressure tests/test_eval_carrier_pressure.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(OBJ_DIR)/test_eval_carrier_pressure

test-units: test-eval-carrier-pressure

.PHONY: test-carrier-scalar-list-values test-eval-enum-list-values
test-carrier-scalar-list-values: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_carrier_scalar_list_values tests/test_carrier_scalar_list_values.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(OBJ_DIR)/test_carrier_scalar_list_values

test-eval-enum-list-values: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_eval_enum_list_values tests/test_eval_enum_list_values.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(OBJ_DIR)/test_eval_enum_list_values

test-units: test-carrier-scalar-list-values test-eval-enum-list-values

.PHONY: test-cseed-record-lists
test-cseed-record-lists: $(COMPILER_C)
	NANO_RECORD_LIST_COMPILER="$(abspath $(COMPILER_C))" python3 -m unittest -v tests.test_cseed_record_lists

test-units: test-cseed-record-lists

.PHONY: test-cseed-enum-lists
test-cseed-enum-lists: $(COMPILER_C)
	NANO_ENUM_LIST_COMPILER="$(abspath $(COMPILER_C))" python3 -m unittest -v tests.test_cseed_enum_lists

test-units: test-cseed-enum-lists

.PHONY: test-enum-int64-metadata
test-enum-int64-metadata: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_enum_int64_metadata tests/test_enum_int64_metadata.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	@$(OBJ_DIR)/test_enum_int64_metadata

test-units: test-enum-int64-metadata

.PHONY: test-type-metadata-queries
test-type-metadata-queries: tests/test_type_metadata_queries.c src/type_metadata_queries.inc src/nanolang.h
	@mkdir -p $(OBJ_DIR)
	$(CC) $(CFLAGS) -Isrc -o $(OBJ_DIR)/test_type_metadata_queries tests/test_type_metadata_queries.c $(LDFLAGS)
	@$(OBJ_DIR)/test_type_metadata_queries

test-units: test-type-metadata-queries

.PHONY: test-cseed-native-publication
test-cseed-native-publication: $(COMPILER_C)
	@NANOLANG_PUBLICATION_COMPILER="$(COMPILER_C)" python3 -m unittest tests.test_cseed_native_publication

.PHONY: test-source-c-imports test-source-c-graph-api
test-source-c-imports: $(COMPILER_C) test-source-c-graph-api
	@NANO_SOURCE_C_COMPILER="$(COMPILER_C)" python3 -m unittest tests.test_source_c_imports

test-source-c-graph-api: tests/test_source_c_graph_api.c tests/support/public_c_fixture_providers.c src/c_backend.c src/c_backend.h src/c_backend_values.inc
	@mkdir -p $(OBJ_DIR)
	$(CC) $(CFLAGS) -D_POSIX_C_SOURCE=200809L -Isrc -o $(OBJ_DIR)/test_source_c_graph_api tests/test_source_c_graph_api.c tests/support/public_c_fixture_providers.c $(LDFLAGS)
	@$(OBJ_DIR)/test_source_c_graph_api $(OBJ_DIR)/source_c_graph_api.c

test-units: test-source-c-imports

.PHONY: test-checker-rejected-declarations test-checker-rejected-declaration-cli
test-checker-rejected-declarations: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -UNDEBUG -o $(OBJ_DIR)/test_checker_rejected_declarations tests/test_checker_rejected_declarations.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	$(OBJ_DIR)/test_checker_rejected_declarations

test-checker-rejected-declaration-cli: $(BIN_DIR)/nanoc_c
	python3 -m unittest -v tests.test_checker_rejected_declarations

test-units: test-checker-rejected-declarations test-checker-rejected-declaration-cli

.PHONY: test-checker-owned-contexts
test-checker-owned-contexts: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_checker_owned_contexts tests/test_checker_owned_contexts.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	$(OBJ_DIR)/test_checker_owned_contexts

test-units: test-checker-owned-contexts

.PHONY: test-native-c-keywords
test-native-c-keywords: $(BIN_DIR)/nano $(BIN_DIR)/nanoc_c $(BIN_DIR)/nano_virt $(BIN_DIR)/nano_vm
	PYTHONPATH=. python3 -m unittest -v tests.test_native_c_names tests.test_native_keyword_bindings

# I compare the complete opcode predicate and bounded stack operations with C.
.PHONY: test-nanolang-translator-affine-operands
test-nanolang-translator-affine-operands: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime $(OBJ_DIR)/nvm2c_affine_frame_reference
	NANOLANG_AFFINE_FRAME_REFERENCE="$(OBJ_DIR)/nvm2c_affine_frame_reference" python3 -m unittest -v tests.test_nanolang_translator_affine_frame.AffineOperands

test-units: test-nanolang-translator-affine-operands

# I compare my scalar transfer leaf with the actual unchanged C instruction step.
.PHONY: test-nanolang-translator-affine-scalar
$(OBJ_DIR)/nvm2c_affine_scalar_reference: tests/nvm2c_affine_scalar_reference.c tests/nvm2c_affine_frame_reference.c tests/nvm2c_affine_model_reader.h src/nanoisa/affine_bytecode.c src/nanoisa/affine_global_flow.h $(NANOISA_OBJECTS) $(NANOISA_UTF8) | $(OBJ_DIR)
	$(CC) $(CFLAGS) -o $@ tests/nvm2c_affine_scalar_reference.c $(filter-out $(OBJ_DIR)/nanoisa/affine_bytecode.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8) $(LDFLAGS) -lm

test-nanolang-translator-affine-scalar: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime $(OBJ_DIR)/nvm2c_affine_scalar_reference
	NANOLANG_AFFINE_SCALAR_REFERENCE="$(OBJ_DIR)/nvm2c_affine_scalar_reference" python3 -m unittest -v tests.test_nanolang_translator_affine_scalar.AffineScalar

test-units: test-nanolang-translator-affine-scalar

# I compare my local transfer leaf with the actual unchanged C instruction step.
.PHONY: test-nanolang-translator-affine-locals
$(OBJ_DIR)/nvm2c_affine_locals_reference: tests/nvm2c_affine_locals_reference.c tests/nvm2c_affine_scalar_reference.c tests/nvm2c_affine_frame_reference.c tests/nvm2c_affine_model_reader.h src/nanoisa/affine_bytecode.c src/nanoisa/affine_global_flow.h $(NANOISA_OBJECTS) $(NANOISA_UTF8) | $(OBJ_DIR)
	$(CC) $(CFLAGS) -o $@ tests/nvm2c_affine_locals_reference.c $(filter-out $(OBJ_DIR)/nanoisa/affine_bytecode.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8) $(LDFLAGS) -lm

test-nanolang-translator-affine-locals: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime $(OBJ_DIR)/nvm2c_affine_locals_reference
	NANOLANG_AFFINE_LOCALS_REFERENCE="$(OBJ_DIR)/nvm2c_affine_locals_reference" python3 -m unittest -v tests.test_nanolang_translator_affine_locals.AffineLocals

test-units: test-nanolang-translator-affine-locals

# I compare exact global transfer and entry preconditions with the unchanged C step.
.PHONY: test-nanolang-translator-affine-globals
$(OBJ_DIR)/nvm2c_affine_globals_reference: tests/nvm2c_affine_globals_reference.c tests/nvm2c_affine_frame_reference.c tests/nvm2c_affine_model_reader.h src/nanoisa/affine_bytecode.c src/nanoisa/affine_global_flow.h $(NANOISA_OBJECTS) $(NANOISA_UTF8) | $(OBJ_DIR)
	$(CC) $(CFLAGS) -o $@ tests/nvm2c_affine_globals_reference.c $(filter-out $(OBJ_DIR)/nanoisa/affine_bytecode.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8) $(LDFLAGS) -lm

test-nanolang-translator-affine-globals: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime $(OBJ_DIR)/nvm2c_affine_globals_reference
	NANOLANG_AFFINE_GLOBALS_REFERENCE="$(OBJ_DIR)/nvm2c_affine_globals_reference" python3 -m unittest -v tests.test_nanolang_translator_affine_globals.AffineGlobals

test-units: test-nanolang-translator-affine-globals

# I compare all nine affine array operations with the unchanged C step.
.PHONY: test-nanolang-translator-affine-arrays
$(OBJ_DIR)/nvm2c_affine_arrays_reference: tests/nvm2c_affine_arrays_reference.c tests/nvm2c_affine_frame_reference.c tests/nvm2c_affine_model_reader.h src/nanoisa/affine_bytecode.c src/nanoisa/affine_array_flow.inc $(NANOISA_OBJECTS) $(NANOISA_UTF8) | $(OBJ_DIR)
	$(CC) $(CFLAGS) -o $@ tests/nvm2c_affine_arrays_reference.c $(filter-out $(OBJ_DIR)/nanoisa/affine_bytecode.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8) $(LDFLAGS) -lm

test-nanolang-translator-affine-arrays: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime $(OBJ_DIR)/nvm2c_affine_arrays_reference
	NANOLANG_AFFINE_ARRAYS_REFERENCE="$(OBJ_DIR)/nvm2c_affine_arrays_reference" python3 -m unittest -v tests.test_nanolang_translator_affine_arrays.AffineArrays

test-units: test-nanolang-translator-affine-arrays

# I compare complete owner/reference state using unchanged production sources.
.PHONY: test-nanolang-translator-affine-owners
$(OBJ_DIR)/nvm2c_affine_owners_reference: tests/nvm2c_affine_owners_reference.c tests/nvm2c_affine_owners_state.c tests/nvm2c_affine_frame_reference.c tests/nvm2c_affine_model_reader.h src/nanoisa/affine_bytecode.c src/nanoisa/affine_state.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) | $(OBJ_DIR)
	$(CC) $(CFLAGS) -o $@ tests/nvm2c_affine_owners_reference.c tests/nvm2c_affine_owners_state.c $(filter-out $(OBJ_DIR)/nanoisa/affine_bytecode.o $(OBJ_DIR)/nanoisa/affine_state.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8) $(LDFLAGS) -lm

test-nanolang-translator-affine-owners: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime $(OBJ_DIR)/nvm2c_affine_owners_reference
	NANOLANG_AFFINE_OWNERS_REFERENCE="$(OBJ_DIR)/nvm2c_affine_owners_reference" python3 -m unittest -v tests.test_nanolang_translator_affine_owners.AffineOwners

test-units: test-nanolang-translator-affine-owners

.PHONY: test-nanolang-translator-affine-aggregates
$(OBJ_DIR)/nvm2c_affine_aggregates_reference: tests/nvm2c_affine_aggregates_reference.c tests/nvm2c_affine_owners_state.c tests/nvm2c_affine_frame_reference.c tests/nvm2c_affine_model_reader.h src/nanoisa/affine_bytecode.c src/nanoisa/affine_state.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) | $(OBJ_DIR)
	$(CC) $(CFLAGS) -o $@ tests/nvm2c_affine_aggregates_reference.c tests/nvm2c_affine_owners_state.c $(filter-out $(OBJ_DIR)/nanoisa/affine_bytecode.o $(OBJ_DIR)/nanoisa/affine_state.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8) $(LDFLAGS) -lm

test-nanolang-translator-affine-aggregates: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime $(OBJ_DIR)/nvm2c_affine_aggregates_reference
	NANOLANG_AFFINE_AGGREGATES_REFERENCE="$(OBJ_DIR)/nvm2c_affine_aggregates_reference" python3 -m unittest -v tests.test_nanolang_translator_affine_aggregates.AffineAggregates

test-units: test-nanolang-translator-affine-aggregates

.PHONY: test-nanolang-translator-affine-effects
$(OBJ_DIR)/nvm2c_affine_effects_reference: tests/nvm2c_affine_effects_reference.c tests/nvm2c_affine_owners_state.c tests/nvm2c_affine_frame_reference.c tests/nvm2c_affine_model_reader.h src/nanoisa/affine_bytecode.c src/nanoisa/affine_state.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) | $(OBJ_DIR)
	$(CC) $(CFLAGS) -o $@ tests/nvm2c_affine_effects_reference.c tests/nvm2c_affine_owners_state.c $(filter-out $(OBJ_DIR)/nanoisa/affine_bytecode.o $(OBJ_DIR)/nanoisa/affine_state.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8) $(LDFLAGS) -lm

test-nanolang-translator-affine-effects: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime $(OBJ_DIR)/nvm2c_affine_effects_reference
	NANOLANG_AFFINE_EFFECTS_REFERENCE="$(OBJ_DIR)/nvm2c_affine_effects_reference" python3 -m unittest -v tests.test_nanolang_translator_affine_effects.AffineEffects

test-units: test-nanolang-translator-affine-effects

.PHONY: test-nanolang-translator-affine-value-calls
$(OBJ_DIR)/nvm2c_affine_value_calls_reference: tests/nvm2c_affine_value_calls_reference.c tests/nvm2c_affine_owners_state.c tests/nvm2c_affine_frame_reference.c tests/nvm2c_affine_model_reader.h src/nanoisa/affine_bytecode.c src/nanoisa/affine_state.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) | $(OBJ_DIR)
	$(CC) $(CFLAGS) -o $@ tests/nvm2c_affine_value_calls_reference.c tests/nvm2c_affine_owners_state.c $(filter-out $(OBJ_DIR)/nanoisa/affine_bytecode.o $(OBJ_DIR)/nanoisa/affine_state.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8) $(LDFLAGS) -lm

test-nanolang-translator-affine-value-calls: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime $(OBJ_DIR)/nvm2c_affine_value_calls_reference
	NANOLANG_AFFINE_VALUE_CALLS_REFERENCE="$(OBJ_DIR)/nvm2c_affine_value_calls_reference" python3 -m unittest -v tests.test_nanolang_translator_affine_value_calls.AffineValueCalls

test-units: test-nanolang-translator-affine-value-calls

.PHONY: test-nanolang-translator-affine-call-context
$(OBJ_DIR)/nvm2c_affine_call_context_reference: tests/nvm2c_affine_call_context_reference.c tests/nvm2c_affine_frame_reference.c tests/nvm2c_affine_model_reader.h src/nanoisa/affine_bytecode.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) | $(OBJ_DIR)
	$(CC) $(CFLAGS) -o $@ tests/nvm2c_affine_call_context_reference.c $(filter-out $(OBJ_DIR)/nanoisa/affine_bytecode.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8) $(LDFLAGS) -lm

test-nanolang-translator-affine-call-context: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime $(OBJ_DIR)/nvm2c_affine_call_context_reference
	NANOLANG_AFFINE_CALL_CONTEXT_REFERENCE="$(OBJ_DIR)/nvm2c_affine_call_context_reference" python3 -m unittest -v tests.test_nanolang_translator_affine_call_context.AffineCallContext

test-units: test-nanolang-translator-affine-call-context

.PHONY: test-nanolang-translator-affine-analysis-cache-shadows
test-nanolang-translator-affine-analysis-cache-shadows: nano_virt | $(OBJ_DIR)
	@perl -e 'alarm 600; exec @ARGV; die "I cannot execute the requested command: $$!\n"' ./bin/nano_virt tests/nvm2c_affine_analysis_cache_shadows.nano --emit-nvm -o $(OBJ_DIR)/nvm2c_affine_analysis_cache_shadows.nvm

test-units: test-nanolang-translator-affine-analysis-cache-shadows

.PHONY: test-nanolang-translator-affine-analysis-cache
$(OBJ_DIR)/nvm2c_affine_analysis_cache_reference: tests/nvm2c_affine_analysis_cache_reference.c tests/nvm2c_affine_frame_reference.c tests/nvm2c_affine_model_reader.h src/nanoisa/affine_bytecode.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) | $(OBJ_DIR)
	$(CC) $(CFLAGS) -o $@ tests/nvm2c_affine_analysis_cache_reference.c $(filter-out $(OBJ_DIR)/nanoisa/affine_bytecode.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8) $(LDFLAGS) -lm

test-nanolang-translator-affine-analysis-cache: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime $(OBJ_DIR)/nvm2c_affine_analysis_cache_reference
	NANOLANG_AFFINE_ANALYSIS_CACHE_REFERENCE="$(OBJ_DIR)/nvm2c_affine_analysis_cache_reference" python3 -m unittest -v tests.test_nanolang_translator_affine_analysis_cache.AffineAnalysisCache

test-units: test-nanolang-translator-affine-analysis-cache

.PHONY: test-nanolang-translator-affine-preflight-shadows
test-nanolang-translator-affine-preflight-shadows: nano_virt | $(OBJ_DIR)
	@perl -e 'alarm 600; exec @ARGV; die "I cannot execute the requested command: $$!\n"' ./bin/nano_virt tests/nvm2c_affine_preflight_shadows.nano --emit-nvm -o $(OBJ_DIR)/nvm2c_affine_preflight_shadows.nvm

test-units: test-nanolang-translator-affine-preflight-shadows

.PHONY: test-nanolang-translator-affine-preflight
$(OBJ_DIR)/nvm2c_affine_preflight_reference: tests/nvm2c_affine_preflight_reference.c tests/nvm2c_affine_frame_reference.c tests/nvm2c_affine_model_reader.h src/nanoisa/affine_bytecode.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) | $(OBJ_DIR)
	$(CC) $(CFLAGS) -o $@ tests/nvm2c_affine_preflight_reference.c $(filter-out $(OBJ_DIR)/nanoisa/affine_bytecode.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8) $(LDFLAGS) -lm

test-nanolang-translator-affine-preflight: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime $(OBJ_DIR)/nvm2c_affine_preflight_reference
	NANOLANG_AFFINE_PREFLIGHT_REFERENCE="$(OBJ_DIR)/nvm2c_affine_preflight_reference" python3 -m unittest -v tests.test_nanolang_translator_affine_preflight.AffinePreflight

test-units: test-nanolang-translator-affine-preflight

.PHONY: test-nanolang-translator-affine-analysis-shadows
test-nanolang-translator-affine-analysis-shadows: nano_virt | $(OBJ_DIR)
	@perl -e 'alarm 600; exec @ARGV; die "I cannot execute the requested command: $$!\n"' ./bin/nano_virt tests/nvm2c_affine_analysis_shadows.nano --emit-nvm -o $(OBJ_DIR)/nvm2c_affine_analysis_shadows.nvm

test-units: test-nanolang-translator-affine-analysis-shadows

.PHONY: test-nanolang-translator-affine-analysis
$(OBJ_DIR)/nvm2c_affine_analysis_reference: tests/nvm2c_affine_analysis_reference.c tests/nvm2c_affine_frame_reference.c tests/nvm2c_affine_model_reader.h src/nanoisa/affine_bytecode.c $(NANOISA_OBJECTS) $(NANOISA_UTF8) | $(OBJ_DIR)
	$(CC) $(CFLAGS) -o $@ tests/nvm2c_affine_analysis_reference.c $(filter-out $(OBJ_DIR)/nanoisa/affine_bytecode.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8) $(LDFLAGS) -lm

test-nanolang-translator-affine-analysis: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime $(OBJ_DIR)/nvm2c_affine_analysis_reference
	NANOLANG_AFFINE_ANALYSIS_REFERENCE="$(OBJ_DIR)/nvm2c_affine_analysis_reference" python3 -m unittest -v tests.test_nanolang_translator_affine_analysis.AffineAnalysis

test-units: test-nanolang-translator-affine-analysis

.PHONY: test-nanolang-translator-affine-public-shadows
test-nanolang-translator-affine-public-shadows: nano_virt | $(OBJ_DIR)
	@perl -e 'alarm 600; exec @ARGV; die "I cannot execute the requested command: $$!\n"' ./bin/nano_virt tests/nvm2c_affine_public_shadows.nano --emit-nvm -o $(OBJ_DIR)/nvm2c_affine_public_shadows.nvm

test-units: test-nanolang-translator-affine-public-shadows

.PHONY: test-nanolang-translator-affine-public
$(OBJ_DIR)/nvm2c_affine_public_reference: tests/nvm2c_affine_public_reference.c tests/nvm2c_affine_frame_reference.c tests/nvm2c_affine_model_reader.h src/nanoisa/affine_bytecode.c src/nanoisa/affine_effect_globals.inc $(NANOISA_OBJECTS) $(NANOISA_UTF8) | $(OBJ_DIR)
	$(CC) $(CFLAGS) -o $@ tests/nvm2c_affine_public_reference.c $(filter-out $(OBJ_DIR)/nanoisa/affine_bytecode.o,$(NANOISA_OBJECTS)) $(NANOISA_UTF8) $(LDFLAGS) -lm

test-nanolang-translator-affine-public: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime $(OBJ_DIR)/nvm2c_affine_public_reference
	NANOLANG_AFFINE_PUBLIC_REFERENCE="$(OBJ_DIR)/nvm2c_affine_public_reference" python3 -m unittest -v tests.test_nanolang_translator_affine_public.AffinePublic

test-units: test-nanolang-translator-affine-public

.PHONY: test-nanolang-translator-storage-kinds
test-nanolang-translator-storage-kinds: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime
	python3 -m unittest -v tests.test_nanolang_translator_storage_kinds

test-units: test-nanolang-translator-storage-kinds

.PHONY: test-nanolang-translator-carrier-masks
test-nanolang-translator-carrier-masks: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime
	python3 -m unittest -v tests.test_nanolang_translator_carrier_masks

test-units: test-nanolang-translator-carrier-masks

.PHONY: test-nanolang-translator-c-abi-types
test-nanolang-translator-c-abi-types: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime
	python3 -m unittest -v tests.test_nanolang_translator_c_abi_types

test-units: test-nanolang-translator-c-abi-types

.PHONY: test-nanolang-translator-representation-facts
test-nanolang-translator-representation-facts: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime
	python3 -m unittest -v tests.test_nanolang_translator_representation_facts

test-units: test-nanolang-translator-representation-facts

.PHONY: test-nanolang-translator-representation-shapes
test-nanolang-translator-representation-shapes: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime
	python3 -m unittest -v tests.test_nanolang_translator_representation_shapes

test-units: test-nanolang-translator-representation-shapes

.PHONY: test-nanolang-translator-representation-stack
test-nanolang-translator-representation-stack: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime
	python3 -m unittest -v tests.test_nanolang_translator_representation_stack

test-units: test-nanolang-translator-representation-stack

.PHONY: test-nanolang-translator-representation-joins
test-nanolang-translator-representation-joins: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime
	python3 -m unittest -v tests.test_nanolang_translator_representation_joins

test-units: test-nanolang-translator-representation-joins

# I require an explicit real NanoLang compiler for my five-route splitter test.
.PHONY: test-compiler-line-splitting
test-compiler-line-splitting: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime
	python3 -m unittest -v tests.test_compiler_line_splitting

.PHONY: test-eval-string-split
test-eval-string-split: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -UNDEBUG -o $(OBJ_DIR)/test_eval_string_split tests/test_eval_string_split.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	$(OBJ_DIR)/test_eval_string_split

test-units: test-eval-string-split

.PHONY: test-gc-registry-working-set
test-gc-registry-working-set: | $(OBJ_DIR)
	$(CC) $(CFLAGS) -UNDEBUG tests/test_gc_registry_working_set.c src/runtime/dyn_array.c src/runtime/gc_struct.c -o $(OBJ_DIR)/test_gc_registry_working_set $(LDFLAGS)
	$(OBJ_DIR)/test_gc_registry_working_set
	$(CC) $(CFLAGS) -UNDEBUG tests/test_gc_registry_growth_failure.c src/runtime/dyn_array.c src/runtime/gc_struct.c -o $(OBJ_DIR)/test_gc_registry_growth_failure $(LDFLAGS)
	$(OBJ_DIR)/test_gc_registry_growth_failure

.PHONY: test-gc-registry-working-set-sanitizers
test-gc-registry-working-set-sanitizers: | $(OBJ_DIR)
	$(CC) $(CFLAGS) -UNDEBUG -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer tests/test_gc_registry_working_set.c src/runtime/dyn_array.c src/runtime/gc_struct.c -o $(OBJ_DIR)/test_gc_registry_working_set_sanitized $(LDFLAGS)
	ASAN_OPTIONS=detect_leaks=$(if $(filter Darwin,$(UNAME_S)),0,1) $(OBJ_DIR)/test_gc_registry_working_set_sanitized
	$(CC) $(CFLAGS) -UNDEBUG -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer tests/test_gc_registry_growth_failure.c src/runtime/dyn_array.c src/runtime/gc_struct.c -o $(OBJ_DIR)/test_gc_registry_growth_failure_sanitized $(LDFLAGS)
	ASAN_OPTIONS=detect_leaks=$(if $(filter Darwin,$(UNAME_S)),0,1) $(OBJ_DIR)/test_gc_registry_growth_failure_sanitized

test-units: test-gc-registry-working-set test-gc-registry-working-set-sanitizers

.PHONY: test-nanovirt-qualified-record-projection
test-nanovirt-qualified-record-projection: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime
	python3 -m unittest -v tests.test_nanovirt_qualified_record_projection

test-units: test-nanovirt-qualified-record-projection

.PHONY: test-nvm2c-representation-join-allocation
test-nvm2c-representation-join-allocation: $(COMPILER_C)
	python3 -m unittest -v tests.test_nvm2c_representation_join_allocation

test-units: test-nvm2c-representation-join-allocation

.PHONY: test-eval-ephemeral-arrays-default
test-eval-ephemeral-arrays-default: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -UNDEBUG -o $(OBJ_DIR)/test_eval_ephemeral_arrays_default tests/test_eval_ephemeral_arrays_default.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	$(OBJ_DIR)/test_eval_ephemeral_arrays_default

.PHONY: test-eval-shadow-array-boundaries
test-eval-shadow-array-boundaries: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -UNDEBUG -o $(OBJ_DIR)/test_eval_shadow_array_boundaries tests/test_eval_shadow_array_boundaries.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	$(OBJ_DIR)/test_eval_shadow_array_boundaries

.PHONY: build-eval-shadow-array-review
build-eval-shadow-array-review: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -UNDEBUG -o $(OBJ_DIR)/test_eval_shadow_array_review tests/test_eval_shadow_array_review.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)

.PHONY: build-eval-shadow-array-entries
build-eval-shadow-array-entries: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -UNDEBUG -o $(OBJ_DIR)/test_eval_shadow_array_entries tests/test_eval_shadow_array_entries.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)

.PHONY: build-eval-shadow-array-partial
build-eval-shadow-array-partial: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -UNDEBUG -o $(OBJ_DIR)/test_eval_shadow_array_partial tests/test_eval_shadow_array_partial.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)

.PHONY: build-parser-spread-ownership
build-parser-spread-ownership: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -UNDEBUG -o $(OBJ_DIR)/test_parser_spread_ownership tests/test_parser_spread_ownership.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)

.PHONY: build-env-shadow-array-depth
build-env-shadow-array-depth: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -UNDEBUG -o $(OBJ_DIR)/test_env_shadow_array_depth tests/test_env_shadow_array_depth.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)

$(OBJ_DIR)/env_shadow_array_allocations.o: src/env.c tests/support/shadow_array_allocations.h $(HEADERS) Makefile.gnu | $(OBJ_DIR)
	$(CC) $(CFLAGS) -include tests/support/shadow_array_allocations.h -c $< -o $@

.PHONY: test-env-shadow-array-refusals
test-env-shadow-array-refusals: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(OBJ_DIR)/env_shadow_array_allocations.o
	$(CC) $(CFLAGS) -UNDEBUG -o $(OBJ_DIR)/test_env_shadow_array_refusals tests/test_env_shadow_array_refusals.c $(filter-out $(OBJ_DIR)/env.o,$(COMMON_OBJECTS)) $(OBJ_DIR)/env_shadow_array_allocations.o $(RUNTIME_OBJECTS) $(LDFLAGS)
	$(OBJ_DIR)/test_env_shadow_array_refusals

.PHONY: test-eval-caller-root-handoff
test-eval-caller-root-handoff: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(OBJ_DIR)/eval_carrier_runtime_allocations.o $(OBJ_DIR)/eval_carrier_values_allocations.o $(OBJ_DIR)/eval_carrier_heap_allocations.o
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/test_eval_caller_root_handoff tests/test_eval_caller_root_handoff.c $(filter-out $(OBJ_DIR)/eval/carrier_runtime.o $(OBJ_DIR)/eval/carrier_values.o $(OBJ_DIR)/eval/carrier_heap.o,$(COMMON_OBJECTS)) $(OBJ_DIR)/eval_carrier_runtime_allocations.o $(OBJ_DIR)/eval_carrier_values_allocations.o $(OBJ_DIR)/eval_carrier_heap_allocations.o $(RUNTIME_OBJECTS) $(LDFLAGS)
	$(OBJ_DIR)/test_eval_caller_root_handoff

test-units: test-eval-caller-root-handoff

$(OBJ_DIR)/eval_carrier_runtime_allocations.o: src/eval/carrier_runtime.c src/eval/carrier_runtime.h tests/support/carrier_value_allocations.h $(HEADERS) Makefile.gnu | $(OBJ_DIR)
	$(CC) $(CFLAGS) -include tests/support/carrier_value_allocations.h -c $< -o $@

.PHONY: test-native-pybridge
test-native-pybridge: $(COMPILER_C) nano_virt nano_vm nvm2c nvm2c-runtime
	python3 -m unittest -v tests.test_native_pybridge

test-units: test-native-pybridge

# I validate actual constant-folding exports with a freshly checked Coq checker.
.PHONY: test-formal-bridge formal-bridge-producer
formal-bridge-producer: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -o $(OBJ_DIR)/formal_constant_fold_bridge tests/formal_constant_fold_bridge.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)

test-formal-bridge: formal-bridge-producer
	@mkdir -p .test_output
	@bridge_root=$$(mktemp -d "$(CURDIR)/.test_output/formal-bridge-XXXXXXXX"); \
	python3 scripts/formal_bridge_cases.py --producer $(OBJ_DIR)/formal_constant_fold_bridge --output "$$bridge_root/cases"; \
	bash scripts/check_proofs_container.sh --bridge-cases "$$bridge_root/cases" --evidence "$$bridge_root/checked"; \
	printf '%s\n' "$$bridge_root" > .test_output/formal-bridge-latest

# I keep ordinary shadow ownership and every retained boundary executable.
.PHONY: test-eval-shadow-array-review test-eval-shadow-array-entries test-eval-shadow-array-partial test-env-shadow-array-depth test-env-shadow-array-width test-shadow-array-ownership

test-eval-shadow-array-review: build-eval-shadow-array-review
	$(OBJ_DIR)/test_eval_shadow_array_review container
	$(OBJ_DIR)/test_eval_shadow_array_review pending
	$(OBJ_DIR)/test_eval_shadow_array_review completed
	$(OBJ_DIR)/test_eval_shadow_array_review foreign-child
	$(OBJ_DIR)/test_eval_shadow_array_review cross-environment
	$(OBJ_DIR)/test_eval_shadow_array_review post-scope-return
	$(OBJ_DIR)/test_eval_shadow_array_review post-scope-argument

test-eval-shadow-array-entries: build-eval-shadow-array-entries
	$(OBJ_DIR)/test_eval_shadow_array_entries repl-return
	$(OBJ_DIR)/test_eval_shadow_array_entries repl-argument
	$(OBJ_DIR)/test_eval_shadow_array_entries program-argument
	$(OBJ_DIR)/test_eval_shadow_array_entries reentrant-repl-same
	$(OBJ_DIR)/test_eval_shadow_array_entries reentrant-repl-cross
	$(OBJ_DIR)/test_eval_shadow_array_entries reentrant-program-same
	$(OBJ_DIR)/test_eval_shadow_array_entries reentrant-program-cross

test-eval-shadow-array-partial: build-eval-shadow-array-partial
	$(OBJ_DIR)/test_eval_shadow_array_partial scalar 1
	$(OBJ_DIR)/test_eval_shadow_array_partial string 1
	$(OBJ_DIR)/test_eval_shadow_array_partial record 1
	$(OBJ_DIR)/test_eval_shadow_array_partial nested-record 1
	$(OBJ_DIR)/test_eval_shadow_array_partial first-element 0
	$(OBJ_DIR)/test_eval_shadow_array_partial map-normal 5
	$(OBJ_DIR)/test_eval_shadow_array_partial map-escape 4
	$(OBJ_DIR)/test_eval_shadow_array_partial filter-normal 5
	$(OBJ_DIR)/test_eval_shadow_array_partial filter-escape 3
	$(OBJ_DIR)/test_eval_shadow_array_partial reduce-normal 4
	$(OBJ_DIR)/test_eval_shadow_array_partial reduce-escape 3

test-env-shadow-array-depth: build-env-shadow-array-depth
	$(OBJ_DIR)/test_env_shadow_array_depth 250000 registry
	$(OBJ_DIR)/test_env_shadow_array_depth 250000 binding
	$(OBJ_DIR)/test_env_shadow_array_depth graph

test-env-shadow-array-width: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -UNDEBUG -o $(OBJ_DIR)/test_env_shadow_array_width tests/test_env_shadow_array_width.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	$(OBJ_DIR)/test_env_shadow_array_width registry
	$(OBJ_DIR)/test_env_shadow_array_width binding
	$(OBJ_DIR)/test_env_shadow_array_width export

test-shadow-array-ownership: test-eval-ephemeral-arrays-default test-eval-caller-root-handoff test-eval-shadow-array-boundaries test-repl-result-scopes test-eval-shadow-array-review test-eval-shadow-array-entries test-eval-shadow-array-partial test-env-shadow-array-depth test-env-shadow-array-width test-env-shadow-array-refusals

test-units: test-shadow-array-ownership

.PHONY: test-eval-public-temporary-arrays
test-eval-public-temporary-arrays: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(OBJ_DIR)/test_interpreter_ffi_native.so $(OBJ_DIR)/eval_io_faults.o $(OBJ_DIR)/eval_frame_metadata_test.o $(OBJ_DIR)/env_frame_metadata_test.o
	$(CC) $(CFLAGS) -UNDEBUG -o $(OBJ_DIR)/test_eval_public_temporary_arrays tests/test_eval_public_temporary_arrays.c $(filter-out $(OBJ_DIR)/eval.o $(OBJ_DIR)/env.o $(OBJ_DIR)/eval/eval_io.o,$(COMMON_OBJECTS)) $(OBJ_DIR)/eval_frame_metadata_test.o $(OBJ_DIR)/env_frame_metadata_test.o $(OBJ_DIR)/eval_io_faults.o $(RUNTIME_OBJECTS) $(LDFLAGS)
	$(OBJ_DIR)/test_eval_public_temporary_arrays

test-units: test-eval-public-temporary-arrays
# I retain owned spread operands through successful and refused parses.
.PHONY: build-parser-spread-ownership test-parser-spread-ownership

test-parser-spread-ownership: build-parser-spread-ownership
	$(OBJ_DIR)/test_parser_spread_ownership identifier
	$(OBJ_DIR)/test_parser_spread_ownership nested
	$(OBJ_DIR)/test_parser_spread_ownership call
	$(OBJ_DIR)/test_parser_spread_ownership repeat
	$(OBJ_DIR)/test_parser_spread_ownership error

test-units: test-parser-spread-ownership

# I qualify private binding buffers without changing public constructors.
.PHONY: test-env-record-storage
$(OBJ_DIR)/test_env_record_storage: tests/test_env_record_storage.c src/env.c src/eval/value_journal.inc src/eval/record_storage.inc $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -UNDEBUG -o $@ tests/test_env_record_storage.c $(filter-out $(OBJ_DIR)/env.o,$(COMMON_OBJECTS)) $(RUNTIME_OBJECTS) $(LDFLAGS)
test-env-record-storage: $(OBJ_DIR)/test_env_record_storage
	@python3 -c 'import sys; from tests.native_process import run_captured; r=run_captured([sys.argv[1]],timeout=60); sys.stdout.buffer.write(r.stdout); sys.stderr.buffer.write(r.stderr); sys.exit(r.returncode)' $(OBJ_DIR)/test_env_record_storage
test-units: test-env-record-storage

# I check my metadata copy bounds without changing original test recipes.
.PHONY: test-record-name-copy
$(OBJ_DIR)/test_record_name_copy: tests/test_record_name_copy.c src/env.c src/eval/value_journal.inc src/eval/record_storage.inc $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -UNDEBUG -o $@ tests/test_record_name_copy.c $(filter-out $(OBJ_DIR)/env.o,$(COMMON_OBJECTS)) $(RUNTIME_OBJECTS) $(LDFLAGS)
test-record-name-copy: $(OBJ_DIR)/test_record_name_copy
	@python3 -c 'import sys; from tests.native_process import run_captured; r=run_captured([sys.argv[1]],timeout=60); sys.stdout.buffer.write(r.stdout); sys.stderr.buffer.write(r.stderr); sys.exit(r.returncode)' $(OBJ_DIR)/test_record_name_copy
test-units: test-record-name-copy

.PHONY: test-vm-list-intrinsics
test-vm-list-intrinsics: $(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -UNDEBUG -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -o $(OBJ_DIR)/nanovm/test_list_intrinsics \
		tests/nanovm/test_list_intrinsics.c src/nanovm/heap_cycles.c src/nanovm/value.c src/nanovm/vm_ffi.c \
		$(filter-out $(OBJ_DIR)/nanovm/heap.o $(OBJ_DIR)/nanovm/heap_cycles.o $(OBJ_DIR)/nanovm/value.o $(OBJ_DIR)/nanovm/vm_ffi.o,$(NANOVM_OBJECTS)) \
		$(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
	ASAN_OPTIONS=detect_leaks=$(if $(filter Darwin,$(UNAME_S)),0,1) $(OBJ_DIR)/nanovm/test_list_intrinsics

.PHONY: test-compound-list-dispatch
test-compound-list-dispatch: $(COMPILER_C) nano_virt nano_vm nvm2c
	NANO_COMPOUND_NATIVE=1 python3 -m unittest -v tests.test_compound_list_dispatch

test-units: test-compound-list-dispatch test-vm-list-intrinsics

# I validate private packed clones while retaining every public name-copy test.
.PHONY: test-packed-record-copy
$(OBJ_DIR)/test_packed_record_copy: tests/test_packed_record_copy.c src/env.c src/eval/value_journal.inc src/eval/record_storage.inc $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -UNDEBUG -o $@ tests/test_packed_record_copy.c $(filter-out $(OBJ_DIR)/env.o,$(COMMON_OBJECTS)) $(RUNTIME_OBJECTS) $(LDFLAGS)
test-packed-record-copy: $(OBJ_DIR)/test_packed_record_copy
	@python3 -c 'import sys; from tests.native_process import run_captured; r=run_captured([sys.argv[1]],timeout=60); sys.stdout.buffer.write(r.stdout); sys.stderr.buffer.write(r.stderr); sys.exit(r.returncode)' $(OBJ_DIR)/test_packed_record_copy
test-units: test-packed-record-copy

# I exercise publication controls with fake outward commands and no native build.
.PHONY: test-release-publication
test-release-publication:
	@$(TIMEOUT_CMD) python3 -m unittest tests.test_release_publication

test-units: test-release-publication

# I qualify my combined private record experiment without changing existing recipes.
# I validate private Value-array copies without changing existing ownership fixtures.
.PHONY: test-private-value-copy
$(OBJ_DIR)/test_private_value_copy: tests/test_private_value_copy.c src/env.c src/eval/value_journal.inc src/eval/record_storage.inc $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -UNDEBUG -o $@ tests/test_private_value_copy.c $(filter-out $(OBJ_DIR)/env.o,$(COMMON_OBJECTS)) $(RUNTIME_OBJECTS) $(LDFLAGS)
test-private-value-copy: $(OBJ_DIR)/test_private_value_copy
	@python3 -c 'import sys; from tests.native_process import run_captured; r=run_captured([sys.argv[1]],timeout=60); sys.stdout.buffer.write(r.stdout); sys.stderr.buffer.write(r.stderr); sys.exit(r.returncode)' $(OBJ_DIR)/test_private_value_copy
test-units: test-private-value-copy

# I qualify exact array-operation names without changing original recipes.
.PHONY: test-builtin-array-operation-filter
$(OBJ_DIR)/test_builtin_array_filter_counter.o: tests/test_builtin_array_operation_filter.c src/builtins_registry.c src/builtins_registry.h | $(OBJ_DIR)
	$(CC) $(CFLAGS) -UNDEBUG -DNANO_ARRAY_FILTER_COUNTER_OBJECT -c $< -o $@
$(OBJ_DIR)/test_builtin_array_operation_filter: tests/test_builtin_array_operation_filter.c $(OBJ_DIR)/builtins_registry.o $(OBJ_DIR)/test_builtin_array_filter_counter.o
	$(CC) $(CFLAGS) -UNDEBUG -o $@ $^ $(LDFLAGS)
test-builtin-array-operation-filter: $(OBJ_DIR)/test_builtin_array_operation_filter
	@python3 -c 'import sys; from tests.native_process import run_captured; r=run_captured([sys.argv[1]],timeout=60); sys.stdout.buffer.write(r.stdout); sys.stderr.buffer.write(r.stderr); sys.exit(r.returncode)' $(OBJ_DIR)/test_builtin_array_operation_filter
test-units: test-builtin-array-operation-filter

# I compare actual receiver reads with counters absent and in separate observers.
PREBOUND_FIXTURE_FLAGS = -ffp-contract=off -fno-fast-math
PREBOUND_READ_LINK = $(filter-out $(OBJ_DIR)/eval.o,$(COMMON_OBJECTS)) $(RUNTIME_OBJECTS)
PREBOUND_READ_TRACE_LINK = $(filter-out $(OBJ_DIR)/tracing.o,$(PREBOUND_READ_LINK)) $(OBJ_DIR)/tracing_enabled_test.o
.PHONY: test-prebound-record-read
$(OBJ_DIR)/test_prebound_record_read: tests/test_prebound_record_read.c src/eval.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) $(PREBOUND_FIXTURE_FLAGS) -UNDEBUG -o $@ $< $(PREBOUND_READ_LINK) $(LDFLAGS)
$(OBJ_DIR)/test_prebound_record_read_counts: tests/test_prebound_record_read.c src/eval.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) $(PREBOUND_FIXTURE_FLAGS) -UNDEBUG -DNANO_PREBOUND_DIAGNOSTIC -o $@ $< $(PREBOUND_READ_LINK) $(LDFLAGS)
$(OBJ_DIR)/test_prebound_record_read_trace: tests/test_prebound_record_read.c src/eval.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(OBJ_DIR)/tracing_enabled_test.o
	$(CC) $(CFLAGS) $(PREBOUND_FIXTURE_FLAGS) -UNDEBUG -DNANO_INTERPRETER -o $@ $< $(PREBOUND_READ_TRACE_LINK) $(LDFLAGS)
$(OBJ_DIR)/test_prebound_record_read_trace_counts: tests/test_prebound_record_read.c src/eval.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(OBJ_DIR)/tracing_enabled_test.o
	$(CC) $(CFLAGS) $(PREBOUND_FIXTURE_FLAGS) -UNDEBUG -DNANO_INTERPRETER -DNANO_PREBOUND_DIAGNOSTIC -o $@ $< $(PREBOUND_READ_TRACE_LINK) $(LDFLAGS)
test-prebound-record-read: $(OBJ_DIR)/test_prebound_record_read $(OBJ_DIR)/test_prebound_record_read_counts $(OBJ_DIR)/test_prebound_record_read_trace $(OBJ_DIR)/test_prebound_record_read_trace_counts $(OBJ_DIR)/test_prebound_record_product
	python3 -c 'import sys; from tests.native_process import run_captured; r=run_captured([sys.argv[1]],timeout=60); sys.stdout.buffer.write(r.stdout); sys.stderr.buffer.write(r.stderr); sys.exit(r.returncode)' $(OBJ_DIR)/test_prebound_record_read
	python3 -c 'import sys; from tests.native_process import run_captured; r=run_captured([sys.argv[1]],timeout=60); sys.stdout.buffer.write(r.stdout); sys.stderr.buffer.write(r.stderr); sys.exit(r.returncode)' $(OBJ_DIR)/test_prebound_record_read_counts
	python3 -c 'import sys; from tests.native_process import run_captured; r=run_captured([sys.argv[1]],timeout=60); sys.stdout.buffer.write(r.stdout); sys.stderr.buffer.write(r.stderr); sys.exit(r.returncode)' $(OBJ_DIR)/test_prebound_record_read_trace
	python3 -c 'import sys; from tests.native_process import run_captured; r=run_captured([sys.argv[1]],timeout=60); sys.stdout.buffer.write(r.stdout); sys.stderr.buffer.write(r.stderr); sys.exit(r.returncode)' $(OBJ_DIR)/test_prebound_record_read_trace_counts
	python3 -c 'import sys; from tests.native_process import run_captured; r=run_captured([sys.argv[1]],timeout=60); sys.stdout.buffer.write(r.stdout); sys.stderr.buffer.write(r.stderr); sys.exit(r.returncode)' $(OBJ_DIR)/test_prebound_record_product

$(OBJ_DIR)/test_prebound_record_product: tests/test_prebound_record_product.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) $(PREBOUND_FIXTURE_FLAGS) -UNDEBUG -o $@ $< $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)

# I add construction, refusal and composed production-object controls.
COMBINED_ENV_LINK = $(filter-out $(OBJ_DIR)/env.o,$(COMMON_OBJECTS)) $(RUNTIME_OBJECTS)
$(OBJ_DIR)/test_private_value_copy_supplement: tests/test_private_value_copy_supplement.c tests/test_private_value_copy.c src/env.c src/eval/value_journal.inc src/eval/record_storage.inc $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS)  -UNDEBUG -o $@ $< $(COMBINED_ENV_LINK) $(LDFLAGS)
$(OBJ_DIR)/test_private_value_product: tests/test_private_value_product.c  $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS)  -UNDEBUG -o $@ $< $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
$(OBJ_DIR)/test_combined_record_callbacks: tests/test_combined_record_callbacks.c  $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) $(PREBOUND_FIXTURE_FLAGS) -UNDEBUG -o $@ $< $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)
$(OBJ_DIR)/test_prebound_record_supplement: tests/test_prebound_record_supplement.c tests/test_prebound_record_read.c src/eval.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) $(PREBOUND_FIXTURE_FLAGS) -UNDEBUG  -o $@ $< $(PREBOUND_READ_LINK) $(LDFLAGS)
$(OBJ_DIR)/test_prebound_record_supplement_counts: tests/test_prebound_record_supplement.c tests/test_prebound_record_read.c src/eval.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) $(PREBOUND_FIXTURE_FLAGS) -UNDEBUG -DNANO_PREBOUND_DIAGNOSTIC -o $@ $< $(PREBOUND_READ_LINK) $(LDFLAGS)
$(OBJ_DIR)/test_prebound_record_supplement_trace: tests/test_prebound_record_supplement.c tests/test_prebound_record_read.c src/eval.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(OBJ_DIR)/tracing_enabled_test.o
	$(CC) $(CFLAGS) $(PREBOUND_FIXTURE_FLAGS) -UNDEBUG -DNANO_INTERPRETER -o $@ $< $(PREBOUND_READ_TRACE_LINK) $(LDFLAGS)
$(OBJ_DIR)/test_prebound_record_supplement_trace_counts: tests/test_prebound_record_supplement.c tests/test_prebound_record_read.c src/eval.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(OBJ_DIR)/tracing_enabled_test.o
	$(CC) $(CFLAGS) $(PREBOUND_FIXTURE_FLAGS) -UNDEBUG -DNANO_INTERPRETER -DNANO_PREBOUND_DIAGNOSTIC -o $@ $< $(PREBOUND_READ_TRACE_LINK) $(LDFLAGS)

.PHONY: test-combined-private-records
test-combined-private-records: $(OBJ_DIR)/test_private_value_copy_supplement $(OBJ_DIR)/test_private_value_product $(OBJ_DIR)/test_combined_record_callbacks $(OBJ_DIR)/test_prebound_record_supplement $(OBJ_DIR)/test_prebound_record_supplement_counts $(OBJ_DIR)/test_prebound_record_supplement_trace $(OBJ_DIR)/test_prebound_record_supplement_trace_counts
	@python3 -c 'import sys; from tests.native_process import run_captured; r=run_captured([sys.argv[1]],timeout=60); sys.stdout.buffer.write(r.stdout); sys.stderr.buffer.write(r.stderr); sys.exit(r.returncode)' $(OBJ_DIR)/test_private_value_copy_supplement
	@python3 -c 'import sys; from tests.native_process import run_captured; r=run_captured([sys.argv[1]],timeout=60); sys.stdout.buffer.write(r.stdout); sys.stderr.buffer.write(r.stderr); sys.exit(r.returncode)' $(OBJ_DIR)/test_private_value_product
	@python3 -c 'import sys; from tests.native_process import run_captured; r=run_captured([sys.argv[1]],timeout=60); sys.stdout.buffer.write(r.stdout); sys.stderr.buffer.write(r.stderr); sys.exit(r.returncode)' $(OBJ_DIR)/test_combined_record_callbacks
	@python3 -c 'import sys; from tests.native_process import run_captured; r=run_captured([sys.argv[1]],timeout=60); sys.stdout.buffer.write(r.stdout); sys.stderr.buffer.write(r.stderr); sys.exit(r.returncode)' $(OBJ_DIR)/test_prebound_record_supplement
	@python3 -c 'import sys; from tests.native_process import run_captured; r=run_captured([sys.argv[1]],timeout=60); sys.stdout.buffer.write(r.stdout); sys.stderr.buffer.write(r.stderr); sys.exit(r.returncode)' $(OBJ_DIR)/test_prebound_record_supplement_counts
	@python3 -c 'import sys; from tests.native_process import run_captured; r=run_captured([sys.argv[1]],timeout=60); sys.stdout.buffer.write(r.stdout); sys.stderr.buffer.write(r.stderr); sys.exit(r.returncode)' $(OBJ_DIR)/test_prebound_record_supplement_trace
	@python3 -c 'import sys; from tests.native_process import run_captured; r=run_captured([sys.argv[1]],timeout=60); sys.stdout.buffer.write(r.stdout); sys.stderr.buffer.write(r.stderr); sys.exit(r.returncode)' $(OBJ_DIR)/test_prebound_record_supplement_trace_counts

# I retain my original scope and developer-tool controls after freshness removal.
.PHONY: test-release-scope
test-units: test-release-scope
test-release-scope:
	@$(TIMEOUT_CMD) python3 -m unittest tests.test_release_scope tests.test_check_markdown_links tests.test_document_pair

# I admit cache files through their opened descriptor before reading them.
.PHONY: test-hash-cache-input
test-hash-cache-input: $(OBJ_DIR)/cJSON.o $(OBJ_DIR)/utf8.o $(OBJ_DIR)/runtime/module_build_dir.o
	$(CC) $(CFLAGS) -UNDEBUG -o $(OBJ_DIR)/test_hash_cache_input tests/test_hash_cache_input.c $^ $(LDFLAGS)
	@python3 -c 'import sys; from tests.native_process import run_captured; r=run_captured([sys.argv[1]],timeout=15); sys.stdout.buffer.write(r.stdout); sys.stderr.buffer.write(r.stderr); sys.exit(r.returncode)' $(OBJ_DIR)/test_hash_cache_input
