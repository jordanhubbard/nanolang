# examples/Makefile - Build all nanolang examples
#
# Usage:
#   make              - Build all compiled examples
#   make all          - Build all compiled examples
#   make sdl          - Build SDL examples only
#   make ncurses      - Build NCurses examples only
#   make nl           - Build nanolang-only examples
#   make opengl       - Build OpenGL examples only
#   make mujoco       - Build MuJoCo examples only
#   make clean        - Remove build artifacts
#
# Naming Convention:
#   nl_*       - Nanolang-only examples (no external dependencies)
#   sdl_*      - SDL2 graphics examples
#   ncurses_*  - NCurses terminal UI examples
#   opengl_*   - OpenGL 3D graphics examples
#   mujoco_*   - MuJoCo simulation examples

BIN_DIR = ../bin
export NANO_BUILD_CACHE ?= $(abspath ../obj/module_cache)
# Backends:
#   c       - native executable through my C code generator
#   nanoisa - NanoISA bytecode for nano_vm (.nvm)
# Compatibility aliases: native -> c, vm -> nanoisa
EXAMPLES_BACKEND ?= c
EXAMPLES_BACKEND_NORMALIZED := $(EXAMPLES_BACKEND)
ifeq ($(EXAMPLES_BACKEND),native)
EXAMPLES_BACKEND_NORMALIZED := c
endif
ifeq ($(EXAMPLES_BACKEND),vm)
EXAMPLES_BACKEND_NORMALIZED := nanoisa
endif

BIN_SUFFIX ?=
COMPILER_FLAGS ?=
INTERPRETER ?= $(BIN_DIR)/nano

ifeq ($(EXAMPLES_BACKEND_NORMALIZED),c)
COMPILER ?= $(BIN_DIR)/nanoc_c
BIN_EXT =
else ifeq ($(EXAMPLES_BACKEND_NORMALIZED),nanoisa)
COMPILER ?= $(BIN_DIR)/nano_virt
COMPILER_FLAGS += --emit-nvm
BIN_EXT = .nvm
else
$(error Unsupported EXAMPLES_BACKEND '$(EXAMPLES_BACKEND)'. Use c or nanoisa)
endif

# Module path for import resolution and module building.
# When invoked from repo root (make -C examples), NANO_MODULE_PATH is passed in;
# otherwise default to repo modules relative to examples/.
NANO_MODULE_PATH ?= $(abspath ../modules)
export NANO_MODULE_PATH

# === Detect compilers with limited linking support ===
# nanoc_stage1/stage2 and nano_virt can only link built-in modules

IS_SELFHOSTED := $(or $(findstring nanoc_stage1,$(COMPILER)),$(findstring nanoc_stage2,$(COMPILER)),$(findstring nano_virt,$(COMPILER)))

# === Optional native module availability ===
# The readline module links libreadline via pkg-config. Skip readline-
# dependent examples when it is not installed so `make examples` stays green
# on hosts without the development package.
READLINE_AVAILABLE := $(shell \
	if [ "$$(uname -s)" = Darwin ]; then \
		kegs=/opt/homebrew/opt/readline/lib/pkgconfig:/usr/local/opt/readline/lib/pkgconfig; \
		export PKG_CONFIG_PATH="$${PKG_CONFIG_PATH:+$$PKG_CONFIG_PATH:}$$kegs"; \
	fi; \
	if command -v pkg-config >/dev/null 2>&1; then \
		pkg-config --exists readline >/dev/null 2>&1 && echo yes; \
	elif [ -x /opt/homebrew/bin/pkg-config ]; then \
		/opt/homebrew/bin/pkg-config --exists readline >/dev/null 2>&1 && echo yes; \
	fi)
# SDL2 links via pkg-config sdl2; ncurses/mujoco are probed by compiler/loader.
SDL_AVAILABLE := $(shell sh -c 'if command -v pkg-config >/dev/null 2>&1; then pkg-config --exists sdl2 >/dev/null 2>&1 && echo yes; elif [ -x /opt/homebrew/bin/pkg-config ]; then /opt/homebrew/bin/pkg-config --exists sdl2 >/dev/null 2>&1 && echo yes; fi')
NCURSES_AVAILABLE := $(shell sh -c 'if command -v pkg-config >/dev/null 2>&1 && (pkg-config --exists ncursesw >/dev/null 2>&1 || pkg-config --exists ncurses >/dev/null 2>&1); then echo yes; elif [ -x /opt/homebrew/bin/pkg-config ] && (/opt/homebrew/bin/pkg-config --exists ncursesw >/dev/null 2>&1 || /opt/homebrew/bin/pkg-config --exists ncurses >/dev/null 2>&1); then echo yes; elif command -v ncurses-config >/dev/null 2>&1; then echo yes; elif [ -f /usr/include/ncurses.h ] || [ -f /usr/local/include/ncurses.h ] || [ -f /opt/homebrew/include/ncurses.h ]; then echo yes; fi')
MUJOCO_AVAILABLE := $(shell sh -c 'for d in .nanolang/native/mujoco/include /opt/mujoco/include /usr/local/include modules/mujoco; do if [ -f "$$d/mujoco.h" ]; then echo yes; exit 0; fi; done; for fw in /Applications/MuJoCo.app/Contents/Frameworks /opt/homebrew/Caskroom/mujoco/*/mujoco.framework/.. ; do if [ -f "$$fw/mujoco.framework/Versions/Current/Headers/mujoco.h" ]; then echo yes; exit 0; fi; done')

# === Nanolang-Only Compiled Examples (nl_*) ===

NL_SOURCES := $(wildcard language/nl_*.nano)
# These eight compile and run under nanoc_c (5.2.0 audit, task 01a287cb), so the
# C build includes them; the self-hosted compilers keep their old exclusion.
NL_SELFHOSTED_EXCLUDE := \
	language/nl_pi_calculator.nano \
	language/nl_pi_chudnovsky.nano \
	language/nl_control_match.nano \
	language/nl_filter_map_fold.nano \
	language/nl_first_class_functions.nano \
	$(wildcard language/nl_function_*.nano)
# NanoISA backend cannot resolve module imports
ifeq ($(EXAMPLES_BACKEND_NORMALIZED),nanoisa)
NL_SOURCES := $(filter-out language/nl_boids.nano language/nl_random_sentence.nano language/nl_demo_selfhosting.nano,$(NL_SOURCES))
endif
# Self-hosted compiler can't link C-backed modules (readline, forth_see)
# Self-hosted compiler also doesn't know newer language keywords (resource, etc.)
ifneq ($(IS_SELFHOSTED),)
NL_SOURCES := $(filter-out language/nl_forth_interpreter.nano language/nl_affine_resource_demo.nano language/nl_ownership_borrows.nano $(NL_SELFHOSTED_EXCLUDE),$(NL_SOURCES))
endif
# nl_forth_interpreter imports the readline module; skip it when libreadline
# (pkg-config readline) is unavailable.
ifneq ($(READLINE_AVAILABLE),yes)
NL_SOURCES := $(filter-out language/nl_forth_interpreter.nano,$(NL_SOURCES))
endif

NL_EXAMPLES := $(patsubst language/%.nano,$(BIN_DIR)/%$(BIN_SUFFIX)$(BIN_EXT),$(NL_SOURCES))
NL_NAMES := $(sort $(patsubst $(BIN_DIR)/%,%,$(NL_EXAMPLES)))

# The Forth IDE PTY child. NanoISA Forth lives in the parent makefile as
# bin/nano_forth; bin/forth is that executable, not the old NanoLang interpreter.
FORTH_CLI :=
ifeq ($(EXAMPLES_BACKEND_NORMALIZED),c)
FORTH_CLI := $(BIN_DIR)/forth
endif

# === REPL Example ===

# The full REPL requires the readline module (READLINE_AVAILABLE probed above).
ifeq ($(READLINE_AVAILABLE),yes)
REPL_SOURCES := $(wildcard language/*_repl.nano)
else
REPL_SOURCES :=
endif
REPL_EXAMPLES := $(patsubst language/%.nano,$(BIN_DIR)/%$(BIN_SUFFIX)$(BIN_EXT),$(REPL_SOURCES))
REPL_NAMES := $(sort $(patsubst $(BIN_DIR)/%,%,$(REPL_EXAMPLES)))

# === Advanced Examples ===

# Always exclude: helper module
ADVANCED_EXCLUDE := advanced/math_helper.nano
# Missing modules (regex)
ADVANCED_EXCLUDE += advanced/regex_demo.nano advanced/regex_demo_simple.nano
# External C libraries needed (libevent, libuv, libc module, sqlite3, unicode FFI)
ADVANCED_EXCLUDE += advanced/event_example.nano advanced/uv_example.nano advanced/libc_demo.nano advanced/sqlite_simple.nano advanced/unicode_demo.nano
# SDL module dependencies
ADVANCED_EXCLUDE += advanced/module_introspection_demo.nano advanced/ui_code_display_demo.nano

ADVANCED_SOURCES := $(filter-out $(ADVANCED_EXCLUDE),$(wildcard advanced/*.nano))
ADVANCED_EXAMPLES := $(patsubst advanced/%.nano,$(BIN_DIR)/%$(BIN_SUFFIX)$(BIN_EXT),$(ADVANCED_SOURCES))
ADVANCED_NAMES := $(sort $(patsubst $(BIN_DIR)/%,%,$(ADVANCED_EXAMPLES)))

# === Data Examples ===

DATA_SOURCES := $(wildcard data/*.nano)
DATA_EXAMPLES := $(patsubst data/%.nano,$(BIN_DIR)/%$(BIN_SUFFIX)$(BIN_EXT),$(DATA_SOURCES))
DATA_NAMES := $(sort $(patsubst $(BIN_DIR)/%,%,$(DATA_EXAMPLES)))

# === API Lessons (api_lessons/) ===
# Single-file focused lessons for one module API surface.
# Headers carry `# Build: local` (always built) or `# Build: external-deps`
# (built only when the required libs are available).
# `external-deps` lessons import modules that link optional system libraries
# (GLUT, SDL2, audio, Python, ...). Skip them here so the STRICT `make
# examples` build stays green on hosts without those development packages;
# they are still built by `make examples-available` when their libs exist.
API_LESSONS_EXTERNAL := $(shell grep -lE 'Build:[[:space:]]*external-deps' api_lessons/*.nano 2>/dev/null)
API_LESSONS_EXCLUDE := $(API_LESSONS_EXTERNAL)
API_LESSONS_SOURCES := $(filter-out $(API_LESSONS_EXCLUDE),$(wildcard api_lessons/*.nano))
# Self-hosted compilers can't link many of the C-backed module helpers
ifneq ($(IS_SELFHOSTED),)
API_LESSONS_SOURCES :=
endif
API_LESSONS_EXAMPLES := $(patsubst api_lessons/%.nano,$(BIN_DIR)/%$(BIN_SUFFIX)$(BIN_EXT),$(API_LESSONS_SOURCES))
API_LESSONS_NAMES := $(sort $(patsubst $(BIN_DIR)/%,%,$(API_LESSONS_EXAMPLES)))
# External-deps lessons are still attempted (graceful) by examples-available.
API_LESSONS_EXTERNAL_EXAMPLES := $(patsubst api_lessons/%.nano,$(BIN_DIR)/%$(BIN_SUFFIX)$(BIN_EXT),$(API_LESSONS_EXTERNAL))
ifneq ($(IS_SELFHOSTED),)
API_LESSONS_EXTERNAL_EXAMPLES :=
endif

# === Verified Examples (formally proven NanoCore programs) ===

VERIFIED_SOURCES := $(wildcard verified/*.nano)
VERIFIED_EXAMPLES := $(patsubst verified/%.nano,$(BIN_DIR)/%$(BIN_SUFFIX)$(BIN_EXT),$(VERIFIED_SOURCES))
VERIFIED_NAMES := $(sort $(patsubst $(BIN_DIR)/%,%,$(VERIFIED_EXAMPLES)))

# === Debugging & Validation Examples ===

DEBUG_SOURCES := $(wildcard debug/*.nano)
DEBUG_EXAMPLES := $(patsubst debug/%.nano,$(BIN_DIR)/%$(BIN_SUFFIX)$(BIN_EXT),$(DEBUG_SOURCES))
DEBUG_NAMES := $(sort $(patsubst $(BIN_DIR)/%,%,$(DEBUG_EXAMPLES)))

# === Network Examples ===

# The http_* examples import modules/http_server, which links libuv
# (pkg_config libuv). Skip them when libuv is unavailable so STRICT `make
# examples` stays green on hosts without libuv development packages.
LIBUV_AVAILABLE := $(shell sh -c 'if command -v pkg-config >/dev/null 2>&1; then pkg-config --exists libuv >/dev/null 2>&1 && echo yes; elif [ -x /opt/homebrew/bin/pkg-config ]; then /opt/homebrew/bin/pkg-config --exists libuv >/dev/null 2>&1 && echo yes; fi')
NETWORK_EXCLUDE :=
ifneq ($(LIBUV_AVAILABLE),yes)
NETWORK_EXCLUDE += network/http_hello_world.nano network/http_static_server.nano
endif
NETWORK_SOURCES := $(filter-out $(NETWORK_EXCLUDE),$(wildcard network/*.nano))
# Self-hosted compiler can't link http_server.c; exclude all network examples
ifneq ($(IS_SELFHOSTED),)
NETWORK_SOURCES :=
endif
NETWORK_EXAMPLES := $(patsubst network/%.nano,$(BIN_DIR)/%$(BIN_SUFFIX)$(BIN_EXT),$(NETWORK_SOURCES))
NETWORK_NAMES := $(sort $(patsubst $(BIN_DIR)/%,%,$(NETWORK_EXAMPLES)))

# === 5.2.0 Feature Examples (nanoisa/, services/, repl/, ffi/) ===
# One directory per headline surface. Service examples name their compile-time
# grant in a `# Grants:` header; the build rules and the NanoVM coverage test
# read that line instead of keeping a second list here.
NANOISA_SOURCES := $(wildcard nanoisa/*.nano)
SERVICES_SOURCES := $(wildcard services/*.nano)
REPL_DEMO_SOURCES := $(wildcard repl/*.nano)
FFI_SOURCES := $(wildcard ffi/*.nano)
# Self-hosted compilers cannot link example-local C modules or bind NSI
# service catalogs.
ifneq ($(IS_SELFHOSTED),)
SERVICES_SOURCES :=
FFI_SOURCES :=
endif
FEATURE_SOURCES := $(NANOISA_SOURCES) $(SERVICES_SOURCES) $(REPL_DEMO_SOURCES) $(FFI_SOURCES)
FEATURE_EXAMPLES := $(foreach src,$(FEATURE_SOURCES),$(BIN_DIR)/$(basename $(notdir $(src)))$(BIN_SUFFIX)$(BIN_EXT))
FEATURE_NAMES := $(sort $(patsubst $(BIN_DIR)/%,%,$(FEATURE_EXAMPLES)))
# I read an example's grant flags from its `# Grants:` header line.
example_grants = $$(sed -n 's/^\# Grants:[[:space:]]*//p' $(1) | head -n 1)

# === Physics Examples ===

BULLET_AVAILABLE := $(shell pkg-config --exists bullet >/dev/null 2>&1 && echo yes || echo no)
PHYSICS_SOURCES := $(wildcard physics/*.nano)
PHYSICS_EXAMPLES := $(patsubst physics/%.nano,$(BIN_DIR)/%$(BIN_SUFFIX)$(BIN_EXT),$(PHYSICS_SOURCES))
PHYSICS_NAMES := $(sort $(patsubst $(BIN_DIR)/%,%,$(PHYSICS_EXAMPLES)))

ifeq ($(BULLET_AVAILABLE),no)
PHYSICS_SOURCES :=
PHYSICS_EXAMPLES :=
PHYSICS_NAMES :=
endif

# === Playground Examples ===
# playground_server imports modules/http_server (libuv). Skip the playground
# build when libuv is unavailable so STRICT `make examples` stays green.
ifeq ($(LIBUV_AVAILABLE),yes)
PLAYGROUND_SOURCES := $(wildcard playground/*.nano)
PLAYGROUND_EXAMPLES := $(patsubst playground/%.nano,$(BIN_DIR)/%$(BIN_SUFFIX)$(BIN_EXT),$(PLAYGROUND_SOURCES)) $(BIN_DIR)/playground$(BIN_SUFFIX)$(BIN_EXT)
else
PLAYGROUND_SOURCES :=
PLAYGROUND_EXAMPLES :=
endif
PLAYGROUND_NAMES := $(sort $(patsubst $(BIN_DIR)/%,%,$(PLAYGROUND_EXAMPLES)))

# === Root Examples ===

# sdl_example_launcher imports the SDL module; only build it when SDL2 exists.
ROOT_SOURCES := agentos_ipc_schema.nano ai_github_agent.nano nano_tools_lint.nano row_poly_records.nano run_examples.nano
ifeq ($(SDL_AVAILABLE),yes)
ROOT_SOURCES += sdl_example_launcher.nano
endif
ROOT_EXAMPLES := $(patsubst %.nano,$(BIN_DIR)/%$(BIN_SUFFIX)$(BIN_EXT),$(ROOT_SOURCES))
ROOT_NAMES := $(sort $(patsubst $(BIN_DIR)/%,%,$(ROOT_EXAMPLES)))

# === GPU Examples ===

ifeq ($(SDL_AVAILABLE),yes)
GPU_EXAMPLES := $(BIN_DIR)/julia_flow$(BIN_SUFFIX)$(BIN_EXT)
else
GPU_EXAMPLES :=
endif
GPU_NAMES := $(sort $(patsubst $(BIN_DIR)/%,%,$(GPU_EXAMPLES)))

# === OPL Examples ===

OPL_SOURCES := $(filter-out opl/opl_ast.nano opl/opl_codegen.nano opl/opl_compile.nano opl/opl_json.nano opl/opl_lexer.nano opl/opl_parser.nano opl/opl_validate.nano,$(wildcard opl/*.nano))
OPL_EXAMPLES := $(patsubst opl/%.nano,$(BIN_DIR)/%$(BIN_SUFFIX)$(BIN_EXT),$(OPL_SOURCES)) $(BIN_DIR)/opl$(BIN_SUFFIX)$(BIN_EXT)
OPL_NAMES := $(sort $(patsubst $(BIN_DIR)/%,%,$(OPL_EXAMPLES)))

# === SDL Examples (sdl_*) ===
# Require SDL2 library

GLFW_AVAILABLE := $(shell pkg-config --exists glfw3 2>/dev/null && echo yes || echo no)
GLEW_AVAILABLE := $(shell pkg-config --exists glew 2>/dev/null && echo yes || echo no)

SDL_GRAPHICS_SOURCES := $(wildcard graphics/sdl_*.nano)
# sdl_nanoviz requires GLFW (OpenGL windowing); skip when GLFW is not installed
ifeq ($(GLFW_AVAILABLE),no)
SDL_GRAPHICS_SOURCES := $(filter-out graphics/sdl_nanoviz.nano,$(SDL_GRAPHICS_SOURCES))
endif

ifeq ($(SDL_AVAILABLE),yes)
SDL_EXAMPLES = \
	$(patsubst graphics/%.nano,$(BIN_DIR)/%$(BIN_SUFFIX)$(BIN_EXT),$(SDL_GRAPHICS_SOURCES)) \
	$(patsubst audio/%.nano,$(BIN_DIR)/%$(BIN_SUFFIX)$(BIN_EXT),$(wildcard audio/sdl_*.nano)) \
	$(patsubst games/%.nano,$(BIN_DIR)/%$(BIN_SUFFIX)$(BIN_EXT),$(wildcard games/sdl_*.nano)) \
	$(BIN_DIR)/sdl_example_launcher$(BIN_SUFFIX)$(BIN_EXT) \
	$(BIN_DIR)/nano_emacs$(BIN_SUFFIX)$(BIN_EXT)
else
SDL_EXAMPLES =
endif
SDL_NAMES := $(sort $(patsubst $(BIN_DIR)/%,%,$(SDL_EXAMPLES)))

# === NCurses Examples (ncurses_*) ===
# Require ncurses library

ifeq ($(NCURSES_AVAILABLE),yes)
NCURSES_SOURCES := $(wildcard terminal/ncurses_*.nano)
else
NCURSES_SOURCES :=
endif
NCURSES_EXAMPLES := $(patsubst terminal/%.nano,$(BIN_DIR)/%$(BIN_SUFFIX)$(BIN_EXT),$(NCURSES_SOURCES))
NCURSES_NAMES := $(sort $(patsubst $(BIN_DIR)/%,%,$(NCURSES_EXAMPLES)))

# === OpenGL Examples (opengl_*) ===
# Require freeglut (or GLFW + GLEW)

GLUT_AVAILABLE := $(shell pkg-config --exists glut 2>/dev/null && echo yes || (pkg-config --exists freeglut 2>/dev/null && echo yes || echo no))

ifeq ($(GLUT_AVAILABLE),yes)
OPENGL_SOURCES := $(wildcard opengl/*.nano)
else
OPENGL_SOURCES :=
endif
OPENGL_EXAMPLES := $(patsubst opengl/%.nano,$(BIN_DIR)/%$(BIN_SUFFIX)$(BIN_EXT),$(OPENGL_SOURCES))
OPENGL_NAMES := $(sort $(patsubst $(BIN_DIR)/%,%,$(OPENGL_EXAMPLES)))

# === MuJoCo Examples (mujoco_*) ===

ifeq ($(MUJOCO_AVAILABLE),yes)
MUJOCO_HEADLESS_SOURCES := $(filter-out mujoco/mujoco_opengl_%.nano,$(wildcard mujoco/*.nano))
else
MUJOCO_HEADLESS_SOURCES :=
endif
ifeq ($(and $(filter yes,$(GLFW_AVAILABLE)),$(filter yes,$(GLEW_AVAILABLE))),yes)
MUJOCO_OPENGL_SOURCES := $(wildcard mujoco/mujoco_opengl_*.nano)
else
MUJOCO_OPENGL_SOURCES :=
endif
MUJOCO_SOURCES := $(MUJOCO_HEADLESS_SOURCES) $(MUJOCO_OPENGL_SOURCES)
MUJOCO_EXAMPLES := $(patsubst mujoco/%.nano,$(BIN_DIR)/%$(BIN_SUFFIX)$(BIN_EXT),$(MUJOCO_SOURCES))
MUJOCO_NAMES := $(sort $(patsubst $(BIN_DIR)/%,%,$(MUJOCO_EXAMPLES)))

# === Self-hosted compiler restrictions ===
# Self-hosted compiler can only link: fs.c, collections.c, json.c, cJSON.c, -lm
# It cannot link SDL2, ncurses, OpenGL, libevent, libuv, libcurl, or other external libs

ifneq ($(IS_SELFHOSTED),)
SDL_EXAMPLES :=
SDL_NAMES :=
NCURSES_SOURCES :=
NCURSES_EXAMPLES :=
NCURSES_NAMES :=
OPENGL_SOURCES :=
OPENGL_EXAMPLES :=
OPENGL_NAMES :=
MUJOCO_SOURCES :=
MUJOCO_EXAMPLES :=
MUJOCO_NAMES :=
ROOT_SOURCES :=
ROOT_EXAMPLES :=
ROOT_NAMES :=
PLAYGROUND_SOURCES :=
PLAYGROUND_EXAMPLES :=
PLAYGROUND_NAMES :=
REPL_SOURCES :=
REPL_EXAMPLES :=
REPL_NAMES :=
OPL_SOURCES :=
OPL_EXAMPLES :=
OPL_NAMES :=
endif

# NanoISA backend cannot resolve module imports
ifeq ($(EXAMPLES_BACKEND_NORMALIZED),nanoisa)
ADVANCED_SOURCES := $(filter-out advanced/stdlib_ast_demo.nano advanced/vector2d_demo.nano,$(ADVANCED_SOURCES))
ADVANCED_EXAMPLES := $(patsubst advanced/%.nano,$(BIN_DIR)/%$(BIN_SUFFIX)$(BIN_EXT),$(ADVANCED_SOURCES))
ADVANCED_NAMES := $(sort $(patsubst $(BIN_DIR)/%,%,$(ADVANCED_EXAMPLES)))
DATA_SOURCES := $(filter-out data/json_demo.nano,$(DATA_SOURCES))
DATA_EXAMPLES := $(patsubst data/%.nano,$(BIN_DIR)/%$(BIN_SUFFIX)$(BIN_EXT),$(DATA_SOURCES))
DATA_NAMES := $(sort $(patsubst $(BIN_DIR)/%,%,$(DATA_EXAMPLES)))
DEBUG_SOURCES :=
DEBUG_EXAMPLES :=
DEBUG_NAMES :=
endif

# === All Default Examples ===

ALL_EXAMPLES = \
	$(NL_EXAMPLES) \
	$(FORTH_CLI) \
	$(REPL_EXAMPLES) \
	$(ADVANCED_EXAMPLES) \
	$(DATA_EXAMPLES) \
	$(FEATURE_EXAMPLES) \
	$(API_LESSONS_EXAMPLES) \
	$(VERIFIED_EXAMPLES) \
	$(DEBUG_EXAMPLES) \
	$(NETWORK_EXAMPLES) \
	$(PHYSICS_EXAMPLES) \
	$(PLAYGROUND_EXAMPLES) \
	$(ROOT_EXAMPLES) \
	$(GPU_EXAMPLES) \
	$(OPL_EXAMPLES) \
	$(SDL_EXAMPLES) \
	$(NCURSES_EXAMPLES) \
	$(OPENGL_EXAMPLES) \
	$(MUJOCO_EXAMPLES)

# === All Example Sources (for VM / bytecode builds) ===
# The VM build lowers every example source into NanoISA bytecode with a
# distinguishing `vm_` prefix (bin/vm_<name>.nvm), run by bin/nano_vm.
#
# This list is deliberately NOT assembled from the native build's source
# variables. Those are filtered by host library availability (SDL2, ncurses,
# OpenGL, MuJoCo, Bullet, libuv, libreadline) because the native build has to
# link against them. I keep foreign calls as imports in bytecode, but execute
# dependency shadows during compilation. Those tests need their foreign
# libraries installed. Reusing the native filters meant examples silently vanished
# from the VM build instead of being compiled, and an example that is never
# attempted is not an example that passes.
#
# So I enumerate the example tree directly and subtract one explicit list of
# sources that are not standalone programs. A newly added example is therefore
# covered automatically and must lower to bytecode.

# I exclude only library sources that do not yet compile independently.
# Libraries accepted by NanoVirt stay in the bytecode coverage set even when
# the native CLI requires a main function.
VM_LIBRARY_SOURCES := \
	emacs/init.nano \
	ffi/native_checksum/native_checksum.nano \
	lib/launcher_ui.nano

# Sources the native compiler rejects too, so they are not NanoVirt gaps:
# a deliberately-invalid diagnostics fixture, generated OPL output, and
# unmaintained sketches with parse/type errors. `make examples` does not build
# these either. Each entry leaves this list when its source is fixed --
# tests/test_vm_examples_coverage.sh fails if one starts compiling, so the
# list cannot quietly outlive its reason.
VM_UNSUPPORTED_SOURCES := \
	diagnostics/llm_diags_type_mismatch.nano \
	opl/examples/output/hello.nano

VM_EXCLUDED_SOURCES := $(sort $(VM_LIBRARY_SOURCES) $(VM_UNSUPPORTED_SOURCES))

# Every .nano under examples/, path-relative to examples/.
ALL_NANO_SOURCES := $(shell find . -name '*.nano' -not -path './.*' | sed 's|^\./||' | sort)

ALL_VM_SOURCES := $(filter-out $(VM_EXCLUDED_SOURCES),$(ALL_NANO_SOURCES))

# === Targets ===

.PHONY: all build examples-available nl api-lessons verified opl sdl ncurses opengl mujoco debug clean help launcher vm-examples vm-launcher vm-launcher-sdl test test-forth run-forth forth forth-ide nano-emacs $(BIN_DIR)/forth

# Default: build all examples
all: build

# Build all examples (STRICT: fails if module dependencies missing)
# Run 'make modules' first to see what's needed
build: $(COMPILER) $(ALL_EXAMPLES) gpu-kernels
	@echo ""
	@echo "=========================================="
	@echo "✓ All Examples Built Successfully"
	@echo "=========================================="
	@echo ""
	@echo "Nanolang-only examples (nl_*):"
	@$(if $(strip $(NL_NAMES)),$(foreach ex,$(NL_NAMES),echo "  ./bin/$(ex)";),:)
	@echo ""
	@echo "REPL examples:"
	@$(if $(strip $(REPL_NAMES)),$(foreach ex,$(REPL_NAMES),echo "  ./bin/$(ex)";),:)
	@echo ""
	@echo "Advanced examples:"
	@$(if $(strip $(ADVANCED_NAMES)),$(foreach ex,$(ADVANCED_NAMES),echo "  ./bin/$(ex)";),:)
	@echo ""
	@echo "Data examples:"
	@$(if $(strip $(DATA_NAMES)),$(foreach ex,$(DATA_NAMES),echo "  ./bin/$(ex)";),:)
	@echo ""
	@echo "5.2.0 feature examples (nanoisa/, services/, repl/, ffi/):"
	@$(if $(strip $(FEATURE_NAMES)),$(foreach ex,$(FEATURE_NAMES),echo "  ./bin/$(ex)";),:)
	@echo ""
	@echo "API lessons (api_lessons/):"
	@$(if $(strip $(API_LESSONS_NAMES)),$(foreach ex,$(API_LESSONS_NAMES),echo "  ./bin/$(ex)";),:)
	@echo ""
	@echo "Verified examples (formally proven):"
	@$(if $(strip $(VERIFIED_NAMES)),$(foreach ex,$(VERIFIED_NAMES),echo "  ./bin/$(ex)";),:)
	@echo ""
	@echo "Debugging & Validation examples:"
	@$(if $(strip $(DEBUG_NAMES)),$(foreach ex,$(DEBUG_NAMES),echo "  ./bin/$(ex)";),:)
	@echo ""
	@echo "Network examples:"
	@$(if $(strip $(NETWORK_NAMES)),$(foreach ex,$(NETWORK_NAMES),echo "  ./bin/$(ex)";),:)
	@echo ""
	@echo "Physics examples:"
	@$(if $(strip $(PHYSICS_NAMES)),$(foreach ex,$(PHYSICS_NAMES),echo "  ./bin/$(ex)";),:)
	@echo ""
	@echo "Playground examples:"
	@$(if $(strip $(PLAYGROUND_NAMES)),$(foreach ex,$(PLAYGROUND_NAMES),echo "  ./bin/$(ex)";),:)
	@echo ""
	@echo "Tools & launchers:"
	@$(if $(strip $(ROOT_NAMES)),$(foreach ex,$(ROOT_NAMES),echo "  ./bin/$(ex)";),:)
	@echo ""
	@echo "GPU examples:"
	@$(if $(strip $(GPU_NAMES)),$(foreach ex,$(GPU_NAMES),echo "  ./bin/$(ex)";),:)
	@echo ""
	@echo "OPL examples:"
	@$(if $(strip $(OPL_NAMES)),$(foreach ex,$(OPL_NAMES),echo "  ./bin/$(ex)";),:)
	@echo ""
	@echo "SDL examples (sdl_*):"
	@$(if $(strip $(SDL_NAMES)),$(foreach ex,$(SDL_NAMES),echo "  ./bin/$(ex)";),:)
	@echo ""
	@echo "NCurses examples (ncurses_*):"
	@$(if $(strip $(NCURSES_NAMES)),$(foreach ex,$(NCURSES_NAMES),echo "  ./bin/$(ex)";),:)
	@echo ""
	@echo "OpenGL examples (opengl_*):"
	@$(if $(strip $(OPENGL_NAMES)),$(foreach ex,$(OPENGL_NAMES),echo "  ./bin/$(ex)";),:)
	@echo ""
	@echo "MuJoCo examples (mujoco_*):"
	@$(if $(strip $(MUJOCO_NAMES)),$(foreach ex,$(MUJOCO_NAMES),echo "  ./bin/$(ex)";),:)
	@echo ""
	@echo "To launch the example browser:"
	@echo "  cd examples && make launcher"
	@echo "  # or from repo root: make launcher"
	@echo ""

# Build examples (GRACEFUL: skip examples with missing dependencies)
# Useful for quick iteration when you don't have all system libraries
examples-available: $(COMPILER)
	@echo "Building available examples (skipping those with missing dependencies)..."
	@echo ""
	@$(MAKE) -k $(ALL_EXAMPLES) $(API_LESSONS_EXTERNAL_EXAMPLES) 2>&1 | grep -v "Skipping module" || true
	@echo ""
	@echo "=========================================="
	@echo "Available Examples Built"
	@echo "=========================================="
	@echo ""
	@echo "Note: Examples requiring unavailable modules were skipped."
	@echo "      Run 'make modules' to see what's needed for all examples."
	@echo ""

# Example launcher (SDL app-store style)
# Note: must run from repo root so relative paths (examples/icons/, examples/games/) resolve
#
# `build` omits sdl_example_launcher when SDL_AVAILABLE is no, so this target
# names the binary itself. Compiling it pulls in the SDL modules, which can
# auto-install libsdl2-dev. Executing a skipped binary was Error 127.
LAUNCHER_BIN := $(BIN_DIR)/sdl_example_launcher$(BIN_SUFFIX)$(BIN_EXT)
launcher: build $(LAUNCHER_BIN)
	@echo "Launching... (ESC or Quit to exit)"
	@cd .. && ./bin/sdl_example_launcher$(BIN_SUFFIX)$(BIN_EXT)

.PHONY: gpu-kernels
GPU_KERNEL_DIR := $(BIN_DIR)/gpu
GPU_KERNELS := \
	$(GPU_KERNEL_DIR)/matmul.ptx \
	$(GPU_KERNEL_DIR)/matmul.cl \
	$(GPU_KERNEL_DIR)/julia_flow.ptx \
	$(GPU_KERNEL_DIR)/julia_flow.cl

gpu-kernels: $(GPU_KERNELS)

$(GPU_KERNEL_DIR):
	mkdir -p $@

$(GPU_KERNEL_DIR)/matmul.ptx: gpu/matmul.nano $(COMPILER) | $(GPU_KERNEL_DIR)
	$(COMPILER) $< --target ptx -o $@

$(GPU_KERNEL_DIR)/matmul.cl: gpu/matmul.nano $(COMPILER) | $(GPU_KERNEL_DIR)
	$(COMPILER) $< --target opencl -o $@

$(GPU_KERNEL_DIR)/julia_flow.ptx: gpu/julia_flow.nano $(COMPILER) | $(GPU_KERNEL_DIR)
	$(COMPILER) $< --target ptx -o $@

$(GPU_KERNEL_DIR)/julia_flow.cl: gpu/julia_flow.nano $(COMPILER) | $(GPU_KERNEL_DIR)
	$(COMPILER) $< --target opencl -o $@

$(BIN_DIR)/julia_flow$(BIN_SUFFIX)$(BIN_EXT): gpu/julia_flow.nano $(COMPILER)
	@echo "Building $@..."
	$(COMPILER) $< $(COMPILER_FLAGS) -o $(BIN_DIR)/$(notdir $@)

# === NanoVM (sandboxed bytecode) example builds ===
# I compile every example source into NanoISA bytecode with a `vm_` prefix so a
# VM build sits alongside its native counterpart: examples/language/nl_hello.nano
# becomes bin/vm_nl_hello.nvm, run by bin/nano_vm. This demonstrates that I run
# my examples inside a sandbox as well as natively.
#
# Every eligible example must lower to bytecode. I report all failures before
# returning a non-zero status so one bad example does not hide the next one.
# I use my CI coverage budget unless an example or compiler timeout is set.
VM_COMPILER := $(BIN_DIR)/nano_virt
VM_RUNNER := $(BIN_DIR)/nano_vm

vm-examples: $(VM_COMPILER) $(VM_RUNNER)
	@echo "=========================================="
	@echo "Building NanoVM example bytecode (vm_*.nvm)"
	@echo "=========================================="
	@built=0; skipped=0; failures=''; \
	log=$$(mktemp "$${TMPDIR:-/tmp}/nano-vm-examples.XXXXXX") || exit 1; \
	trap 'rm -f "$$log"' 0; \
	all='$(ALL_VM_SOURCES)'; \
	for src in $$all; do \
	    [ -f "$$src" ] || { echo "  ✗ $$src (listed but missing)"; skipped=$$((skipped+1)); continue; }; \
	    base=$$(basename "$$src" .nano); \
	    dupes=$$(printf '%s\n' $$all | sed 's|.*/||' | grep -c "^$$base\.nano$$"); \
	    if [ "$$dupes" -gt 1 ]; then \
	        stem=$$(basename $$(dirname "$$src"))_$$base; \
	    else \
	        stem=$$base; \
	    fi; \
	    grants=$$(sed -n 's/^\# Grants:[[:space:]]*//p' "$$src" | head -n 1); \
	    if (cd .. && \
	        NANO_SHADOW_TIMEOUT_SECONDS="$${NANO_VM_EXAMPLE_SHADOW_TIMEOUT_SECONDS-$${NANO_SHADOW_TIMEOUT_SECONDS-60}}" \
	        "$(abspath $(VM_COMPILER))" "examples/$$src" $$grants --emit-nvm -o "$(abspath $(BIN_DIR))/vm_$$stem.nvm") >"$$log" 2>&1; then \
	        echo "  ✓ vm_$$stem.nvm"; \
	        built=$$((built+1)); \
	    else \
	        reason=$$(grep -m1 '^error:' "$$log" | sed 's/^error: //'); \
	        [ -n "$$reason" ] || reason=$$(tail -1 "$$log"); \
	        [ -n "$$reason" ] || reason="nano_virt exited $$? with no diagnostic (crash?)"; \
	        echo "  ⊘ skipped $$src ($$reason)"; \
	        failures="$$failures\n    $$src: $$reason"; \
	        skipped=$$((skipped+1)); \
	    fi; \
	done; \
	echo ""; \
	echo "NanoVM examples built: $$built, skipped: $$skipped"; \
	if [ "$$skipped" -ne 0 ]; then \
	    echo ""; \
	    echo "Every eligible example must lower to NanoISA bytecode. Skipped:"; \
	    printf "$$failures\n"; \
	    echo ""; \
	    echo "Fix the NanoVirt/compiler gap. Do not silence this by adding the"; \
	    echo "example to VM_EXCLUDED_SOURCES: that list is for sources the native"; \
	    echo "compiler rejects too, and tests/test_vm_examples_coverage.sh checks it."; \
	    exit 1; \
	fi; \
	echo "Run one with: ./bin/nano_vm bin/vm_<name>.nvm"; \
	echo "Browse them:  make vm-launcher"

# Console launcher that itself runs inside NanoVM and launches only the vm_
# bytecode samples through bin/nano_vm. Compiled to bytecode and executed by the
# VM, so the launcher and everything it starts stay in the sandbox.
vm-launcher: $(VM_COMPILER) $(VM_RUNNER) $(BIN_DIR)/vm_example_launcher.nvm
	@echo "Launching NanoVM example browser (inside the sandbox)..."
	@cd .. && ./bin/nano_vm bin/vm_example_launcher.nvm

$(BIN_DIR)/vm_example_launcher.nvm: vm_example_launcher.nano $(VM_COMPILER)
	@echo "Building $@ (NanoVM bytecode launcher)..."
	$(VM_COMPILER) $< --emit-nvm -o $@

# The full graphical SDL launcher, compiled to bytecode and run inside NanoVM.
# SDL/TTF/image and std FFI resolve through the co-process FFI loader, which
# dlopen()s each module's .build/lib*.dylib. Those shared libs are produced as a
# side effect of a native compile, so I build the native launcher first (which
# also validates the shadow tests), then emit and run the bytecode form.
vm-launcher-sdl: $(COMPILER) $(VM_COMPILER) $(VM_RUNNER) $(BIN_DIR)/sdl_example_launcher $(BIN_DIR)/vm_sdl_example_launcher.nvm
	@echo "Launching the graphical SDL launcher inside NanoVM..."
	@cd .. && ./bin/nano_vm bin/vm_sdl_example_launcher.nvm

# Build the SDL launcher native binary (produces the module .build/*.dylib libs
# the VM FFI loader needs) and then the bytecode form.
$(BIN_DIR)/vm_sdl_example_launcher.nvm: sdl_example_launcher.nano $(VM_COMPILER) $(BIN_DIR)/sdl_example_launcher
	@echo "Building $@ (NanoVM bytecode SDL launcher)..."
	$(VM_COMPILER) $< --emit-nvm -o $@

# NanoISA tour: one source, three execution routes, one expected output.
# native C (nanoc_c) -> NanoISA bytecode in nano_vm -> nvm2c-translated C.
NANOISA_TOUR_SRC := nanoisa/nanovirt_stack_machine.nano
NANOISA_TOUR_DIR := $(BIN_DIR)/nanoisa_tour
.PHONY: nanoisa-tour repl-session
nanoisa-tour:
	@$(MAKE) -C .. bin/nanoc_c nano_virt nano_vm nvm2c nanoisa_dump
	@mkdir -p $(NANOISA_TOUR_DIR)
	@$(BIN_DIR)/nanoc_c $(NANOISA_TOUR_SRC) -o $(NANOISA_TOUR_DIR)/native
	@$(BIN_DIR)/nano_virt $(NANOISA_TOUR_SRC) --emit-nvm -o $(NANOISA_TOUR_DIR)/stack_machine.nvm
	@$(BIN_DIR)/nvm2c $(NANOISA_TOUR_DIR)/stack_machine.nvm -o $(NANOISA_TOUR_DIR)/stack_machine.c
	@$(CC) -std=c11 -O1 $(NANOISA_TOUR_DIR)/stack_machine.c -o $(NANOISA_TOUR_DIR)/aot -lm
	@$(NANOISA_TOUR_DIR)/native > $(NANOISA_TOUR_DIR)/native.out
	@$(BIN_DIR)/nano_vm $(NANOISA_TOUR_DIR)/stack_machine.nvm > $(NANOISA_TOUR_DIR)/vm.out
	@$(NANOISA_TOUR_DIR)/aot > $(NANOISA_TOUR_DIR)/aot.out
	@echo "native : $$(cat $(NANOISA_TOUR_DIR)/native.out)"
	@echo "nano_vm: $$(cat $(NANOISA_TOUR_DIR)/vm.out)"
	@echo "nvm2c  : $$(cat $(NANOISA_TOUR_DIR)/aot.out)"
	@cmp -s $(NANOISA_TOUR_DIR)/native.out $(NANOISA_TOUR_DIR)/vm.out
	@cmp -s $(NANOISA_TOUR_DIR)/native.out $(NANOISA_TOUR_DIR)/aot.out
	@echo "NanoISA disassembly (start of main):"
	@$(BIN_DIR)/nanoisa dump $(NANOISA_TOUR_DIR)/stack_machine.nvm | grep -A6 -m1 '^.function main'
	@echo "✓ native, nano_vm and nvm2c agree"

# Scripted REPL session: I feed repl/repl_inventory.session to nanolang-repl
# and compare every `=> ` result line with repl/repl_inventory.expected.
repl-session:
	@$(MAKE) -C .. bin/nanolang-repl
	@cd .. && bin/nanolang-repl < examples/repl/repl_inventory.session > $(abspath $(BIN_DIR))/repl_inventory.transcript
	@sed 's/nano> /\n/g' $(BIN_DIR)/repl_inventory.transcript | sed -n 's/^=> //p' > $(BIN_DIR)/repl_inventory.results
	@cat $(BIN_DIR)/repl_inventory.transcript
	@echo ""
	@diff -u repl/repl_inventory.expected $(BIN_DIR)/repl_inventory.results
	@echo "✓ REPL session results match repl/repl_inventory.expected"

# Test: compile and run examples with output verification
test: $(COMPILER) $(BIN_DIR)/run_examples$(BIN_SUFFIX)$(BIN_EXT)
	@echo "Running example test suite..."
	@$(BIN_DIR)/run_examples$(BIN_SUFFIX)$(BIN_EXT) --compiler $(COMPILER) language
	@$(BIN_DIR)/run_examples$(BIN_SUFFIX)$(BIN_EXT) --compiler $(COMPILER) verified
	@echo ""
	@echo "All example tests passed!"

# I derive my standalone provider closure from the compiler's module manifest.
FORTH_SEE_SOURCES = $(addprefix ../modules/forth_see/,$(shell python3 -c 'import json; print(" ".join(json.load(open("../modules/forth_see/module.json"))["c_sources"]))'))
FORTH_SEE_BUILD_DIR ?= ../modules/forth_see/.build
$(FORTH_SEE_BUILD_DIR)/libforth_see.so: $(FORTH_SEE_SOURCES) ../modules/forth_see/module.json ../modules/forth_see/forth_see.h ../modules/nanoisa/nanoisa.h
	@mkdir -p "$(@D)"
	$(CC) -Wall -Wextra -Werror -std=c99 -D_GNU_SOURCE -fPIC -shared \
	    -I../modules/forth_see -I../modules/nanoisa -I../src/nanoisa -I../src \
	    -o $@ $(FORTH_SEE_SOURCES) -lm

# Explicit rule: compile nl_forth_interpreter.nano → bin/nl_forth_interpreter_vm (NVM bytecode, no extension)
# The pattern rule $(BIN_DIR)/nl_%$(BIN_EXT) won't match because target suffix (_vm) differs from source name.
$(BIN_DIR)/nl_forth_interpreter_vm: language/nl_forth_interpreter.nano $(BIN_DIR)/nano_virt
	@echo "Building $@..."
	$(BIN_DIR)/nano_virt $< --emit-nvm -o $@

../build/test_forth_see: ../tests/nanoisa/test_forth_see.c $(FORTH_SEE_BUILD_DIR)/libforth_see.so
	@mkdir -p ../build
	$(CC) -Wall -Wextra -Werror -std=c99 -I../modules/forth_see \
	    -o $@ $< -L$(FORTH_SEE_BUILD_DIR) -lforth_see

.PHONY: test-forth-see
test-forth-see: $(BIN_DIR)/nl_forth_interpreter_vm ../build/test_forth_see
	@DYLD_LIBRARY_PATH=$(FORTH_SEE_BUILD_DIR) \
	    LD_LIBRARY_PATH=$(FORTH_SEE_BUILD_DIR) \
	    ../build/test_forth_see $(BIN_DIR)/nl_forth_interpreter_vm

test-forth: test-forth-see
	@echo ""
	@echo "=========================================="
	@echo "Running Forth ANS test suite (280 tests)"
	@echo "=========================================="
	@cd .. && FORTH_FILE=examples/language/forth/run_tests.fs bin/nano_vm bin/nl_forth_interpreter_vm

run-forth: $(BIN_DIR)/nl_forth_interpreter_vm $(FORTH_SEE_BUILD_DIR)/libforth_see.so
	@cd .. && FORTH_INTERACTIVE=1 bin/nano_vm bin/nl_forth_interpreter_vm

$(BIN_DIR)/forth:
	@$(MAKE) -C .. bin/forth

$(BIN_DIR)/sdl_forth_ide$(BIN_SUFFIX)$(BIN_EXT): $(BIN_DIR)/forth

forth: $(BIN_DIR)/forth
	@cd .. && ./bin/forth --interactive

forth-ide: $(COMPILER) $(BIN_DIR)/forth $(BIN_DIR)/sdl_forth_ide$(BIN_SUFFIX)$(BIN_EXT)
	@echo "Launching Forth IDE..."
	@cd .. && ./bin/sdl_forth_ide$(BIN_SUFFIX)$(BIN_EXT)

$(BIN_DIR)/nano_emacs$(BIN_SUFFIX)$(BIN_EXT): emacs/nano_emacs.nano emacs/emacs_keys.nano emacs/emacs_buffer.nano emacs/init.nano $(COMPILER)
	@echo "Building nano_emacs_worker and $@..."
	$(MAKE) -C .. nano_emacs_worker
	$(COMPILER) $< $(COMPILER_FLAGS) -o $(BIN_DIR)/$(notdir $@)

nano-emacs: $(BIN_DIR)/nano_emacs$(BIN_SUFFIX)$(BIN_EXT)
	@echo "Launching Nano Emacs..."
	@cd .. && ./bin/nano_emacs$(BIN_SUFFIX)$(BIN_EXT)

# Category targets
nl: $(COMPILER) $(NL_EXAMPLES)
api-lessons: $(COMPILER) $(API_LESSONS_EXAMPLES)
	@echo ""
	@echo "API lessons built successfully!"
	@$(if $(strip $(API_LESSONS_NAMES)),$(foreach ex,$(API_LESSONS_NAMES),echo "  ./bin/$(ex)";),:)
	@echo ""
verified: $(COMPILER) $(VERIFIED_EXAMPLES)
	@echo ""
	@echo "Verified examples built successfully!"
	@echo "Run them:"
	@$(if $(strip $(VERIFIED_NAMES)),$(foreach ex,$(VERIFIED_NAMES),echo "  ./bin/$(ex)";),:)
	@echo ""
debug: $(COMPILER) $(DEBUG_EXAMPLES)
	@echo ""
	@echo "Debugging & Validation examples built successfully!"
	@echo "Run them:"
	@$(if $(strip $(DEBUG_NAMES)),$(foreach ex,$(DEBUG_NAMES),echo "  ./bin/$(ex)";),:)
	@echo ""
opl: $(COMPILER) $(OPL_EXAMPLES)
	@echo ""
	@echo "OPL DSL toolchain built successfully!"
	@echo "Try: ./bin/opl --help"
sdl: $(COMPILER) $(SDL_EXAMPLES)
ncurses: $(COMPILER) $(NCURSES_EXAMPLES)
opengl: $(COMPILER) $(OPENGL_EXAMPLES)
mujoco: $(COMPILER) $(MUJOCO_EXAMPLES)

# Ensure compiler exists
$(BIN_DIR)/nanoc:
	@$(MAKE) -C .. bin/nanoc

$(BIN_DIR)/nanoc_c:
	@$(MAKE) -C .. bin/nanoc_c

$(BIN_DIR)/nanoc_stage1:
	@$(MAKE) -C .. bootstrap1

$(BIN_DIR)/nanoc_stage2:
	@$(MAKE) -C .. bootstrap

$(BIN_DIR)/nano_virt:
	@$(MAKE) -C .. nano_virt

$(INTERPRETER):
	@$(MAKE) -C .. bin/nano

# === Build Rules ===

# Verified examples (in verified/ subdirectory)
$(BIN_DIR)/%$(BIN_SUFFIX)$(BIN_EXT): verified/%.nano $(COMPILER)
	@echo "Building $@..."
	$(COMPILER) $< $(COMPILER_FLAGS) -o $(BIN_DIR)/$(notdir $@)

# Debugging & validation examples (in debug/ subdirectory)
$(BIN_DIR)/logging_%$(BIN_SUFFIX)$(BIN_EXT): debug/logging_%.nano $(COMPILER)
	@echo "Building $@..."
	$(COMPILER) $< $(COMPILER_FLAGS) -o $(BIN_DIR)/$(notdir $@)

$(BIN_DIR)/coverage_demo$(BIN_SUFFIX)$(BIN_EXT): debug/coverage_demo.nano $(COMPILER)
	@echo "Building $@..."
	$(COMPILER) $< $(COMPILER_FLAGS) -o $(BIN_DIR)/$(notdir $@)

$(BIN_DIR)/property_test_%$(BIN_SUFFIX)$(BIN_EXT): debug/property_test_%.nano $(COMPILER)
	@echo "Building $@..."
	$(COMPILER) $< $(COMPILER_FLAGS) -o $(BIN_DIR)/$(notdir $@)

# OPL toolchain CLI (in opl/ subdirectory)
$(BIN_DIR)/opl$(BIN_SUFFIX)$(BIN_EXT): $(BIN_DIR)/opl_cli$(BIN_SUFFIX)$(BIN_EXT)
	@echo "Linking $@..."
	cp $(BIN_DIR)/opl_cli$(BIN_SUFFIX)$(BIN_EXT) $(BIN_DIR)/opl$(BIN_SUFFIX)$(BIN_EXT)

$(BIN_DIR)/opl_%$(BIN_SUFFIX)$(BIN_EXT): opl/opl_%.nano $(COMPILER)
	@echo "Building $@..."
	$(COMPILER) $< $(COMPILER_FLAGS) -o $(BIN_DIR)/$(notdir $@)

# Nanolang-only examples (now in language/ subdirectory)
$(BIN_DIR)/nl_%$(BIN_SUFFIX)$(BIN_EXT): language/nl_%.nano $(COMPILER)
	@echo "Building $@..."
	$(COMPILER) $< $(COMPILER_FLAGS) -o $(BIN_DIR)/$(notdir $@)

$(BIN_DIR)/%_repl$(BIN_SUFFIX)$(BIN_EXT): language/%_repl.nano $(COMPILER)
	@echo "Building $@..."
	$(COMPILER) $< $(COMPILER_FLAGS) -o $(BIN_DIR)/$(notdir $@)

# Advanced examples (in advanced/ subdirectory)
$(BIN_DIR)/%$(BIN_SUFFIX)$(BIN_EXT): advanced/%.nano $(COMPILER)
	@echo "Building $@..."
	$(COMPILER) $< $(COMPILER_FLAGS) -o $(BIN_DIR)/$(notdir $@)

# 5.2.0 feature examples. Service examples pass their declared grants so the
# compiler may run their service shadows; the catalog path is source-relative.
$(BIN_DIR)/%$(BIN_SUFFIX)$(BIN_EXT): nanoisa/%.nano $(COMPILER)
	@echo "Building $@..."
	$(COMPILER) $< $(COMPILER_FLAGS) -o $(BIN_DIR)/$(notdir $@)

$(BIN_DIR)/%$(BIN_SUFFIX)$(BIN_EXT): services/%.nano services/filesystem.nsi.json services/net.nsi.json $(COMPILER)
	@echo "Building $@..."
	$(COMPILER) $< $(call example_grants,$<) $(COMPILER_FLAGS) -o $(BIN_DIR)/$(notdir $@)

$(BIN_DIR)/%$(BIN_SUFFIX)$(BIN_EXT): repl/%.nano $(COMPILER)
	@echo "Building $@..."
	$(COMPILER) $< $(COMPILER_FLAGS) -o $(BIN_DIR)/$(notdir $@)

$(BIN_DIR)/%$(BIN_SUFFIX)$(BIN_EXT): ffi/%.nano $(wildcard ffi/*/*.nano ffi/*/*.c ffi/*/module.json) $(COMPILER)
	@echo "Building $@..."
	$(COMPILER) $< $(COMPILER_FLAGS) -o $(BIN_DIR)/$(notdir $@)

# Data examples (in data/ subdirectory)
$(BIN_DIR)/%$(BIN_SUFFIX)$(BIN_EXT): data/%.nano $(COMPILER)
	@echo "Building $@..."
	$(COMPILER) $< $(COMPILER_FLAGS) -o $(BIN_DIR)/$(notdir $@)

# API lesson examples (in api_lessons/ subdirectory) — all end in _api
$(BIN_DIR)/%_api$(BIN_SUFFIX)$(BIN_EXT): api_lessons/%_api.nano $(COMPILER)
	@echo "Building $@..."
	$(COMPILER) $< $(COMPILER_FLAGS) -o $(BIN_DIR)/$(notdir $@)

# Network examples (in network/ subdirectory)
$(BIN_DIR)/%$(BIN_SUFFIX)$(BIN_EXT): network/%.nano $(COMPILER)
	@echo "Building $@..."
	$(COMPILER) $< $(COMPILER_FLAGS) -o $(BIN_DIR)/$(notdir $@)

# Physics examples (in physics/ subdirectory)
$(BIN_DIR)/bullet_%$(BIN_SUFFIX)$(BIN_EXT): physics/bullet_%.nano $(COMPILER)
	@echo "Building $@..."
	$(COMPILER) $< $(COMPILER_FLAGS) -o $(BIN_DIR)/$(notdir $@)

# Playground examples
$(BIN_DIR)/playground_server$(BIN_SUFFIX)$(BIN_EXT): playground/playground_server.nano $(COMPILER)
	@echo "Building $@..."
	$(COMPILER) $< $(COMPILER_FLAGS) -o $(BIN_DIR)/$(notdir $@)

$(BIN_DIR)/playground$(BIN_SUFFIX)$(BIN_EXT): $(BIN_DIR)/playground_server$(BIN_SUFFIX)$(BIN_EXT)
	@echo "Linking $@..."
	cp $(BIN_DIR)/playground_server$(BIN_SUFFIX)$(BIN_EXT) $(BIN_DIR)/playground$(BIN_SUFFIX)$(BIN_EXT)

# Root examples
$(BIN_DIR)/agentos_ipc_schema$(BIN_SUFFIX)$(BIN_EXT): agentos_ipc_schema.nano $(COMPILER)
	@echo "Building $@..."
	$(COMPILER) $< $(COMPILER_FLAGS) -o $(BIN_DIR)/$(notdir $@)

$(BIN_DIR)/ai_github_agent$(BIN_SUFFIX)$(BIN_EXT): ai_github_agent.nano $(COMPILER)
	@echo "Building $@..."
	$(COMPILER) $< $(COMPILER_FLAGS) -o $(BIN_DIR)/$(notdir $@)

$(BIN_DIR)/nano_tools_lint$(BIN_SUFFIX)$(BIN_EXT): nano_tools_lint.nano $(COMPILER)
	@echo "Building $@..."
	$(COMPILER) $< $(COMPILER_FLAGS) -o $(BIN_DIR)/$(notdir $@)

$(BIN_DIR)/sdl_example_launcher$(BIN_SUFFIX)$(BIN_EXT): sdl_example_launcher.nano $(wildcard lib/*.nano) $(COMPILER)
	@echo "Building $@..."
	$(COMPILER) $< $(COMPILER_FLAGS) -o $(BIN_DIR)/$(notdir $@)

$(BIN_DIR)/run_examples$(BIN_SUFFIX)$(BIN_EXT): run_examples.nano $(COMPILER)
	@echo "Building $@..."
	$(COMPILER) $< $(COMPILER_FLAGS) -o $(BIN_DIR)/$(notdir $@)

$(BIN_DIR)/row_poly_records$(BIN_SUFFIX)$(BIN_EXT): row_poly_records.nano $(COMPILER)
	@echo "Building $@..."
	$(COMPILER) $< $(COMPILER_FLAGS) -o $(BIN_DIR)/$(notdir $@)

# Games (in games/ subdirectory)
$(BIN_DIR)/sdl_%$(BIN_SUFFIX)$(BIN_EXT): games/sdl_%.nano $(COMPILER)
	@echo "Building $@..."
	$(COMPILER) $< $(COMPILER_FLAGS) -o $(BIN_DIR)/$(notdir $@)

# Graphics (pattern rule for SDL graphics examples)
$(BIN_DIR)/sdl_%$(BIN_SUFFIX)$(BIN_EXT): graphics/sdl_%.nano $(COMPILER)
	@echo "Building $@..."
	$(COMPILER) $< $(COMPILER_FLAGS) -o $(BIN_DIR)/$(notdir $@)

# Audio (pattern rule for SDL audio examples)
$(BIN_DIR)/sdl_%$(BIN_SUFFIX)$(BIN_EXT): audio/sdl_%.nano $(COMPILER)
	@echo "Building $@..."
	$(COMPILER) $< $(COMPILER_FLAGS) -o $(BIN_DIR)/$(notdir $@)

# NCurses examples (in terminal/ subdirectory)
$(BIN_DIR)/ncurses_%$(BIN_SUFFIX)$(BIN_EXT): terminal/ncurses_%.nano $(COMPILER)
	@echo "Building $@..."
	$(COMPILER) $< $(COMPILER_FLAGS) -o $(BIN_DIR)/$(notdir $@)

# OpenGL examples (in opengl/ subdirectory)
$(BIN_DIR)/opengl_%$(BIN_SUFFIX)$(BIN_EXT): opengl/opengl_%.nano $(COMPILER)
	@echo "Building $@..."
	$(COMPILER) $< $(COMPILER_FLAGS) -o $(BIN_DIR)/$(notdir $@)

# MuJoCo examples (in mujoco/ subdirectory)
$(BIN_DIR)/mujoco_%$(BIN_SUFFIX)$(BIN_EXT): mujoco/mujoco_%.nano $(COMPILER)
	@echo "Building $@..."
	$(COMPILER) $< $(COMPILER_FLAGS) -o $(BIN_DIR)/$(notdir $@)

# === Clean ===

clean:
	@echo "Cleaning example binaries..."
	cd .. && python3 scripts/clean_build_trees.py \
		$(foreach file,$(ALL_EXAMPLES),--file "$(abspath $(file))") \
		--root "$(abspath $(GPU_KERNEL_DIR))" \
		$(foreach file,$(wildcard $(BIN_DIR)/*.dSYM),--root "$(abspath $(file))") \
		--cache "$(abspath ../obj/module_cache)" --cache "$(abspath $(NANO_BUILD_CACHE))"
	@echo "I retain local and shared module caches for existing bytecode."
	@echo "Done"

# === Help ===

help:
	@echo "Nanolang Examples Makefile"
	@echo ""
	@echo "Configuration:"
	@echo "  EXAMPLES_BACKEND=c|nanoisa              (default: c)"
	@echo "  COMPILER=../bin/nanoc_stage1           (override compiler explicitly)"
	@echo "  BIN_SUFFIX=_stage2                     (avoid output collisions)"
	@echo ""
	@echo "Targets:"
	@echo "  make              - Build all examples (default)"
	@echo "  make build        - Build all examples"
	@echo "  make launcher     - Launch example browser (app store UI)"
	@echo "  make nl           - Build nanolang-only examples"
	@echo "  make sdl          - Build SDL examples"
	@echo "  make ncurses      - Build NCurses examples"
	@echo "  make opengl       - Build OpenGL examples"
	@echo "  make mujoco       - Build MuJoCo examples"
	@echo "  make forth        - Launch the standalone Forth CLI"
	@echo "  make forth-ide    - Launch the SDL Forth IDE"
	@echo "  make nano-emacs   - Launch the SDL Nano Emacs editor"
	@echo "  make nanoisa-tour - Run nanoisa/ natively, in nano_vm and via nvm2c"
	@echo "  make repl-session - Drive nanolang-repl with repl/repl_inventory.session"
	@echo "  make clean        - Remove build artifacts"
	@echo ""
	@echo "Naming Convention:"
	@echo "  nl_*       - Nanolang-only (no external deps)"
	@echo "  sdl_*      - SDL2 graphics"
	@echo "  ncurses_*  - NCurses terminal UI"
	@echo "  opengl_*   - OpenGL 3D graphics"
	@echo "  mujoco_*   - MuJoCo simulation examples"
	@echo ""
