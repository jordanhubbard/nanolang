#include "runtime/shadow_timeout.h"
#include "runtime/ffi_path.h"
#include "nanoisa/regex_host_contracts.h"
#include "nanolang.h"
#include "module_builder.h"
#include "nanovirt/codegen.h"
#include "nanovirt/wrapper_gen.h"
#include "nanoisa/nvm_format.h"
#include "nanoisa/verifier.h"
#include "../../modules/nanoisa/nanoisa.h"
#include "nanovm/vm.h"
#include "nanovm/vm_ffi.h"
#include "nanovm/value.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#include <time.h>

#include "shadow_runner.h"

/* I already lower NanoLang imports into bytecode. Here I build only their
 * manifest-backed foreign support, including transitive imports. */


void free_ffi_bindings(FfiBinding *bindings, int count) {
    if (!bindings) return;
    for (int i = 0; i < count; i++) {
        free(bindings[i].artifact);
        if (!bindings[i].borrowed_metadata) module_metadata_free(bindings[i].metadata);
    }
    free(bindings);
}

/* I compare the source annotation as well as its erased wire tag (#1187). */
static bool regex_source_type(Type type, const char *name, uint8_t tag) {
    if (tag == TAG_OPAQUE)
        return (type == TYPE_STRUCT || type == TYPE_OPAQUE) && name && !strcmp(name, "Regex");
    return (tag == TAG_STRING && type == TYPE_STRING) ||
           (tag == TAG_INT && type == TYPE_INT) ||
           (tag == TAG_ARRAY && type == TYPE_ARRAY) ||
           (tag == TAG_VOID && type == TYPE_VOID);
}

/* The provider module must itself declare the opaque Regex type and exactly
 * one extern with the declared runtime signature, array element included. */
static bool regex_source_contract(ASTNode *ast, const NanoRegexHostContract *contract) {
    if (!ast || ast->type != AST_PROGRAM || !contract) return false;
    ASTNode *declaration = NULL;
    bool opaque = false;
    for (int i = 0; i < ast->as.program.count; ++i) {
        ASTNode *item = ast->as.program.items[i];
        if (item->type == AST_OPAQUE_TYPE && !strcmp(item->as.opaque_type.name, "Regex")) opaque = true;
        if (item->type != AST_FUNCTION || !item->as.function.is_extern ||
            strcmp(item->as.function.name, contract->name)) continue;
        if (declaration) return false;
        declaration = item;
    }
    if (!opaque || !declaration || declaration->as.function.param_count != contract->argc ||
        !regex_source_type(declaration->as.function.return_type,
                           declaration->as.function.return_struct_type_name, contract->result)) return false;
    if (contract->result == TAG_ARRAY && declaration->as.function.return_element_type !=
        (contract->array_element == TAG_INT ? TYPE_INT : TYPE_STRING)) return false;
    for (int i = 0; i < contract->argc; ++i) {
        Parameter *parameter = &declaration->as.function.params[i];
        if (!regex_source_type(parameter->type, parameter->struct_type_name, contract->parameters[i])) return false;
    }
    return true;
}

/* After artifact selection, I give an exact std/regex runtime declaration the
 * canonical empty builtin namespace that nvm2c and the VM bind by signature.
 * A selected artifact, any explicit module manifest (including library-only),
 * a different signature or array family, or a provider without the opaque
 * Regex type keeps its source namespace and stays refused natively. */
static bool normalize_regex_runtime_imports(NvmModule *module, ModuleList *modules,
                                            FfiBinding *bindings, const char *input) {
    for (uint32_t i = 0; i < module->import_count; i++) {
        NvmImportEntry *imp = &module->imports[i];
        if (imp->kind != NVM_IMPORT_FFI) continue;
        const char *name = nvm_get_string(module, imp->module_name_idx);
        const NanoRegexHostContract *regex = nano_regex_host_contract(
            nvm_get_string(module, imp->function_name_idx));
        if (!name || !name[0] || !regex) continue;
        bool exact = imp->param_count == regex->argc && imp->return_type == regex->result &&
            (!regex->argc || (module->import_param_types && module->import_param_types[i]));
        for (uint16_t p = 0; exact && p < imp->param_count; ++p)
            if (module->import_param_types[i][p] != regex->parameters[p]) exact = false;
        if (!exact) continue;
        const char *resolved = resolve_module_path(name, input);
        char *canonical = realpath(resolved ? resolved : name, NULL);
        free((void *)resolved);
        bool runtime = false;
        for (int j = 0; j < modules->count; j++) {
            char *candidate = realpath(modules->module_paths[j], NULL);
            bool match = strcmp(name, modules->module_paths[j]) == 0 ||
                         (canonical && candidate && strcmp(canonical, candidate) == 0);
            free(candidate);
            if (!match) continue;
            runtime = !bindings[j].artifact && !bindings[j].metadata &&
                regex_source_contract(get_cached_module_ast(modules->module_paths[j]), regex);
            break;
        }
        free(canonical);
        if (!runtime) continue;
        uint32_t empty = nvm_add_string(module, "", 0);
        if (empty == UINT32_MAX) return false;
        imp->module_name_idx = empty;
    }
    return true;
}

bool bind_ffi_imports(NvmModule *module, ModuleList *modules,
                             FfiBinding *bindings, const char *input, Environment *env) {
    for (uint32_t i = 0; i < module->import_count; i++) {
        NvmImportEntry *imp = &module->imports[i];
        const char *name = nvm_get_string(module, imp->module_name_idx);
        if (!name || !name[0]) continue;
        const char *resolved = resolve_module_path(name, input);
        char *canonical = realpath(resolved ? resolved : name, NULL);
        free((void *)resolved);
        for (int j = 0; j < modules->count; j++) {
            if (!bindings[j].artifact) continue;
            char *candidate = realpath(modules->module_paths[j], NULL);
            bool match = strcmp(name, modules->module_paths[j]) == 0 ||
                         (canonical && candidate && strcmp(canonical, candidate) == 0);
            free(candidate);
            if (!match) continue;
            ModuleBuildMetadata *metadata = bindings[j].metadata;
            const char *symbol = nvm_get_string(module, imp->function_name_idx);
            for (size_t a = 0; a < metadata->callback_adapters_count; a++) {
                const ModuleCallbackAdapter *adapter = &metadata->callback_adapters[a];
                if (!symbol || strcmp(symbol, adapter->function_name)) continue;
                ASTNode *ast = get_cached_module_ast(modules->module_paths[j]);
                ASTNode *declaration = NULL;
                for (int d = 0; ast && d < ast->as.program.count; d++) {
                    ASTNode *item = ast->as.program.items[d];
                    if (item->type == AST_FUNCTION && item->as.function.is_extern &&
                        !strcmp(item->as.function.name, symbol)) {
                        if (declaration) { free(canonical); return false; }
                        declaration = item;
                    }
                }
                if (!codegen_bind_callback_contract(module, i, declaration, env,
                                                    adapter->adapter_symbol, adapter->worker_thread)) {
                    fprintf(stderr, "I cannot bind the retained callback declaration for %s\n", symbol);
                    free(canonical);
                    return false;
                }
            }
            uint32_t idx = nvm_add_string(module, bindings[j].artifact, (uint32_t)strlen(bindings[j].artifact));
            if (idx == UINT32_MAX) { free(canonical); return false; }
            imp->module_name_idx = idx;
            imp->kind = NVM_IMPORT_ARTIFACT;
            break;
        }
        free(canonical);
    }
    if (!normalize_regex_runtime_imports(module, modules, bindings, input)) return false;
    uint32_t contract = 0;
    for (uint32_t i = 0; i < module->import_count; i++) {
        while (contract < module->callback_contract_count &&
               module->callback_contracts[contract].import_idx < i) contract++;
        bool bound = contract < module->callback_contract_count &&
                     module->callback_contracts[contract].import_idx == i;
        for (uint16_t p = 0; !bound && p < module->imports[i].param_count; p++) {
            uint8_t tag = module->import_param_types[i][p];
            if (tag == TAG_FUNCTION || tag == TAG_CLOSURE) {
                fprintf(stderr, "I require an explicit retained callback adapter for %s\n",
                        nvm_get_string(module, module->imports[i].function_name_idx));
                return false;
            }
        }
    }
    return nvm_callback_contracts_valid(module);
}

/* I derive the library from the exact object generation held by the caller. */
static char *ffi_generation_library(const char *object_file, const char *name) {
    const char *end = object_file ? strrchr(object_file, '/') : NULL;
    char library[1024];
    if (!end || (size_t)(end - object_file) >= sizeof(library)) return NULL;
    int length = snprintf(library, sizeof(library), "%.*s/lib%s.%s",
                          (int)(end - object_file), object_file, name, NL_FFI_LIBRARY_EXTENSION);
    return length > 0 && (size_t)length < sizeof(library) ? realpath(library, NULL) : NULL;
}

static bool prepare_ffi_bindings(ModuleList *modules, FfiBinding *bindings,
                                 const NativeForeignModule *native_modules) {
    for (int i = 0; i < modules->count; i++) {
        char *dir = strdup(modules->module_paths[i]);
        if (!dir) return false;
        char *slash = strrchr(dir, '/');
        if (slash == dir) slash[1] = '\0';
        else if (slash) *slash = '\0';
        else strcpy(dir, ".");

        char manifest[1024];
        int length = snprintf(manifest, sizeof(manifest), "%s/module.json", dir);
        if (length < 0 || (size_t)length >= sizeof(manifest)) {
            fprintf(stderr, "I could not represent the imported module manifest path\n");
            free(dir);
            return false;
        }
        ModuleBuildMetadata *meta = native_modules ? native_modules[i].metadata : module_load_metadata(dir);
        bindings[i].metadata = meta;
        bindings[i].borrowed_metadata = native_modules != NULL;
        free(dir);
        if (!meta) {
            if (access(manifest, F_OK) == 0 || errno != ENOENT) {
                fprintf(stderr, "I could not read imported module metadata: %s\n", manifest);
                return false;
            }
            continue;
        }
        if (!meta->name || !meta->name[0]) {
            fprintf(stderr, "I require a name in imported module metadata: %s\n", manifest);
            return false;
        }
        bool ok = !meta->callback_adapters_count || meta->c_sources_count > 0;
        if (meta->c_sources_count > 0) {
            ModuleBuildInfo *info = native_modules ? NULL : module_build(NULL, meta);
            const char *object_file = native_modules ? native_modules[i].object_file :
                                      info ? info->object_file : NULL;
            bindings[i].artifact = ffi_generation_library(object_file, meta->name);
            ok = bindings[i].artifact != NULL;
            module_build_info_free(info);
        }
        if (!ok) {
            fprintf(stderr, "I could not build foreign support for %s\n", modules->module_paths[i]);
            return false;
        }
    }
    return true;
}

bool build_ffi_modules(ModuleList *modules, FfiBinding *bindings) {
    return prepare_ffi_bindings(modules, bindings, NULL);
}

/* I execute only verified shadow bytecode. My caller owns supervision. */
static bool execute_shadow_module(NvmModule *tests, Environment *env) {
    vm_ffi_set_env(env);
    VmState vm;
    vm_init(&vm, tests);
    VmResult status = vm_execute(&vm);
    if (status != VM_OK) {
        fprintf(stderr, "I failed a shadow: %s\n", vm.error_msg[0] ? vm.error_msg : vm_error_string(status));
        if (status == VM_ERR_ASSERT_FAILED) vm_stack_trace(&vm, stderr);
    }
    if (vm.cop_pid > 0) vm_ffi_cop_stop(&vm);
    vm_destroy(&vm);
    vm_ffi_shutdown();
    return status == VM_OK;
}

static bool run_shadows(ASTNode *program, Environment *env, ModuleList *modules,
                        const char *input, FfiBinding *bindings, bool include_imports,
                        bool already_supervised) {
    int shadow_seconds = nl_shadow_timeout_seconds(10);
    if (shadow_seconds < 0) return false;
    bool present = false;
    for (int i = 0; i < program->as.program.count; i++) {
        if (program->as.program.items[i]->type == AST_SHADOW) present = true;
    }
    if (!present && !include_imports) return true;
    CodegenResult tests = codegen_compile_shadow_scope(program, env, modules, input, include_imports);
    if (!tests.ok) {
        fprintf(stderr, "I could not compile shadows at line %d: %s\n", tests.error_line, tests.error_msg);
        return false;
    }
    if (!bind_ffi_imports(tests.module, modules, bindings, input, env)) {
        fprintf(stderr, "I could not bind shadow foreign imports\n");
        nvm_module_free(tests.module);
        return false;
    }
    NvmVerifyResult verified = nvm_verify(tests.module);
    if (!verified.ok) {
        fprintf(stderr, "I could not verify shadow bytecode: %s\n", verified.error_msg);
        nvm_module_free(tests.module);
        return false;
    }
    if (already_supervised) {
        bool passed = execute_shadow_module(tests.module, env);
        nvm_module_free(tests.module);
        return passed;
    }
    int completion[2];
    if (pipe(completion) != 0) {
        fprintf(stderr, "I could not create the shadow completion channel\n");
        nvm_module_free(tests.module);
        return false;
    }
    if (fcntl(completion[0], F_SETFL, O_NONBLOCK) < 0 ||
        fcntl(completion[0], F_SETFD, FD_CLOEXEC) < 0 ||
        fcntl(completion[1], F_SETFD, FD_CLOEXEC) < 0) {
        close(completion[0]);
        close(completion[1]);
        nvm_module_free(tests.module);
        fprintf(stderr, "I could not configure the shadow completion channel\n");
        return false;
    }
    fflush(NULL);
#ifdef _WIN32
    /* Windows has no fork: a fresh copy of me reaches this point and runs the
     * shadows, sharing only the completion channel (#1685). */
    pid_t child = nl_win_fork_reexec("nano-virt-shadows", &completion[1], 1);
#else
    pid_t child = fork();
#endif
    if (child == 0) {
        close(completion[0]);
        /* I bound test execution, not its authority: this is not a sandbox. */
        signal(SIGALRM, SIG_DFL);
        alarm((unsigned)shadow_seconds);
        if (dup2(STDERR_FILENO, STDOUT_FILENO) < 0) _exit(1);
        bool passed = execute_shadow_module(tests.module, env);
        unsigned char done = 1;
        bool completed = passed && write(completion[1], &done, 1) == 1;
        close(completion[1]);
        fflush(NULL);
        _exit(completed ? 0 : 1);
    }
    int fork_error = errno;
    close(completion[1]);
    int status = 0;
    pid_t waited = -1;
    bool timed_out = false;
    bool clock_failed = false;
    if (child > 0) {
        int supervised = nl_shadow_supervise_child(child, shadow_seconds, &status);
        waited = supervised == NL_SHADOW_CHILD_WAIT_FAILED ? -1 : child;
        timed_out = supervised == NL_SHADOW_CHILD_TIMED_OUT;
        clock_failed = supervised == NL_SHADOW_CHILD_CLOCK_FAILED;
    }
    int supervision_error = child < 0 ? fork_error : errno;
    unsigned char done = 0;
    bool completed = read(completion[0], &done, 1) == 1 && done == 1;
    close(completion[0]);
    nvm_module_free(tests.module);
    if (child < 0 || waited < 0) {
        fprintf(stderr, "I could not supervise shadow execution: %s\n", strerror(supervision_error));
        return false;
    }
    if (clock_failed || timed_out || !completed || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        if (clock_failed)
            fprintf(stderr, "I could not measure the shadow execution deadline\n");
        else if (timed_out || (WIFSIGNALED(status) && WTERMSIG(status) == SIGALRM))
            fprintf(stderr, "I stopped shadow execution after %d seconds\n", shadow_seconds);
        else if (WIFSIGNALED(status))
            fprintf(stderr, "I stopped shadow execution after signal %d\n", WTERMSIG(status));
        else
            fprintf(stderr, "I will not publish output after failed shadow execution\n");
        return false;
    }
    return true;
}

bool check_shadows(ASTNode *program, Environment *env, ModuleList *modules,
                   const char *input, FfiBinding *bindings, bool include_imports) {
    return run_shadows(program, env, modules, input, bindings, include_imports, false);
}

/* I select the callback-aware VM only for module graphs declaring retained
 * foreign policies. I never retry a failed shadow in a different backend. */
int check_callback_shadows(ASTNode *program, Environment *env, ModuleList *modules,
                           const char *input, bool include_imports,
                           const NativeForeignModule *native_modules) {
    bool needed = false;
    for (int i = 0; modules && i < modules->count && !needed; i++) {
        if (native_modules) {
            const ModuleBuildMetadata *meta = native_modules[i].metadata;
            needed = meta && meta->callback_adapters_count;
            continue;
        }
        char *dir = strdup(modules->module_paths[i]);
        if (!dir) return -1;
        char *slash = strrchr(dir, '/');
        if (slash == dir) slash[1] = '\0';
        else if (slash) *slash = '\0';
        else strcpy(dir, ".");
        ModuleBuildMetadata *meta = module_load_metadata(dir);
        free(dir);
        if (meta && meta->callback_adapters_count) needed = true;
        module_metadata_free(meta);
    }
    if (!needed) return 0;
    FfiBinding *bindings = calloc((size_t)modules->count, sizeof(*bindings));
    if (!bindings) return -1;
#ifdef _WIN32
    /* I am already in nanoc's supervised child. A second re-exec would
     * re-enter nanoc before reaching NanoVirt's shadow call site. */
    const bool already_supervised = true;
#else
    const bool already_supervised = false;
#endif
    bool passed = prepare_ffi_bindings(modules, bindings, native_modules) &&
        run_shadows(program, env, modules, input, bindings, include_imports, already_supervised);
    free_ffi_bindings(bindings, modules->count);
    return passed ? 1 : -1;
}
