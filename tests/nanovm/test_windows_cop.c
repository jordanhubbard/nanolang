#include <assert.h>
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>

#include "nanovm/vm_ffi.h"
#include "../../modules/nanoisa/nanoisa.h"
#include "nanovm/cop_protocol.h"

/* Required by my runtime CLI. */
int g_argc;
char **g_argv;

static uint32_t fixture_import(NvmModule *module, uint32_t library, const char *name,
                               uint8_t type, bool string_parameter) {
    uint32_t symbol = nvm_add_string(module, name, (uint32_t)strlen(name));
    uint8_t parameter = TAG_STRING;
    uint32_t index = nvm_add_import(module, library, symbol, string_parameter ? 1 : 0,
                                    type, string_parameter ? &parameter : NULL);
    assert(index != UINT32_MAX);
    module->imports[index].kind = NVM_IMPORT_ARTIFACT;
    return index;
}

int main(int argc, char **argv) {
    assert(argc == 3);
    g_argc = argc;
    g_argv = argv;
    char fixture[PATH_MAX], source[PATH_MAX + 256];
    assert(realpath(argv[1], fixture));
    int count = snprintf(source, sizeof source,
        ".import \"%s\" \"fixture_length\" int string\n.import_kind 0 artifact\n"
        ".string CALL_INPUT \"test\"\n.entry main\n.function main 0 0 0 int 1\n"
        "PUSH_STR CALL_INPUT\nCALL_EXTERN 0\nPRINTLN\nPUSH_I64 0\nRET\n.end\n", fixture);
    assert(count > 0 && (size_t)count < sizeof source);
    NanoisaErr diagnostic;
    NvmModule *module = nanoisa_assemble_text(source, &diagnostic);
    if (!module) {
        fprintf(stderr, "%s\n", diagnostic.message);
        return 1;
    }
    assert(nanoisa_save_file(module, argv[2], &diagnostic) == 0);
    uint32_t length = 0;
    uint32_t library = module->imports[length].module_name_idx;
    uint32_t echo = fixture_import(module, library, "fixture_echo", TAG_STRING, true);
    uint32_t stall = fixture_import(module, library, "fixture_stall", TAG_INT, false);
    module->header.flags |= NVM_FLAG_NEEDS_EXTERN;

    VmState *vm = malloc(sizeof *vm);
    assert(vm);
    vm_init(vm, module);
    vm->isolate_ffi = true;
    assert(vm->cop_pid < 0);
    enum { PAYLOAD = 256 * 1024 };
    char *bytes = malloc(PAYLOAD);
    assert(bytes);
    memset(bytes, 'x', PAYLOAD);
    VmString *string = vm_string_new(&vm->heap, bytes, PAYLOAD);
    assert(string);
    free(bytes);
    NanoValue argument = val_string(string), result = val_void();
    char error[256] = {0};

    /* Both directions must carry more than one pipe buffer. */
    if (!vm_ffi_call_cop(vm, module, echo, &argument, 1, &result,
                         &vm->heap, error, sizeof error)) {
        fprintf(stderr, "%s\n", error);
        vm_destroy(vm);
        return 1;
    }
    assert(result.tag == TAG_STRING && result.as.string->length == PAYLOAD);
    assert(!memcmp(result.as.string->data, string->data, PAYLOAD));
    vm_release(&vm->heap, result);

    pid_t first = vm->cop_pid;
    assert(kill(first, SIGKILL) == 0);
    int64_t deadline = cop_now_ms() + 5000;
    while (nl_win_child_running(first) == 1 && cop_now_ms() < deadline) usleep(1000);
    assert(nl_win_child_running(first) == 0);
    assert(vm_ffi_call_cop(vm, module, length, &argument, 1, &result,
                           &vm->heap, error, sizeof error));
    assert(result.tag == TAG_INT && result.as.i64 == PAYLOAD);
    assert(vm->cop_pid > 0 && vm->cop_pid != first);

    pid_t stalled = vm->cop_pid;
    vm->cop_timeout_ms = 250;
    int64_t started = cop_now_ms();
    assert(!vm_ffi_call_cop(vm, module, stall, NULL, 0, &result,
                            &vm->heap, error, sizeof error));
    assert(cop_now_ms() - started < 5000);
    assert(vm->cop_pid < 0 && waitpid(stalled, NULL, WNOHANG) == -1 && errno == ECHILD);

    vm->cop_timeout_ms = 5000;
    assert(vm_ffi_call_cop(vm, module, length, &argument, 1, &result,
                           &vm->heap, error, sizeof error));
    assert(result.tag == TAG_INT && result.as.i64 == PAYLOAD);
    pid_t last = vm->cop_pid;
    vm_release(&vm->heap, argument);
    vm_destroy(vm);
    assert(waitpid(last, NULL, WNOHANG) == -1 && errno == ECHILD);
    free(vm);
    nvm_module_free(module);
    puts("I recover my isolated pipe worker after termination and a call deadline.");
    return 0;
}
