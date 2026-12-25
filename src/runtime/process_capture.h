#ifndef NANO_PROCESS_CAPTURE_H
#define NANO_PROCESS_CAPTURE_H
/* I wrap shared text capture in my existing runtime array ownership. */
#include "dyn_array.h"
#include "process_capture_text.h"

/* Run a command and capture stdout/stderr
 * Returns array<string> with [exit_code, stdout, stderr]
 */
static DynArray *nl_process_capture_result(DynArray *result, int code, char *out, char *err) {
    char *status = malloc(32);
    if (!status || !out || !err) {
        free(status); free(out); free(err); gc_release(result);
        return NULL;
    }
    snprintf(status, 32, "%d", code);
    dyn_array_push_string(result, status);
    dyn_array_push_string(result, out);
    dyn_array_push_string(result, err);
    return result;
}

static inline DynArray *nl_process_run_capture(const char *command) {
    DynArray *result = dyn_array_new_with_capacity(ELEM_STRING, 3);
    if (!result) return NULL;
    NanoProcessCapture captured = nl_process_capture_text(command);
    return nl_process_capture_result(result, captured.code, captured.out, captured.err);
}
#endif
