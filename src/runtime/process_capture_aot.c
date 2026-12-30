#include "process_capture.h"

DynArray *nl_aot_process_run(const char *command) {
    return nl_process_run_capture(command);
}

bool nl_aot_process_release(DynArray *result) {
    if (!result) return false;
    for (int64_t i = 0; i < result->length; ++i)
        free(((char **)result->data)[i]);
    gc_release(result);
    return true;
}
