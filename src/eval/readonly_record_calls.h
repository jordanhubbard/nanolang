#ifndef NANO_EVAL_READONLY_RECORD_CALLS_H
#define NANO_EVAL_READONLY_RECORD_CALLS_H
#include "call_dispatch.h"
#include <string.h>
typedef enum {
    EVAL_READ_NONE, EVAL_READ_ARRAY_GET, EVAL_READ_ARRAY_LENGTH,
    EVAL_READ_LIST_GET, EVAL_READ_LIST_LENGTH, EVAL_READ_LIST_CAPACITY,
    EVAL_READ_LIST_EMPTY
} EvalReadCall;
/* I preserve my dispatcher's exact last-underscore parsing. This classifies
 * operations, not source purity or a callable override's selected behavior. */
static inline EvalReadCall eval_read_call(const char *name, EvalCallName call) {
    if (call == EVAL_CALL_at || call == EVAL_CALL_array_get) return EVAL_READ_ARRAY_GET;
    if (call == EVAL_CALL_array_length) return EVAL_READ_ARRAY_LENGTH;
    if (!name || strncmp(name, "list_", 5)) return EVAL_READ_NONE;
    const char *last = strrchr(name, '_');
    if (!last) return EVAL_READ_NONE;
    const char *operation = last + 1;
    if (!strcmp(operation, "get")) return EVAL_READ_LIST_GET;
    if (!strcmp(operation, "length")) return EVAL_READ_LIST_LENGTH;
    if (!strcmp(operation, "capacity")) return EVAL_READ_LIST_CAPACITY;
    if (!strcmp(operation, "is_empty")) return EVAL_READ_LIST_EMPTY;
    return EVAL_READ_NONE;
}
#endif
