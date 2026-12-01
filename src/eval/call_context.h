#ifndef NANO_EVAL_CALL_CONTEXT_H
#define NANO_EVAL_CALL_CONTEXT_H
#include "../nanolang.h"

/* I invoke interpreter callbacks without creating a public C handoff. */
Value eval_call_function_internal(const char *name, Value *args, int count,
                                  Environment *env);
#endif
