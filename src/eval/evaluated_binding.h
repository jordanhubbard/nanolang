#ifndef NANO_EVAL_EVALUATED_BINDING_H
#define NANO_EVAL_EVALUATED_BINDING_H
#include "../nanolang.h"

/* I accept a constructor-snapshot proof only from this evaluator expression.
 * My ordinary C binding API retains its existing copying policy. */
void env_define_evaluated_runtime_var_with_record_origin(Environment *env,
    const char *name, Type type, Type element_type, TypeInfo *type_info,
    bool is_mut, Value value, ASTNode *expression, bool runtime_binding,
    bool record_snapshot);
#endif
