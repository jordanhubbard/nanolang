/* I retain the original evaluator fixture and add its missing refusal paths. */
#define main retained_prebound_read_main
#include "test_prebound_record_read.c"
#undef main

static void void_and_global_reads(void) {
    for (int global = 0; global < 2; ++global) {
        for (int checked = 0; checked < 2; ++checked) {
            Environment *env = create_environment(); g_value_owner = env;
            env_define_runtime_var(env, "empty", TYPE_VOID, false, create_void());
            Symbol *binding = env_get_var(env, "empty"); assert(binding);
            ASTNode declaration = {0}, id = identifier("empty");
            binding->is_global = global != 0;
            if (checked) {
                binding->is_global = true; binding->global_declaration = &declaration;
                id.checked_global = &declaration;
            }
            ASTNode field = projection(&id, "number");
            Value result = read_case(env, &field, checked ? 0 : 2, 1, binding->value,
                checked ? "checked-global-void" : global ? "global-void" : "local-void", false);
            assert(result.type == VAL_VOID);
            binding->value = create_int(8); binding->type = TYPE_INT;
            result = read_case(env, &field, checked ? 0 : 2, 1, binding->value,
                checked ? "checked-global-nonstruct" : global ? "global-nonstruct" : "local-nonstruct", false);
            assert(result.type == VAL_VOID);
            g_value_owner = NULL; free_environment(env);
        }
    }
}
static void array_push_reads(void) {
    for (int mode = 0; mode < 4; ++mode) {
        Environment *env = create_environment(), *owner = create_environment();
        env->current_module = "my_module";
        Symbol *binding = bind_record(env, "array_push", 37);
        ASTNode body = {.type=AST_BLOCK};
        if (mode) {
            Function declared = {0}; declared.name = "array_push";
            declared.body = &body; declared.return_type = TYPE_INT;
            declared.module_name = mode == 2 ? "other_module" : "my_module";
            declared.is_extern = mode == 3;
            env_define_function(env, declared);
        }
        ASTNode id = identifier("array_push"), field = projection(&id, "number");
        g_value_owner = owner;
        static const char *labels[] = {"array-push-no-declaration", "array-push-matching-module",
            "array-push-other-module", "array-push-extern"};
        Value result = read_case(env, &field, 2, 1, binding->value, labels[mode], false);
        assert(result.type == VAL_INT && result.as.int_val == 37);
        g_value_owner = NULL; env->current_module = NULL;
        free_environment(env); free_environment(owner);
    }
}
static void checked_carrier_reads(void) {
    for (int session = 0; session < 2; ++session) {
        for (int outer = 0; outer < 2; ++outer) {
            Environment *env = create_environment(), *outside = create_environment();
            if (session) assert(env_carrier_enable_strings(env));
            Symbol *binding = bind_record(env, "receiver", 53);
            ASTNode declaration = {0}, id = identifier("receiver");
            binding->is_global = true; binding->global_declaration = &declaration;
            id.checked_global = &declaration;
            ASTNode field = projection(&id, "number");
            g_value_owner = outside; g_carrier_environment = outer ? outside : NULL;
            Environment *saved_carrier = g_carrier_environment;
            Value result = read_case(env, &field, 0, 1, binding->value,
                session ? outer ? "checked-both-carriers" : "checked-session-carrier" :
                    outer ? "checked-outer-carrier" : "checked-no-carrier", false);
            assert(result.type == VAL_INT && result.as.int_val == 53);
            assert(g_carrier_environment == saved_carrier);
            g_value_owner = NULL; g_carrier_environment = NULL;
            free_environment(env); free_environment(outside);
        }
    }
}
int main(void) {
    assert(setvbuf(stdout, NULL, _IONBF, 0) == 0);
#ifdef TRACING_ENABLED
    TracingConfig saved = g_tracing_config; char *stack[] = {"read_scope"};
    g_tracing_config.enabled = true; g_tracing_config.trace_variables = true;
    g_tracing_config.call_stack = stack;
    g_tracing_config.call_stack_size = g_tracing_config.call_stack_capacity = 1;
#endif
    void_and_global_reads(); array_push_reads(); checked_carrier_reads();
#ifdef TRACING_ENABLED
    g_tracing_config.call_stack_size = 0;
    void_and_global_reads(); array_push_reads(); checked_carrier_reads();
    g_tracing_config = saved;
#endif
    g_owned_string_result = NULL; gc_shutdown();
    puts("I preserve my VOID, declared-name and checked-global carrier boundaries.");
    return 0;
}
