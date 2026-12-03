/* I exercise the actual evaluator with and without diagnostic interception. */
#include "../src/nanolang.h"
#include "../src/tracing.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef NDEBUG
#error I require every prebound-receiver assertion.
#endif

#ifdef NANO_PREBOUND_DIAGNOSTIC
static bool observing;
static size_t lookups, reads;
static const char *observed_name, *observed_scope;
static int observed_line, observed_column;
static Value observed_value;
static Environment *observed_owner;
static Environment *observed_carrier;
static const char *observed_owned_string;
static Symbol *counted_lookup(Environment *env, const char *name) {
    if (observing) ++lookups;
    return env_get_var(env, name);
}
static void host_trace(const char *name, Value value, int line, int column, const char *scope) {
    (void)name; (void)value; (void)line; (void)column; (void)scope;
    trace_var_read(name, value, line, column, scope);
}
static void observed_trace(const char *, Value, int, int, const char *);
#undef trace_var_read
#define trace_var_read observed_trace
#define env_get_var counted_lookup
#endif
#include "../src/eval.c"
#ifdef NANO_PREBOUND_DIAGNOSTIC
#undef env_get_var
#undef trace_var_read
static void observed_trace(const char *name, Value value, int line, int column, const char *scope) {
    if (observing) {
        ++reads; observed_name = name; observed_value = value;
        observed_line = line; observed_column = column; observed_scope = scope;
        observed_owner = g_value_owner; observed_owned_string = g_owned_string_result;
        observed_carrier = g_carrier_environment;
    }
    host_trace(name, value, line, column, scope);
}
#endif

int g_argc;
char **g_argv;
char g_project_root[4096] = ".";
const char *get_project_root(void) { return g_project_root; }

#ifdef NANO_PREBOUND_RECORD_READ
#define REUSE_ENABLED 1
#else
#define REUSE_ENABLED 0
#endif

static ASTNode identifier(char *name) {
    ASTNode node = {0}; node.type = AST_IDENTIFIER;
    node.line = 91; node.column = 13; node.as.identifier = name;
    return node;
}
static ASTNode projection(ASTNode *receiver, char *field) {
    ASTNode node = {0}; node.type = AST_FIELD_ACCESS;
    node.line = 91; node.column = 29;
    node.as.field_access.object = receiver; node.as.field_access.field_name = field;
    return node;
}
static Symbol *bind_record(Environment *env, const char *name, long long number) {
    char *fields[] = {"number", "text", "action", "child"};
    char *child_fields[] = {"value"}; Value child_values[] = {create_int(number + 1)};
    Value child = env_create_owned_struct(env, "Child", child_fields, child_values, 1);
    Value values[] = {create_int(number), {.type=VAL_STRING, .as.string_val="kept-text"},
                      {.type=VAL_FUNCTION, .as.function_val={"callback", NULL}}, child};
    Value input = env_create_owned_struct(env, "Receiver", fields, values, 4);
    env_define_runtime_var(env, name, TYPE_STRUCT, true, input);
    Symbol *binding = env_get_var(env, name); assert(binding && binding->def_line == 0);
    assert(binding->value.as.struct_val != input.as.struct_val);
    return binding;
}

/* I call the same implementation that the plain expression wrapper invokes.
 * This exposes the state at the receiver boundary without changing runtime APIs. */
static Value read_case(Environment *env, ASTNode *field, size_t expected_lookups,
                       size_t expected_reads, Value receiver, const char *label, bool keeps_previous_owned) {
    Environment *saved_owner = g_value_owner;
    static const char previous_string[] = "previous-owned-result";
    g_owned_string_result = previous_string;
#ifdef NANO_PREBOUND_DIAGNOSTIC
    bool carrier_read = env_carrier_scopes_enabled(env) || g_carrier_environment != NULL;
    lookups = reads = 0; observed_name = observed_scope = NULL;
    observed_owner = observed_carrier = NULL; observed_owned_string = previous_string;
    observing = true;
#else
    (void)expected_lookups; (void)expected_reads; (void)receiver;
#endif
    Value result = eval_expression_impl(field, env, NULL);
#ifdef NANO_PREBOUND_DIAGNOSTIC
    observing = false;
    assert(lookups == expected_lookups && reads == expected_reads);
    if (expected_reads) {
        ASTNode *trace_node = field->as.field_access.object;
        while (trace_node->type == AST_FIELD_ACCESS) trace_node = trace_node->as.field_access.object;
        assert(trace_node->type == AST_IDENTIFIER);
        assert(!strcmp(observed_name, trace_node->as.identifier));
        assert(observed_line == 91 && observed_column == 13);
        assert(observed_value.type == receiver.type);
        if (receiver.type == VAL_STRUCT)
            assert(observed_value.as.struct_val == receiver.as.struct_val);
        assert(observed_value.is_return == receiver.is_return);
        assert(observed_value.is_break == receiver.is_break);
        assert(observed_value.is_continue == receiver.is_continue);
        assert(observed_owner == (saved_owner ? env : NULL));
        assert(observed_carrier == (carrier_read ? env : NULL));
        assert(observed_owned_string == NULL);
#ifdef TRACING_ENABLED
        const char *scope = g_tracing_config.call_stack_size ?
            g_tracing_config.call_stack[g_tracing_config.call_stack_size - 1] : NULL;
        assert((!scope && !observed_scope) ||
               (scope && observed_scope && !strcmp(scope, observed_scope)));
#else
        assert(!observed_scope);
#endif
    }
    printf("{\"lookup_case\":\"%s\",\"lookups\":%zu,\"reads\":%zu,\"reuse_enabled\":%d}\n",
           label, lookups, reads, REUSE_ENABLED);
#endif
    assert(g_value_owner == saved_owner);
    if (keeps_previous_owned) assert(g_owned_string_result == previous_string);
    else if (result.type == VAL_STRING) assert(g_owned_string_result == result.as.string_val);
    else assert(g_owned_string_result == NULL);
    printf("{\"case\":\"%s\",\"type\":%d,\"return\":%d,\"break\":%d,\"continue\":%d}\n",
           label, (int)result.type, result.is_return, result.is_break, result.is_continue);
    return result;
}

static void plain_reads(void) {
    Environment *env = create_environment(), *owner = create_environment();
    Symbol *binding = bind_record(env, "receiver", 41);
    ASTNode id = identifier("receiver"), field = projection(&id, "number");
    g_value_owner = owner;
    Value value = read_case(env, &field, REUSE_ENABLED ? 1 : 2, 1, binding->value, "plain-number", false);
    assert(value.type == VAL_INT && value.as.int_val == 41);
    g_value_owner = NULL;
    value = read_case(env, &field, REUSE_ENABLED ? 1 : 2, 1, binding->value, "null-owner", false);
    assert(value.type == VAL_INT && value.as.int_val == 41);
    g_value_owner = owner;
    for (int i = 0; i < 256; ++i) {
        char name[32]; snprintf(name, sizeof name, "growth_%d", i);
        env_define_var(env, name, TYPE_INT, false, create_int(i));
    }
    binding = env_get_var(env, "receiver");
    value = read_case(env, &field, REUSE_ENABLED ? 1 : 2, 1, binding->value, "symbol-vector-growth", false);
    assert(value.as.int_val == 41);
    binding = bind_record(env, "receiver", 73);
    value = read_case(env, &field, REUSE_ENABLED ? 1 : 2, 1, binding->value, "new-shadow-binding", false);
    assert(value.as.int_val == 73);
    binding->def_line = 7;
    value = read_case(env, &field, 2, 1, binding->value, "located-fallback", false);
    assert(value.as.int_val == 73); binding->def_line = 0;
    ASTNode declaration = {0}; binding->global_declaration = &declaration;
    id.checked_global = &declaration;
    value = read_case(env, &field, 0, 1, binding->value, "checked-global", false);
    assert(value.as.int_val == 73); id.checked_global = NULL;
    binding->global_declaration = NULL;
    for (unsigned flags = 0; flags < 8; ++flags) {
        binding->value.is_return = (flags & 1) != 0;
        binding->value.is_break = (flags & 2) != 0;
        binding->value.is_continue = (flags & 4) != 0;
        binding->value.return_target = owner;
        value = read_case(env, &field, REUSE_ENABLED ? 1 : 2, 1, binding->value, "receiver-flags", false);
        if (flags & 1) {
            assert(value.type == VAL_STRUCT && value.as.struct_val == binding->value.as.struct_val);
            assert(value.is_return && value.return_target == owner);
            assert(value.is_break == ((flags & 2) != 0) && value.is_continue == ((flags & 4) != 0));
        } else assert(value.type == VAL_INT && value.as.int_val == 73);
    }
    binding->value.is_return = binding->value.is_break = binding->value.is_continue = false;
    binding->value.return_target = NULL;
    field.as.field_access.field_name = "text";
    Value text = read_case(env, &field, REUSE_ENABLED ? 1 : 2, 1, binding->value, "owned-string-field", false);
    assert(text.type == VAL_STRING && !strcmp(text.as.string_val, "kept-text"));
    field.as.field_access.field_name = "action";
    Value action = read_case(env, &field, REUSE_ENABLED ? 1 : 2, 1, binding->value, "copied-callable-field", false);
    assert(action.type == VAL_FUNCTION && !strcmp(action.as.function_val.function_name, "callback"));
    field.as.field_access.field_name = "child";
    Value child = read_case(env, &field, REUSE_ENABLED ? 1 : 2, 1, binding->value, "record-field", false);
    assert(child.type == VAL_STRUCT && child.as.struct_val->field_values[0].as.int_val == 74);
    ASTNode nested = projection(&field, "value");
    value = read_case(env, &nested, REUSE_ENABLED ? 1 : 2, 1, binding->value, "nested-projection", false);
    assert(value.type == VAL_INT && value.as.int_val == 74);
    StructValue *identity = child.as.struct_val;
    void *old_values = identity->field_values, *old_names = identity->field_names;
    /* I require env_journal_export_node to materialize ordinary buffers while
     * retaining header identity, as test_env_record_storage export_survival does. */
    env_export_c_value(env, &child);
    assert(child.as.struct_val == identity);
    assert(identity->field_values != old_values && identity->field_names != old_names);
    g_value_owner = NULL; free_environment(env); free_environment(owner);
    assert(!strcmp(text.as.string_val, "kept-text")); gc_release(text.as.string_val);
    assert(!strcmp(action.as.function_val.function_name, "callback"));
    free(action.as.function_val.function_name); free_function_signature(action.as.function_val.signature);
    assert(child.as.struct_val->field_values[0].as.int_val == 74);
    release_struct_carrier_names(child.as.struct_val);
    free(child.as.struct_val->field_values); free(child.as.struct_val);
}

static void fallback_reads(void) {
    Environment *env = create_environment(); g_value_owner = env;
    Symbol *binding = bind_record(env, "array_push", 9);
    ASTNode body = {0}; body.type = AST_BLOCK;
    Function declared = {0}; declared.name = "array_push";
    declared.body = &body; declared.return_type = TYPE_INT;
    env_define_function(env, declared);
    ASTNode id = identifier("array_push"), field = projection(&id, "number");
    Value value = read_case(env, &field, 2, 1, binding->value, "declared-array-push-fallback", false);
    assert(value.type == VAL_INT && value.as.int_val == 9);
    env_define_runtime_var(env, "scalar", TYPE_INT, false, create_int(8));
    id = identifier("scalar"); field = projection(&id, "number");
    value = read_case(env, &field, 2, 1, create_int(8), "wrong-receiver", false);
    assert(value.type == VAL_VOID);
    id = identifier("not_declared"); id.checked_function_name = "not_declared";
    field = projection(&id, "number");
    value = read_case(env, &field, 0, 0, create_void(), "checked-function-fallback", false);
    assert(value.type == VAL_VOID);
    EnumDef enumeration = {0}; enumeration.name = strdup("Shade");
    enumeration.variant_count = 1;
    enumeration.variant_names = malloc(sizeof *enumeration.variant_names);
    enumeration.variant_values = malloc(sizeof *enumeration.variant_values);
    assert(enumeration.name && enumeration.variant_names && enumeration.variant_values);
    enumeration.variant_names[0] = strdup("Blue"); assert(enumeration.variant_names[0]);
    enumeration.variant_values[0] = 7;
    env_define_enum(env, enumeration);
    assert(env_import_enum(env, "Tint", &env->enums[0]));
    id = identifier("Tint"); field = projection(&id, "Blue");
    value = read_case(env, &field, 1, 0, create_void(), "imported-enum-fallback", true);
    assert(value.type == VAL_INT && value.as.int_val == 7);
    ASTNode imported_value = {0}, declaration = {0};
    imported_value.type = AST_NUMBER; imported_value.as.number = 66;
    declaration.type = AST_LET; declaration.as.let.value = &imported_value;
    env_set_current_file(env, "fixture.nano");
    assert(env_import_global(env, "fixture.nano", "module.answer", &declaration));
    id = identifier("module"); field = projection(&id, "answer");
    value = read_case(env, &field, 1, 0, create_void(), "imported-literal-fallback", false);
    assert(value.type == VAL_INT && value.as.int_val == 66);
    StructDef definition = {0}; definition.name = strdup("Temporary");
    definition.field_count = 1;
    definition.field_names = malloc(sizeof *definition.field_names);
    definition.field_types = malloc(sizeof *definition.field_types);
    assert(definition.name && definition.field_names && definition.field_types);
    definition.field_names[0] = strdup("number"); assert(definition.field_names[0]);
    definition.field_types[0] = TYPE_INT; env_define_struct(env, definition);
    ASTNode number = {0}, literal = {0};
    number.type = AST_NUMBER; number.as.number = 23;
    char *names[] = {"number"}; ASTNode *values[] = {&number};
    literal.type = AST_STRUCT_LITERAL; literal.as.struct_literal.struct_name = "Temporary";
    literal.as.struct_literal.field_names = names; literal.as.struct_literal.field_values = values;
    literal.as.struct_literal.field_count = 1;
    field = projection(&literal, "number");
    value = read_case(env, &field, 0, 0, create_void(), "literal-receiver-fallback", false);
    assert(value.type == VAL_INT && value.as.int_val == 23);
    g_value_owner = NULL; free_environment(env);
}

static void carrier_fallbacks(void) {
    for (int session = 0; session < 2; ++session) {
        for (int outer = 0; outer < 2; ++outer) {
            if (!session && !outer) continue;
            Environment *env = create_environment(), *outside = create_environment();
            if (session) assert(env_carrier_enable_strings(env));
            Symbol *binding = bind_record(env, "receiver", 17);
            ASTNode id = identifier("receiver"), field = projection(&id, "number");
            g_carrier_environment = outer ? outside : NULL; g_value_owner = outside;
            Environment *saved_carrier = g_carrier_environment;
            Value value = read_case(env, &field, 2, 1, binding->value, "carrier-fallback", false);
            assert(value.type == VAL_INT && value.as.int_val == 17);
            assert(g_carrier_environment == saved_carrier);
            g_carrier_environment = NULL; g_value_owner = NULL;
            free_environment(env); free_environment(outside);
        }
    }
}

int main(void) {
    assert(setvbuf(stdout, NULL, _IONBF, 0) == 0);
#ifdef TRACING_ENABLED
    TracingConfig saved = g_tracing_config;
    char *stack[] = {"read_scope"};
    g_tracing_config.enabled = true; g_tracing_config.trace_variables = true;
    g_tracing_config.call_stack = stack;
    g_tracing_config.call_stack_size = 1; g_tracing_config.call_stack_capacity = 1;
#endif
    plain_reads(); fallback_reads(); carrier_fallbacks();
#ifdef TRACING_ENABLED
    g_tracing_config.call_stack_size = 0;
    plain_reads();
    g_tracing_config = saved;
#endif
    g_owned_string_result = NULL;
    gc_shutdown();
    puts("I preserve my prebound receiver values, flags, traces and wrapper state.");
    return 0;
}
