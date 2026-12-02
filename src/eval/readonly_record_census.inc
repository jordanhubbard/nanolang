/* I measure a proposed proof only. I never change binding or custody here. */
#ifdef NANO_TEST_READONLY_RECORD_CENSUS
#include "readonly_record_census.h"
typedef struct {
    ASTNode *body;
    char *name, *file;
    int parameter;
    size_t calls, eligible, cells, eligible_cells;
} EvalReadCensusRow;
static EvalReadCensusRow s_read_census[2048];
static unsigned short s_read_slots[4096];
static size_t s_read_rows, s_read_calls, s_read_eligible, s_read_cells, s_read_eligible_cells;
static size_t s_read_nodes, s_read_refused_nodes;
static bool s_read_overflow;
enum { READ_REF_TRACE, READ_REF_SITE, READ_REF_FUNCTION, READ_REF_SHAPE,
       READ_REF_FORMAL, READ_REF_CARRIER, READ_REF_CONTEXT, READ_REF_JOURNAL,
       READ_REF_EXPRESSION, READ_REF_COUNT };
static size_t s_read_refusals[READ_REF_COUNT];
static bool eval_read_refuse(unsigned reason) { ++s_read_refusals[reason]; return false; }

/* I keep exact old dispatch separate from this narrower proof grammar. */
static EvalReadCall eval_census_read_call(const char *name) {
    EvalReadCall operation = eval_read_call(name, eval_call_name(name));
    if (operation == EVAL_READ_NONE || operation == EVAL_READ_ARRAY_GET || operation == EVAL_READ_ARRAY_LENGTH) return operation;
    const char *last = strrchr(name, '_');
    if (!last || last <= name + 5) return EVAL_READ_NONE;
    for (const char *p = name + 5; p < last; ++p)
        if (!((*p >= 'A' && *p <= 'Z') || (*p >= 'a' && *p <= 'z') || (p > name + 5 && *p >= '0' && *p <= '9')))
            return EVAL_READ_NONE;
    return operation;
}
int nano_test_readonly_record_census_selector(const char *name) {
    return (int)eval_census_read_call(name);
}


static bool eval_read_value_type(ValueType type) {
    return type == VAL_INT || type == VAL_FLOAT || type == VAL_BOOL ||
        type == VAL_STRING || type == VAL_ARRAY || type == VAL_DYN_ARRAY || type == VAL_HASHMAP;
}

static int eval_read_formal(Function *function, const char *name) {
    if (!name) return -1;
    for (int i = 0; i < function->param_count; ++i)
        if (!strcmp(function->params[i].name, name)) return i;
    return -1;
}

/* I execute no expression and invoke no user/foreign callable in this walk. */
static bool eval_read_expression(ASTNode *node, Function *function, Value *args,
                                 Environment *env, unsigned depth, unsigned *budget) {
    if (!node || depth > 16 || !*budget) return false;
    --*budget; ++s_read_nodes;
    switch (node->type) {
    case AST_NUMBER: case AST_FLOAT: case AST_STRING: case AST_BOOL: return true;
    case AST_IDENTIFIER: {
        int slot = eval_read_formal(function, node->as.identifier);
        return slot >= 0 && eval_read_value_type(args[slot].type);
    }
    case AST_FIELD_ACCESS: {
        ASTNode *object = node->as.field_access.object;
        if (!object || object->type != AST_IDENTIFIER) return false;
        int slot = eval_read_formal(function, object->as.identifier);
        if (slot < 0 || args[slot].type != VAL_STRUCT || !args[slot].as.struct_val) return false;
        StructValue *record = args[slot].as.struct_val;
        for (int i = 0; i < record->field_count; ++i)
            if (!strcmp(record->field_names[i], node->as.field_access.field_name))
                return eval_read_value_type(record->field_values[i].type);
        return false;
    }
    case AST_PREFIX_OP: {
        int arity = node->as.prefix_op.op == TOKEN_NOT ? 1 : 2;
        switch (node->as.prefix_op.op) {
        case TOKEN_PLUS: case TOKEN_MINUS: case TOKEN_STAR: case TOKEN_SLASH: case TOKEN_PERCENT:
        case TOKEN_EQ: case TOKEN_NE: case TOKEN_LT: case TOKEN_LE: case TOKEN_GT: case TOKEN_GE:
        case TOKEN_AND: case TOKEN_OR: case TOKEN_NOT: break;
        default: return false;
        }
        if (node->as.prefix_op.arg_count != arity) return false;
        for (int i = 0; i < arity; ++i)
            if (!eval_read_expression(node->as.prefix_op.args[i], function, args, env, depth + 1, budget)) return false;
        return true;
    }
    case AST_CALL: {
        const char *name = node->as.call.name;
        if (!name || !node->checked_function_name || node->as.call.func_expr || node->as.call.borrow_mode ||
            eval_read_formal(function, name) >= 0 ||
            (node->as.call.concrete_func_name && strcmp(node->as.call.concrete_func_name, name)) ||
            (node->contextual_func_name && strcmp(node->contextual_func_name, name))) return false;
        Symbol *binding = eval_binding(node, env, name);
        if (binding && binding->value.type == VAL_FUNCTION) return false;
        Function *selected = env_get_function(env, name);
        if (selected && (selected->body || selected->alias_of || selected->is_async || selected->is_gpu || selected->effect_count)) return false;
        EvalReadCall operation = eval_census_read_call(name);
        if (operation == EVAL_READ_NONE) return false;
        int arity = operation == EVAL_READ_ARRAY_GET || operation == EVAL_READ_LIST_GET ? 2 : 1;
        if (node->as.call.arg_count != arity) return false;
        for (int i = 0; i < arity; ++i)
            if (!eval_read_expression(node->as.call.args[i], function, args, env, depth + 1, budget)) return false;
        return true;
    }
    default: return false;
    }
}

static bool eval_read_argument_proof(ASTNode *site, Function *function, Value *args,
                                      int parameter, Environment *env) {
#ifdef TRACING_ENABLED
    (void)eval_read_expression;
    (void)site; (void)function; (void)args; (void)parameter; (void)env;
    return eval_read_refuse(READ_REF_TRACE);
#else
    if (!site || !site->checked_function_name || site->as.call.func_expr || site->as.call.borrow_mode) return eval_read_refuse(READ_REF_SITE);
    if (!function || function->is_extern || function->is_async || function->is_gpu || function->effect_count) return eval_read_refuse(READ_REF_FUNCTION);
    if (!function->body || function->body->type != AST_BLOCK || function->body->as.block.count != 1) return eval_read_refuse(READ_REF_SHAPE);
    if (parameter < 0 || parameter >= function->param_count || parameter >= site->as.call.arg_count ||
        function->params[parameter].type != TYPE_STRUCT || args[parameter].type != VAL_STRUCT ||
        !args[parameter].as.struct_val || args[parameter].is_return || args[parameter].is_break || args[parameter].is_continue) return eval_read_refuse(READ_REF_FORMAL);
    if (g_carrier_environment || env_carrier_scopes_enabled(env)) return eval_read_refuse(READ_REF_CARRIER);
    if (g_value_owner != env) return eval_read_refuse(READ_REF_CONTEXT);
    if (!nano_test_readonly_journal_private(env, args[parameter])) return eval_read_refuse(READ_REF_JOURNAL);
    ASTNode *statement = function->body->as.block.statements[0];
    if (!statement || statement->type != AST_RETURN || !statement->as.return_stmt.value) return eval_read_refuse(READ_REF_SHAPE);
    char *module = env->current_module; const char *file = env_current_file(env);
    env->current_module = function->module_name; env_set_current_file(env, function->source_file);
    unsigned budget = 16;
    bool result = eval_read_expression(statement->as.return_stmt.value, function, args, env, 0, &budget);
    env->current_module = module; env_set_current_file(env, file);
    if (!result) { ++s_read_refused_nodes; ++s_read_refusals[READ_REF_EXPRESSION]; }
    return result;
#endif
}

static void eval_read_argument_census(ASTNode *site, Function *function, Value *args,
                                       int parameter, Environment *env) {
    if (function->params[parameter].type != TYPE_STRUCT || args[parameter].type != VAL_STRUCT ||
        !args[parameter].as.struct_val) return;
    StructValue *record = args[parameter].as.struct_val;
    if (record->field_count < 0 || (size_t)record->field_count > SIZE_MAX - s_read_cells || s_read_calls == SIZE_MAX) abort();
    size_t cells = (size_t)record->field_count;
    bool admitted = eval_read_argument_proof(site, function, args, parameter, env);
    ++s_read_calls; s_read_cells += cells;
    if (admitted) { ++s_read_eligible; s_read_eligible_cells += cells; }
    size_t bucket = (((uintptr_t)function->body >> 4) ^ ((unsigned)parameter * 2654435761u)) & 4095u;
    while (s_read_slots[bucket]) {
        EvalReadCensusRow *found = &s_read_census[s_read_slots[bucket] - 1];
        if (found->body == function->body && found->parameter == parameter) break;
        bucket = (bucket + 1) & 4095u;
    }
    size_t slot = s_read_slots[bucket] ? s_read_slots[bucket] - 1u : s_read_rows;
    if (slot == s_read_rows) {
        if (slot == sizeof s_read_census / sizeof *s_read_census) { s_read_overflow = true; return; }
        EvalReadCensusRow *row = &s_read_census[s_read_rows++];
        s_read_slots[bucket] = (unsigned short)(slot + 1);
        row->body = function->body; row->parameter = parameter;
        row->name = strdup(function->name); row->file = strdup(function->source_file ? function->source_file : "");
        if (!row->name || !row->file) abort();
    }
    EvalReadCensusRow *row = &s_read_census[slot];
    ++row->calls; row->cells += cells;
    if (admitted) { ++row->eligible; row->eligible_cells += cells; }
}

void nano_test_readonly_record_census_reset(void) {
    for (size_t i = 0; i < s_read_rows; ++i) { free(s_read_census[i].name); free(s_read_census[i].file); }
    memset(s_read_census, 0, sizeof s_read_census); memset(s_read_slots, 0, sizeof s_read_slots);
    s_read_rows = s_read_calls = s_read_eligible = s_read_cells = s_read_eligible_cells = 0;
    s_read_nodes = s_read_refused_nodes = 0; s_read_overflow = false; memset(s_read_refusals,0,sizeof s_read_refusals);
}
void nano_test_readonly_record_census_named(const char *name, size_t *calls, size_t *eligible) {
    *calls = *eligible = 0;
    for (size_t i = 0; i < s_read_rows; ++i) if (!strcmp(name, s_read_census[i].name)) {
        *calls += s_read_census[i].calls; *eligible += s_read_census[i].eligible;
    }
}

void nano_test_readonly_record_census_emit(Environment *env) {
#ifdef TRACING_ENABLED
    const char *tracing_compiled = "true";
#else
    const char *tracing_compiled = "false";
#endif
    size_t shapes = 0;
    for (int i = 0; i < env->function_count; ++i) {
        Function *function = &env->functions[i];
        if (!function->body || function->body->type != AST_BLOCK || function->body->as.block.count != 1 ||
            !function->body->as.block.statements[0] || function->body->as.block.statements[0]->type != AST_RETURN) continue;
        for (int p = 0; p < function->param_count; ++p)
            if (function->params[p].type == TYPE_STRUCT) { ++shapes; break; }
    }
    fprintf(stderr,"{\"event\":\"readonly-record-census\",\"pid\":%ld,\"parent_pid\":%ld,\"optimization_enabled\":false,\"tracing_compiled\":%s,\"overflow\":%s,\"static_necessary_shape_table_entries\":%zu,\"remaining_record_bindings\":%zu,\"eligible_bindings\":%zu,\"direct_field_cells\":%zu,\"eligible_direct_field_cells\":%zu,\"value_bytes\":%zu,\"guard_nodes\":%zu,\"guard_walk_refusals\":%zu,",
        (long)getpid(),(long)getppid(),tracing_compiled,s_read_overflow ? "true" : "false",shapes,s_read_calls,s_read_eligible,s_read_cells,s_read_eligible_cells,sizeof(Value),s_read_nodes,s_read_refused_nodes);
    static const char *reasons[] = {"tracing","call_site","function_flags","body_shape","formal","carrier","owner_context","journal_private","expression"};
    fputs("\"refusals\":{",stderr);
    for (unsigned i = 0; i < READ_REF_COUNT; ++i) fprintf(stderr,"%s\"%s\":%zu",i ? "," : "",reasons[i],s_read_refusals[i]);
    fputs("},\"rows\":[",stderr);
    for (size_t i = 0; i < s_read_rows; ++i) {
        EvalReadCensusRow *row = &s_read_census[i];
        fprintf(stderr,"%s{\"function\":\"",i ? "," : "");shadow_json_escape(stderr,row->name);
        fputs("\",\"file\":\"",stderr);shadow_json_escape(stderr,row->file);
        fprintf(stderr,"\",\"line\":%d,\"parameter\":%d,\"calls\":%zu,\"eligible\":%zu,\"cells\":%zu,\"eligible_cells\":%zu}",
            row->body ? row->body->line : 0,row->parameter,row->calls,row->eligible,row->cells,row->eligible_cells);
        free(row->name); free(row->file); row->name = row->file = NULL;
    }
    fputs("]}\n",stderr);fflush(stderr);
}
#endif
