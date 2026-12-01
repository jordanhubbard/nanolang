/* I retain arrays transferred through each public evaluator entry. */
#define main original_ephemeral_cases_main
#include "support/ephemeral_array_cases.inc"
#undef main

typedef struct { Token *tokens; int count; ASTNode *program; } Input;

static Input input(const char *source, Environment *env) {
    Input in = {0};
    in.tokens = tokenize(source, &in.count); assert(in.tokens);
    in.program = parse_repl_input(in.tokens, in.count); assert(in.program);
    assert(in.program->as.program.count == 1 && type_check(in.program, env));
    return in;
}
static void done(Input in) { free_ast(in.program); free_tokens(in.tokens, in.count); }

static void public_transfer(const char *mode) {
    Fixture f = load(
        "struct Row { cells: array<array<int>> }\n"
        "let mut saved: array<int> = [7]\n"
        "let rows: List<Row> = (list_Row_new)\n"
        "fn take() -> array<int> { return saved }\n"
        "shadow take { assert (== (at (take) 0) 7) }\n"
        "fn reset() -> int { set saved [] return 0 }\n"
        "shadow reset { assert (== (reset) 0) }\n"
        "fn give(xs: List<Row>) -> int { (array_push (list_Row_get xs 0).cells saved) set saved [] return 0 }\n"
        "shadow give { let cells: array<array<int>> = [] let xs: List<Row> = (list_Row_new) "
        "(list_Row_push xs Row { cells: cells }) assert (== (give xs) 0) }\n"
        "fn main() -> int { return 0 }\n"
        "shadow main { assert (== (main) 0) }\n");
    ASTNode view = *f.program;
    ASTNode **items = calloc((size_t)view.as.program.count, sizeof *items); assert(items);
    view.as.program.items = items; view.as.program.count = 0;
    int globals = 0;
    for (int i = 0; i < f.program->as.program.count; ++i) {
        ASTNode *item = f.program->as.program.items[i];
        /* I initialize saved under an actual shadow extent. The second global
         * is supplied by my C caller, as in the existing opaque-list control. */
        if (item->type == AST_LET && globals++ != 0) continue;
        if (item->type == AST_SHADOW && strcmp(item->as.shadow.function_name, "main")) continue;
        items[view.as.program.count++] = item;
    }
    assert(globals == 2 && run_shadow_tests(&view, f.env, false));
    free(items);
    Value kept, outer = create_void(), row = create_void();
    List_int *rows = NULL;
    if (!strcmp(mode, "repl-return")) {
        Input take = input("(take)", f.env);
        kept = repl_eval_node(take.program->as.program.items[0], f.env); done(take);
        Input reset = input("(reset)", f.env);
        Value result = repl_eval_node(reset.program->as.program.items[0], f.env); done(reset);
        assert(result.type == VAL_INT && result.as.int_val == 0);
    } else {
        outer = create_array(VAL_ARRAY, 0, 0);
        char *names[] = {"cells"}; row = create_struct("Row", names, &outer, 1);
        rows = list_int_new(); assert(rows);
        list_int_push(rows, (int64_t)(intptr_t)row.as.struct_val);
        Symbol *binding = env_get_var(f.env, "rows"); assert(binding);
        binding->value = create_int((long long)(intptr_t)rows);
        Input give = input("(give rows)", f.env);
        if (!strcmp(mode, "program-argument")) assert(run_program(give.program, f.env));
        else {
            assert(!strcmp(mode, "repl-argument"));
            Value result = repl_eval_node(give.program->as.program.items[0], f.env);
            assert(result.type == VAL_INT && result.as.int_val == 0);
        }
        done(give);
        assert(outer.as.array_val->length == 1);
        kept = ((Value *)outer.as.array_val->data)[0];
    }
    env_clear_variables(f.env);
    assert(kept.type == VAL_ARRAY && kept.as.array_val->length == 1);
    assert(((long long *)kept.as.array_val->data)[0] == 7);
    free(kept.as.array_val->data); free(kept.as.array_val);
    if (rows) {
        free(outer.as.array_val->data); free(outer.as.array_val);
        release_struct_carrier_names(row.as.struct_val);
        free(row.as.struct_val->field_values); free(row.as.struct_val);
        list_int_free(rows);
    }
    release(f);
    printf("I preserve my %s transfer across rebinding and clear.\n", mode);
}

extern void (*g_dap_statement_hook)(ASTNode *, Environment *);
static Environment *hook_outer, *hook_target;
static Input *hook_input;
static Value hook_result;
static bool hook_fired, hook_program, hook_binding;

static void public_from_shadow(ASTNode *stmt, Environment *env) {
    (void)stmt;
    if (hook_fired) return;
    Symbol *pending = env_get_var(env, "pending");
    if (!pending || pending->value.type != VAL_ARRAY) return;
    assert(env == hook_outer);
    assert(env_owns_shadow_array(env, pending->value.as.array_val));
    hook_fired = true;
    g_dap_statement_hook = NULL;
    if (hook_program) assert(run_program(hook_input->program, hook_target));
    else hook_result = repl_eval_node(hook_input->program->as.program.items[0], hook_target);
    if (hook_binding) {
        Symbol *host = env_get_var(hook_target, "host_value");
        assert(host && host->value.type == VAL_ARRAY);
        hook_result = host->value;
        /* I detach my same-env host's saved value before the outer call
         * continues. The other env retains its binding root. */
        if (hook_target == hook_outer) host->value = create_void();
    }
    g_dap_statement_hook = public_from_shadow;
}

static void reentrant_transfer(const char *mode) {
    bool cross = strstr(mode, "-cross") != NULL;
    hook_program = strstr(mode, "-program-") != NULL;
    hook_binding = hook_program || !cross;
    bool retained_binding = hook_binding && cross;
    Fixture outer = load(
        "struct Row { cells: array<array<int>> }\n"
        "let rows: List<Row> = (list_Row_new)\n"
        "fn make() -> array<int> { return [9] }\n"
        "shadow make { assert (== (at (make) 0) 9) }\n"
        "fn main() -> int { let pending: array<int> = [7] "
        "(array_push (list_Row_get rows 0).cells pending) return (at [8] 0) }\n"
        "shadow main { assert (== (main) 8) }\n");
    Value cells = create_array(VAL_ARRAY, 0, 0);
    char *names[] = {"cells"}; Value row = create_struct("Row", names, &cells, 1);
    List_int *rows = list_int_new(); assert(rows);
    list_int_push(rows, (int64_t)(intptr_t)row.as.struct_val);
    Symbol *rows_binding = env_get_var(outer.env, "rows"); assert(rows_binding);
    rows_binding->value = create_int((long long)(intptr_t)rows);
    Fixture other = {0};
    if (cross) other = load(
        "fn make() -> array<int> { return [9] }\n"
        "shadow make { assert (== (at (make) 0) 9) }\n"
        "fn main() -> int { return 0 }\n"
        "shadow main { assert (== (main) 0) }\n");
    hook_outer = outer.env; hook_target = cross ? other.env : outer.env;
    Input in = input(hook_binding ? "let host_value: array<int> = [9]" : "(make)", hook_target);
    hook_input = &in; hook_fired = false; hook_result = create_void();
    ASTNode view = *outer.program; ASTNode *shadow = NULL;
    for (int i = 0; i < outer.program->as.program.count; ++i) {
        ASTNode *node = outer.program->as.program.items[i];
        if (node->type == AST_SHADOW && !strcmp(node->as.shadow.function_name, "main")) shadow = node;
    }
    assert(shadow && !g_dap_statement_hook);
    view.as.program.items = &shadow; view.as.program.count = 1;
    g_dap_statement_hook = public_from_shadow;
    assert(run_shadow_tests(&view, outer.env, false));
    g_dap_statement_hook = NULL;
    assert(hook_fired && cells.as.array_val->length == 1);
    Value transferred = ((Value *)cells.as.array_val->data)[0];
    assert(transferred.type == VAL_ARRAY && !env_owns_shadow_array(outer.env, transferred.as.array_val));
    Value kept = hook_result;
    assert(kept.type == VAL_ARRAY && kept.as.array_val->length == 1);
    assert(!env_owns_shadow_array(outer.env, kept.as.array_val));
    assert(!env_owns_shadow_array(hook_target, kept.as.array_val));
    size_t before = env_static_array_reclaim_count();
    env_clear_variables(outer.env);
    assert(env_static_array_reclaim_count()-before == 1);
    assert(transferred.as.array_val->length == 1 && ((long long *)transferred.as.array_val->data)[0] == 7);
    assert(kept.as.array_val->length == 1 && ((long long *)kept.as.array_val->data)[0] == 9);
    if (!retained_binding) { free(kept.as.array_val->data); free(kept.as.array_val); }
    free(transferred.as.array_val->data); free(transferred.as.array_val);
    free(cells.as.array_val->data); free(cells.as.array_val);
    release_struct_carrier_names(row.as.struct_val);
    free(row.as.struct_val->field_values); free(row.as.struct_val);
    list_int_free(rows);
    release(outer);
    if (cross) {
        before = env_static_array_reclaim_count();
        release(other);
        assert(env_static_array_reclaim_count()-before == (retained_binding ? 1 : 0));
    }
    done(in);
    hook_outer = hook_target = NULL; hook_input = NULL;
    printf("I restore my active outer shadow owner and export context after %s.\n", mode);
}

int main(int argc, char **argv) {
    assert(argc == 2);
    if (!strncmp(argv[1], "reentrant-", 10)) {
        assert(!strcmp(argv[1], "reentrant-repl-same") || !strcmp(argv[1], "reentrant-repl-cross") ||
               !strcmp(argv[1], "reentrant-program-same") || !strcmp(argv[1], "reentrant-program-cross"));
        reentrant_transfer(argv[1]);
    } else public_transfer(argv[1]);
    return 0;
}
