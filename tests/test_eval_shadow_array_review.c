/* I execute the lifetime boundaries raised by independent source review. */
#define main original_ephemeral_cases_main
#include "support/ephemeral_array_cases.inc"
#undef main
#include "../src/coroutine.h"

static void selected_shadows(Fixture f, bool only_main) {
    ASTNode **items = calloc((size_t)f.program->as.program.count, sizeof *items);
    assert(items);
    ASTNode view = *f.program;
    view.as.program.items = items;
    view.as.program.count = 0;
    for (int i = 0; i < f.program->as.program.count; ++i) {
        ASTNode *item = f.program->as.program.items[i];
        /* My container control supplies its global from the C caller. My
         * coroutine controls select main to leave exactly one retained task. */
        if (item->type == AST_LET) continue;
        if (only_main && item->type == AST_SHADOW &&
            strcmp(item->as.shadow.function_name, "main")) continue;
        items[view.as.program.count++] = item;
    }
    assert(run_shadow_tests(&view, f.env, false));
    free(items);
}

static void retained_caller_container(void) {
    Fixture f = load(
        "struct Row { cells: array<array<int>> }\n"
        "let rows: List<Row> = (list_Row_new)\n"
        "fn install(xs: List<Row>) -> int { (array_push (list_Row_get xs 0).cells [7]) return 7 }\n"
        "shadow install { assert (== (install rows) 7) }\n"
        "fn main() -> int { return (install rows) }\n"
        "shadow main { assert (== (main) 7) }\n");
    Value outer = create_array(VAL_ARRAY, 0, 0);
    char *names[] = {"cells"};
    Value row = create_struct("Row", names, &outer, 1);
    List_int *rows = list_int_new(); assert(rows);
    list_int_push(rows, (int64_t)(intptr_t)row.as.struct_val);
    Symbol *binding = env_get_var(f.env, "rows"); assert(binding);
    binding->value = create_int((long long)(intptr_t)rows);
    selected_shadows(f, false);
    assert(outer.as.array_val->length == 2);
    env_clear_variables(f.env);
    assert(list_int_get(rows, 0) == (int64_t)(intptr_t)row.as.struct_val);
    for (int i = 0; i < outer.as.array_val->length; ++i) {
        Value child = ((Value *)outer.as.array_val->data)[i];
        assert(child.type == VAL_ARRAY && child.as.array_val->length == 1);
        assert(((long long *)child.as.array_val->data)[0] == 7);
        free(child.as.array_val->data); free(child.as.array_val);
    }
    free(outer.as.array_val->data); free(outer.as.array_val);
    release_struct_carrier_names(row.as.struct_val);
    free(row.as.struct_val->field_values); free(row.as.struct_val);
    list_int_free(rows);
    release(f);
    puts("I preserve shadow-created descendants of my caller's retained typed list after clear.");
}

static int retained_task(void) {
    int found = -1;
    for (int i = 0; i < MAX_COROUTINES; ++i) {
        if (g_scheduler.coroutines[i].id < 0) continue;
        assert(found < 0);
        found = g_scheduler.coroutines[i].id;
    }
    assert(found >= 0);
    return found;
}

static void borrowed_array_child(void) {
    Fixture f = load(
        "struct Row { cells: array<array<int>> }\n"
        "let rows: List<Row> = (list_Row_new)\n"
        "fn main() -> int { let held: array<array<array<int>>> = [(list_Row_get rows 0).cells] return (array_length held) }\n"
        "shadow main { assert (== (main) 1) }\n");
    Value child = create_array(VAL_INT, 1, 1);
    ((long long *)child.as.array_val->data)[0] = 7;
    Value outer = create_array(VAL_ARRAY, 1, 1);
    ((Value *)outer.as.array_val->data)[0] = child;
    char *names[] = {"cells"};
    Value row = create_struct("Row", names, &outer, 1);
    List_int *rows = list_int_new(); assert(rows);
    list_int_push(rows, (int64_t)(intptr_t)row.as.struct_val);
    Symbol *binding = env_get_var(f.env, "rows"); assert(binding);
    binding->value = create_int((long long)(intptr_t)rows);
    selected_shadows(f, false);
    env_clear_variables(f.env);
    assert(outer.as.array_val->length == 1);
    assert(((long long *)child.as.array_val->data)[0] == 7);
    free(child.as.array_val->data); free(child.as.array_val);
    free(outer.as.array_val->data); free(outer.as.array_val);
    release_struct_carrier_names(row.as.struct_val);
    free(row.as.struct_val->field_values); free(row.as.struct_val);
    list_int_free(rows);
    release(f);
    puts("I preserve foreign array children while reclaiming my discarded wrapper.");
}

static void coroutine_after_clear(bool pending) {
    Fixture f = load(pending ?
        "extern fn coro_spawn(worker: fn(array<int>) -> array<int>, xs: array<int>) -> int\n"
        "async fn echo(xs: array<int>) -> array<int> { return xs }\n"
        "shadow echo { assert (== (at (echo [3]) 0) 3) }\n"
        "fn main() -> int { unsafe { (coro_spawn echo [7]) } return 0 }\n"
        "shadow main { assert (== (main) 0) }\n" :
        "extern fn coro_spawn(worker: fn() -> array<int>) -> int\n"
        "extern fn scheduler_run() -> void\n"
        "async fn make() -> array<int> { return [7] }\n"
        "shadow make { assert (== (at (make) 0) 7) }\n"
        "fn main() -> int { unsafe { (coro_spawn make) (scheduler_run) } return 0 }\n"
        "shadow main { assert (== (main) 0) }\n");
    nano_scheduler_init();
    selected_shadows(f, true);
    int id = retained_task();
    assert(nano_scheduler_pending_count() == (pending ? 1 : 0));
    env_clear_variables(f.env);
    if (pending) nano_scheduler_run_until_done();
    assert(nano_coro_is_done(id));
    Value result = nano_coro_result(id);
    assert(result.type == VAL_ARRAY && result.as.array_val->length == 1);
    assert(((long long *)result.as.array_val->data)[0] == 7);
    assert(nano_coro_release(id));
    free(result.as.array_val->data); free(result.as.array_val);
    release(f);
    puts(pending ? "I preserve my queued array argument across clear." :
                   "I preserve my completed coroutine array result across clear.");
}

static void callback_environment_owner(void) {
    Fixture first = load(
        "extern fn coro_spawn(worker: fn() -> int) -> int\n"
        "let mut saved: array<int> = [0]\n"
        "async fn worker() -> int { set saved [7] return 7 }\n"
        "shadow worker { assert (== (worker) 7) }\n"
        "fn main() -> int { unsafe { (coro_spawn worker) } return 0 }\n"
        "shadow main { assert (== (main) 0) }\n");
    Value initial = create_array(VAL_INT, 1, 1);
    Symbol *saved = env_get_var(first.env, "saved"); assert(saved);
    saved->value = initial;
    nano_scheduler_init();
    selected_shadows(first, true);
    int id = retained_task();
    assert(nano_scheduler_pending_count() == 1);
    /* I preserve both ASTs/environments while another session drains the
     * same scheduler. Only the second session is cleared before my read. */
    Fixture second = load(
        "extern fn scheduler_run() -> void\n"
        "fn main() -> int { unsafe { (scheduler_run) } return 0 }\n"
        "shadow main { assert (== (main) 0) }\n");
    selected_shadows(second, true);
    assert(nano_coro_is_done(id));
    assert(nano_coro_result(id).as.int_val == 7);
    env_clear_variables(second.env);
    saved = env_get_var(first.env, "saved"); assert(saved);
    assert(saved->value.type == VAL_ARRAY);
    assert(((long long *)saved->value.as.array_val->data)[0] == 7);
    assert(nano_coro_release(id));
    free(initial.as.array_val->data); free(initial.as.array_val);
    free_environment(second.env);
    free_environment(first.env);
    free_ast(second.program); free_tokens(second.tokens, second.token_count);
    free_ast(first.program); free_tokens(first.tokens, first.token_count);
    clear_module_cache(); gc_shutdown();
    puts("I retain the callback environment when another shadow session drains its task.");
}

static void host_transfer_after_scope(bool through_argument) {
    Fixture f = load(
        "let mut saved: array<int> = [7]\n"
        "fn take() -> array<int> { return saved }\n"
        "shadow take { assert (== (at (take) 0) 7) }\n"
        "fn reset() -> int { set saved [] return 0 }\n"
        "shadow reset { assert (== (reset) 0) }\n"
        "fn give(xs: array<array<int>>) -> int { (array_push xs saved) set saved [] return 0 }\n"
        "shadow give { let xs: array<array<int>> = [] assert (== (give xs) 0) }\n"
        "fn main() -> int { return 0 }\n"
        "shadow main { assert (== (main) 0) }\n");
    ASTNode view = *f.program;
    ASTNode **items = calloc((size_t)f.program->as.program.count, sizeof *items);
    assert(items); view.as.program.items = items; view.as.program.count = 0;
    for (int i = 0; i < f.program->as.program.count; ++i) {
        ASTNode *item = f.program->as.program.items[i];
        if (item->type != AST_SHADOW || !strcmp(item->as.shadow.function_name, "main"))
            items[view.as.program.count++] = item;
    }
    assert(run_shadow_tests(&view, f.env, false));
    free(items);
    Value outer = create_void(), kept;
    if (through_argument) {
        outer = create_array(VAL_ARRAY, 0, 0);
        Value result = call_function("give", &outer, 1, f.env);
        assert(result.type == VAL_INT && result.as.int_val == 0);
        assert(outer.as.array_val->length == 1);
        kept = ((Value *)outer.as.array_val->data)[0];
    } else {
        kept = call_function("take", NULL, 0, f.env);
        Value result = call_function("reset", NULL, 0, f.env);
        assert(result.type == VAL_INT && result.as.int_val == 0);
    }
    env_clear_variables(f.env);
    assert(kept.type == VAL_ARRAY && kept.as.array_val->length == 1);
    assert(((long long *)kept.as.array_val->data)[0] == 7);
    free(kept.as.array_val->data); free(kept.as.array_val);
    if (through_argument) { free(outer.as.array_val->data); free(outer.as.array_val); }
    release(f);
    puts(through_argument ? "I preserve a post-shadow C caller argument transfer." :
                            "I preserve a post-shadow C caller return across rebinding.");
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    assert(argc == 2);
    if (!strcmp(argv[1], "container")) retained_caller_container();
    else if (!strcmp(argv[1], "foreign-child")) borrowed_array_child();
    else if (!strcmp(argv[1], "pending")) coroutine_after_clear(true);
    else if (!strcmp(argv[1], "completed")) coroutine_after_clear(false);
    else if (!strcmp(argv[1], "cross-environment")) callback_environment_owner();
    else if (!strcmp(argv[1], "post-scope-return")) host_transfer_after_scope(false);
    else if (!strcmp(argv[1], "post-scope-argument")) host_transfer_after_scope(true);
    else assert(!"I require a named review control.");
    return 0;
}
