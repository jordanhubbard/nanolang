/* I keep the original cases intact and reuse only their fixture helpers. */
#define main original_ephemeral_cases_main
#include "support/ephemeral_array_cases.inc"
#undef main
#include "../src/eval/carrier_runtime.h"

static void main_shadow(Fixture f) {
    ASTNode *selected = NULL;
    for (int i = 0; i < f.program->as.program.count; ++i) {
        ASTNode *item = f.program->as.program.items[i];
        if (item->type == AST_SHADOW &&
            !strcmp(item->as.shadow.function_name, "main")) selected = item;
    }
    assert(selected);
    ASTNode view = *f.program;
    view.as.program.items = &selected;
    view.as.program.count = 1;
    assert(run_shadow_tests(&view, f.env, false));
}

static void host_calls_after_shadows(void) {
    Fixture f = load(
        "fn install(xs: array<array<int>>) -> int { (array_push xs [7]) return 7 }\n"
        "shadow install { let xs: array<array<int>> = [] assert (== (install xs) 7) }\n"
        "fn make() -> array<int> { return [9] }\n"
        "shadow make { assert (== (at (make) 0) 9) }\n"
        "fn main() -> int { return 0 }\n"
        "shadow main { assert (== (at [1] 0) 1) }\n");
    main_shadow(f);
    assert(!f.env->carrier_session);
    Value outer = create_array(VAL_ARRAY, 0, 0);
    Value result = call_function("install", &outer, 1, f.env);
    assert(result.type == VAL_INT && result.as.int_val == 7);
    Value returned = call_function("make", NULL, 0, f.env);
    size_t before = env_static_array_reclaim_count();
    release(f);
    assert(env_static_array_reclaim_count() == before + 1);
    release_caller_nested(outer);
    assert(returned.type == VAL_ARRAY && returned.as.array_val->length == 1);
    assert(((long long *)returned.as.array_val->data)[0] == 9);
    free(returned.as.array_val->data); free(returned.as.array_val);

    f = load(
        "struct Row { cells: array<array<int>> }\n"
        "fn install(xs: List<Row>) -> int { (array_push (list_Row_get xs 0).cells [7]) return 7 }\n"
        "shadow install { let xs: List<Row> = (list_Row_new) let cells: array<array<int>> = [] "
        "(list_Row_push xs Row { cells: cells }) assert (== (install xs) 7) }\n"
        "fn main() -> int { return 0 }\n"
        "shadow main { assert (== (at [1] 0) 1) }\n");
    /* I select the existing main shadow to establish an actual prior extent;
     * the original default and private fixtures retain their full selections. */
    main_shadow(f);
    outer = create_array(VAL_ARRAY, 0, 0);
    char *fields[] = {"cells"};
    Value row = create_struct("Row", fields, &outer, 1);
    List_int *rows = list_int_new(); assert(rows);
    list_int_push(rows, (int64_t)(intptr_t)row.as.struct_val);
    Value argument = create_int((long long)(intptr_t)rows);
    result = call_function("install", &argument, 1, f.env);
    assert(result.type == VAL_INT && result.as.int_val == 7);
    before = env_static_array_reclaim_count();
    release(f);
    assert(env_static_array_reclaim_count() == before + 1);
    release_caller_nested(row.as.struct_val->field_values[0]);
    release_struct_carrier_names(row.as.struct_val);
    free(row.as.struct_val->field_values); free(row.as.struct_val);
    list_int_free(rows);
    puts("I restore host return and mutated-argument ownership after actual shadows.");
}

static void repeated_and_failed_shadows(void) {
    Fixture f = load(
        "fn main() -> int { return (at [7] 0) }\n"
        "shadow main { assert (== (main) 7) }\n");
    for (int i = 0; i < 3; ++i) assert(run_shadow_tests(f.program, f.env, false));
    assert(!env_carrier_enable(f.env));
    size_t before = env_static_array_reclaim_count();
    env_clear_variables(f.env);
    assert(env_static_array_reclaim_count() == before + 3);
    assert(!f.env->shadow_arrays);
    assert(run_shadow_tests(f.program, f.env, false));
    before = env_static_array_reclaim_count(); release(f);
    assert(env_static_array_reclaim_count() == before + 1);

    f = load("fn main() -> int { return (at [7] 0) }\n"
             "shadow main { assert (== (main) 8) }\n");
    assert(!run_shadow_tests(f.program, f.env, false));
    before = env_static_array_reclaim_count(); release(f);
    assert(env_static_array_reclaim_count() == before + 1);
    puts("I retire repeated and failed shadows and permit reuse after clear.");
}

int main(void) {
    host_calls_after_shadows();
    repeated_and_failed_shadows();
    assert(!check("nested-global-aliases",
        "let mut kept: array<array<int>> = []\n"
        "fn put() -> int { let xs: array<int> = [7] (array_push kept xs) return (at (at kept 0) 0) }\n"
        "shadow put { assert (== (put) 7) }\n"
        "fn main() -> int { return (put) }\n"
        "shadow main { assert (== (main) 7) }\n", 3));
    return 0;
}
