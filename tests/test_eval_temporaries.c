#include "../src/nanolang.h"
#include "../src/coroutine.h"
#include "../src/runtime/gc.h"
#include <assert.h>

int g_argc;
char **g_argv;

static void check_program(const char *source, bool run_before_shadows) {
    int token_count;
    Token *tokens = tokenize(source, &token_count);
    assert(tokens);
    ASTNode *program = parse_program(tokens, token_count);
    assert(program);
    Environment *env = create_environment();
    assert(type_check(program, env));
    if (run_before_shadows) assert(run_program(program, env));
    assert(run_shadow_tests(program, env, false));
    free_environment(env);
    free_ast(program);
    free_tokens(tokens, token_count);
    clear_module_cache();
}

#define MAIN_SHADOW "fn main() -> int { return 0 }\n" \
                    "shadow main { assert (== (main) 0) }\n"

static void check_records(bool run_before_shadows) {
    check_program(
        "struct Inner { label: string, n: int, values: array<int> }\n"
        "struct Outer { inner: Inner }\n"
        "let values: array<int> = [3, 4]\n"
        "let xs: array<Outer> = [Outer { inner: Inner { label: \"nested\", n: 7, values: values } }]\n"
        "let ys: array<Outer> = xs\n"
        "fn nested_count() -> int { return (at xs 0).inner.n }\n"
        "shadow nested_count {\n"
        "  let inner: array<Inner> = [Inner { label: \"direct\", n: 6, values: values }]\n"
        "  assert (== (at inner 0).n 6)\n"
        "  assert (== (nested_count) 7)\n"
        "  assert (== (array_get ys 0).inner.label \"nested\")\n"
        "  assert (== (at (at xs 0).inner.values 1) 4)\n"
        "  assert (== (at values 0) 3)\n"
        "}\n" MAIN_SHADOW, run_before_shadows);
}

static void check_builtin_arguments(void) {
    int first_coroutine = g_scheduler.count;
    check_program(
        "let mut saved: array<array<int>> = []\n"
        "let selected: array<int> = (at [[2, 3], [9]] 0)\n"
        "async fn twice(n: int) -> int { return (* n 2) }\n"
        "shadow twice { assert (== (twice 2) 4) }\n"
        "fn count(xs: array<int>) -> int { return await (twice (array_length xs)) }\n"
        "shadow count { assert (== (count [1, 2]) 4) }\n"
        "fn add(a: int, b: int) -> int { return (+ a b) }\n"
        "let mut ops: array<fn(int, int) -> int> = (array_new 1 add)\n"
        "shadow add {\n"
        "  assert (== (reduce [1, 2, 3] 0 add) 6)\n"
        "  assert (== (array_length [1, 2]) 2)\n"
        "  assert (== (at selected 1) 3)\n"
        "  (array_push saved [7, 8])\n"
        "  assert (== (at (at saved 0) 1) 8)\n"
        "  (array_set ops 0 add)\n"
        "  (array_push ops add)\n"
        "  let appended: fn(int, int) -> int = (at ops 1)\n"
        "  assert (== (appended 2 3) 5)\n"
        "  let combine: fn(int, int) -> int = add\n"
        "  assert (== (array_fold [1, 2] 0 combine) 3)\n"
        "  assert (== (combine 1 3) 4)\n"
        "}\n" MAIN_SHADOW, true);
    assert(g_scheduler.count > first_coroutine);
    for (int i = 0; i < MAX_COROUTINES; i++)
        assert(g_scheduler.coroutines[i].id < first_coroutine);
}

static void check_static_array_temporaries(void) {
    check_program(
        "let shared: array<string> = [\"caller\"]\n"
        "let mut saved: array<array<string>> = []\n"
        "fn ident(xs: array<string>) -> array<string> { return xs }\n"
        "shadow ident {\n"
        "  let empty: array<int> = []\n"
        "  let local: array<string> = [\"alias\"]\n"
        "  let alias: array<string> = local\n"
        "  let borrowed: array<string> = shared\n"
        "  assert (== (array_length empty) 0)\n"
        "  assert (== (at alias 0) \"alias\")\n"
        "  assert (== (at borrowed 0) \"caller\")\n"
        "  assert (== (array_length [\"m\"]) 1)\n"
        "  assert (== (array_length (ident [\"m\"])) 1)\n"
        "  assert (== (array_length (ident shared)) 1)\n"
        "  assert (== (at shared 0) \"caller\")\n"
        "  let nested: array<array<string>> = [shared, [\"child\"]]\n"
        "  assert (== (at (at nested 1) 0) \"child\")\n"
        "}\n"
        "fn choose() -> fn(array<string>) -> array<string> { return ident }\n"
        "shadow choose { assert (== (array_length ((choose) [\"computed\"])) 1) }\n"
        "fn make_local() -> array<string> {\n"
        "  if true {\n"
        "    let local: array<string> = [\"returned\"]\n"
        "    return local\n"
        "  }\n"
        "  return []\n"
        "}\n"
        "shadow make_local {\n"
        "  assert (== (at (make_local) 0) \"returned\")\n"
        "  let result: array<string> = (make_local)\n"
        "  assert (== (at result 0) \"returned\")\n"
        "}\n"
        "fn publish() -> void {\n"
        "  if true {\n"
        "    let local: array<string> = [\"saved\"]\n"
        "    (array_push saved local)\n"
        "  }\n"
        "}\n"
        "shadow publish {\n"
        "  (publish)\n"
        "  assert (== (at (at saved 0) 0) \"saved\")\n"
        "}\n"
        "fn join_literal() -> string { return (str_join [\"a\", \"b\"] \"+\") }\n"
        "shadow join_literal { assert (== (join_literal) \"a+b\") }\n"
        MAIN_SHADOW, false);
}

static void check_deferred_array(void) {
    int id = g_scheduler.count;
    check_program(
        "extern fn coro_spawn(task: fn(array<int>) -> int, xs: array<int>) -> int\n"
        "extern fn scheduler_run() -> void\n"
        "let mut queued: array<array<int>> = []\n"
        "fn worker(xs: array<int>) -> int {\n"
        "  (array_push queued xs)\n"
        "  return (at xs 0)\n"
        "}\n"
        "shadow worker { assert (== (worker [3]) 3) }\n"
        "fn launch(xs: array<int>) -> void { unsafe { (coro_spawn worker xs) } }\n"
        "shadow launch {\n"
        "  (launch [9])\n"
        "  unsafe { (scheduler_run) }\n"
        "  assert (== (at (at queued 1) 0) 9)\n"
        "  if true {\n"
        "    let local: array<int> = [11]\n"
        "    (launch local)\n"
        "  }\n"
        "  unsafe { (scheduler_run) }\n"
        "  assert (== (at (at queued 2) 0) 11)\n"
        "}\n" MAIN_SHADOW, false);
    assert(nano_coro_is_done(id));
    assert(nano_coro_result(id).as.int_val == 9);
    assert(nano_coro_release(id));
    assert(nano_coro_is_done(id + 1));
    assert(nano_coro_result(id + 1).as.int_val == 11);
    assert(nano_coro_release(id + 1));
}

static void check_lexical_callables(void) {
    check_program(
        "fn make(offset: int) -> fn(int) -> int {\n"
        "  return fn(n: int) -> int { return (+ offset n) }\n"
        "}\n"
        "shadow make { assert (== ((make 40) 2) 42) }\n"
        "let mut selected: fn(int) -> int = (make 40)\n"
        "fn swap() -> int { set selected (make 80) return 2 }\n"
        "shadow swap {\n"
        "  set selected (make 40)\n"
        "  let alias: fn(int) -> int = selected\n"
        "  assert (== (selected (swap)) 42)\n"
        "  assert (== (selected 2) 82)\n"
        "  assert (== (alias 1) 41)\n"
        "}\n" MAIN_SHADOW, true);
}

int main(void) {
    gc_init();
    check_records(false);
    check_records(true);
    check_deferred_array();
    check_builtin_arguments();
    check_static_array_temporaries();
    check_lexical_callables();
    gc_shutdown();
    return 0;
}
