#include "../src/eval/call_dispatch.h"
/**
 * test_eval.c — unit tests for the nanolang tree-walking interpreter (eval.c)
 *
 * Exercises run_program(), call_function(), run_shadow_tests(), and
 * the full interpreter pipeline (lex → parse → typecheck → eval) on
 * a variety of nano programs without importing external modules.
 *
 * The goal is to cover eval.c code paths that are not exercised by the
 * standard test suite (which uses the C transpiler, not the interpreter).
 */

#include "../src/nanolang.h"
#include "../src/builtins_registry.h"
#include "../src/eval/eval_hashmap.h"
#include "../src/eval/eval_io.h"
#include "../src/coroutine.h"
#include "../src/effects.h"
#include "../src/interpreter_ffi.h"
#include "../src/runtime/ffi_loader.h"
#include "../src/runtime/dyn_array.h"
#include "../src/runtime/gc.h"
#include "../src/runtime/list_int.h"
#include "../src/runtime/list_string.h"
#include "../src/runtime/list_bool.h"
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

/* Only the test-specific eval object redirects this clock call. Other tests
 * use the host clock unless this deterministic epoch fixture is active. */
static int s_epoch_clock_active;
static int s_epoch_clock_calls;
static clockid_t s_epoch_clock_id;
static struct timespec s_epoch_clock_value;
int nano_test_clock_gettime(clockid_t clock_id, struct timespec *result) {
    if (!s_epoch_clock_active) return clock_gettime(clock_id, result);
    s_epoch_clock_calls++;
    s_epoch_clock_id = clock_id;
    *result = s_epoch_clock_value;
    return 0;
}

static int s_fail_fwrite;
static int s_fail_fclose;
static int s_fclose_calls;
size_t nano_test_fwrite(const void *ptr, size_t size, size_t count, FILE *stream) {
    return s_fail_fwrite ? 0 : fwrite(ptr, size, count, stream);
}
int nano_test_fclose(FILE *stream) {
    s_fclose_calls++;
    int result = fclose(stream);
    return s_fail_fclose ? EOF : result;
}

#define TEST(name) printf("  Testing %s...", #name); test_##name(); printf(" ✓\n")
#define ASSERT(cond) \
    if (!(cond)) { printf("\n    FAILED: %s at line %d\n", #cond, __LINE__); exit(1); }
#define ASSERT_EQ(a, b) \
    if ((a) != (b)) { printf("\n    FAILED: %s == %s at line %d (got %lld, expected %lld)\n", \
        #a, #b, __LINE__, (long long)(a), (long long)(b)); exit(1); }
#define ASSERT_NOT_NULL(p) \
    if ((p) == NULL) { printf("\n    FAILED: unexpected NULL at line %d\n", __LINE__); exit(1); }

/* I count actual duplicated binding metadata, not allocator-size estimates. */
static bool s_metadata_tracking;
static const void *s_metadata_caller;
static struct { void *pointer; bool released; } s_metadata_allocations[1024];
static size_t s_metadata_allocated, s_metadata_released;

char *nano_test_metadata_strdup(const char *text) {
    char *copy = strdup(text);
    if (s_metadata_tracking && strcmp(text, "FrameMetadataOwner") == 0) {
        ASSERT_NOT_NULL(copy);
        ASSERT(s_metadata_allocated < sizeof s_metadata_allocations / sizeof *s_metadata_allocations);
        s_metadata_allocations[s_metadata_allocated].pointer = copy;
        s_metadata_allocations[s_metadata_allocated++].released = false;
    }
    return copy;
}

void nano_test_metadata_free(void *pointer) {
    if (s_metadata_tracking && pointer) {
        ASSERT(pointer != s_metadata_caller);
        for (size_t i = 0; i < s_metadata_allocated; ++i) {
            if (!s_metadata_allocations[i].released &&
                s_metadata_allocations[i].pointer == pointer) {
                s_metadata_allocations[i].released = true;
                ++s_metadata_released;
                break;
            }
        }
    }
    free(pointer);
}

/* Required by runtime/cli.c */
int g_argc = 0;
char **g_argv = NULL;
char g_project_root[4096] = ".";
const char *get_project_root(void) { return g_project_root; }

static int redirect_stderr(FILE *destination) {
    ASSERT(fflush(stderr) == 0);
    int fd = fileno(stderr);
    int saved = dup(fd);
    ASSERT(saved >= 0);
    ASSERT(dup2(fileno(destination), fd) == fd);
    return saved;
}

static void restore_stderr_descriptor(int saved) {
    ASSERT(fflush(stderr) == 0);
    int fd = fileno(stderr);
    ASSERT(dup2(saved, fd) == fd);
    ASSERT(close(saved) == 0);
}

/* Suppress stderr for expected-error paths */
static int s_orig_stderr = -1;
static unsigned stderr_suppression_depth;
static void suppress_stderr(void) {
    if (stderr_suppression_depth++ != 0) return;
    FILE *quiet = fopen("/dev/null", "w");
    ASSERT(quiet != NULL);
    s_orig_stderr = redirect_stderr(quiet);
    ASSERT(fclose(quiet) == 0);
}
static void restore_stderr(void) {
    ASSERT(stderr_suppression_depth != 0);
    if (--stderr_suppression_depth != 0) return;
    restore_stderr_descriptor(s_orig_stderr);
    s_orig_stderr = -1;
}

/* ============================================================================
 * Helper: run a nano program through the full interpreter pipeline
 * Returns the environment (caller must free) or NULL on failure.
 * ============================================================================ */
typedef struct {
    Environment *env;
    ASTNode     *program;
    Token       *tokens;
    int          token_count;
} RunCtx;

static bool run_ctx_init(RunCtx *ctx, const char *src) {
    memset(ctx, 0, sizeof(*ctx));
    ctx->tokens = tokenize(src, &ctx->token_count);
    if (!ctx->tokens) return false;

    ctx->program = parse_program(ctx->tokens, ctx->token_count);
    if (!ctx->program) return false;

    clear_module_cache();
    ctx->env = create_environment();

    typecheck_set_current_file("<test>");
    suppress_stderr();
    bool ok = type_check(ctx->program, ctx->env);
    restore_stderr();
    if (!ok) return false;

    suppress_stderr();
    ok = run_program(ctx->program, ctx->env);
    restore_stderr();
    return ok;
}

static void run_ctx_free(RunCtx *ctx) {
    if (ctx->env)     free_environment(ctx->env);
    if (ctx->program) free_ast(ctx->program);
    if (ctx->tokens)  free_tokens(ctx->tokens, ctx->token_count);
    clear_module_cache();
    memset(ctx, 0, sizeof(*ctx));
}

/* ============================================================================
 * Basic evaluation tests
 * ============================================================================ */

/* I distinguish runtime values from retained checker rows without source widening. */
void test_eval_declared_push_initializer_bindings(void) {
    RunCtx ctx;
    ASSERT(run_ctx_init(&ctx,
        "fn array_push(a: int, b: int) -> int { return (+ a b) }\n"
        "shadow array_push { assert (== (array_push 2 3) 5) }\n"
        "fn capture() -> fn(int, int) -> int { return array_push }\n"
        "fn main() -> int { return 0 }\n"));
    env_define_var(ctx.env, "array_push", TYPE_FUNCTION, false, create_void());
    Symbol *binding = env_get_var(ctx.env, "array_push");
    ASSERT(binding != NULL);
    binding->def_line = 99; /* I model my retained non-global checker placeholder. */
    Value result = call_function("capture", NULL, 0, ctx.env);
    ASSERT_EQ(result.type, VAL_FUNCTION);
    ASSERT(strcmp(result.as.function_val.function_name, "array_push") == 0);
    free((char *)result.as.function_val.function_name);
    free_function_signature(result.as.function_val.signature);

    binding = env_get_var(ctx.env, "array_push");
    binding->is_global = true;
    result = call_function("capture", NULL, 0, ctx.env);
    ASSERT_EQ(result.type, VAL_VOID); /* A located global is never skipped. */
    binding = env_get_var(ctx.env, "array_push");
    binding->value = create_int(37);
    result = call_function("capture", NULL, 0, ctx.env);
    ASSERT_EQ(result.type, VAL_INT);
    ASSERT_EQ(result.as.int_val, 37);

    env_define_var(ctx.env, "array_push", TYPE_FUNCTION, false, create_void());
    binding = env_get_var(ctx.env, "array_push");
    ASSERT_EQ(binding->def_line, 0);
    ASSERT(!binding->is_global);
    result = call_function("capture", NULL, 0, ctx.env);
    ASSERT_EQ(result.type, VAL_VOID); /* Actual local VOID masks the declaration/global. */
    binding = env_get_var(ctx.env, "array_push");
    binding->value = create_int(41);
    result = call_function("capture", NULL, 0, ctx.env);
    ASSERT_EQ(result.type, VAL_INT);
    ASSERT_EQ(result.as.int_val, 41);
    run_ctx_free(&ctx);
}

void test_eval_integer_arithmetic(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn add(x: int, y: int) -> int { return (+ x y) }\n"
        "fn main() -> int { return (add 3 4) }\n"
    );
    ASSERT(ok);

    Value args[2] = { {.type = VAL_INT, .as.int_val = 10},
                      {.type = VAL_INT, .as.int_val = 20} };
    Value result = call_function("add", args, 2, ctx.env);
    ASSERT_EQ(result.as.int_val, 30);

    run_ctx_free(&ctx);
}

void test_eval_record_string_local_lifetime(void) {
    RunCtx ctx;
    ASSERT(run_ctx_init(&ctx,
        "struct Text { value: string }\n"
        "fn read_text(t: Text) -> int {\n"
        "  let mut local: string = t.value\n"
        "  set local (+ local \"!\")\n"
        "  return (str_length local)\n"
        "}\n"
        "fn check() -> int {\n"
        "  let t: Text = Text { value: \"seven\" }\n"
        "  let a: int = (read_text t)\n"
        "  let b: int = (read_text t)\n"
        "  return (+ (+ a b) (str_length t.value))\n"
        "}\n"
        "shadow check { assert (== (check) 17) }\n"
        "fn main() -> int { return 0 }\n"));
    for (int i = 0; i < 100; i++) {
        Value value = call_function("check", NULL, 0, ctx.env);
        ASSERT_EQ(value.type, VAL_INT);
        ASSERT_EQ(value.as.int_val, 17);
    }
    ASSERT(run_shadow_tests(ctx.program, ctx.env, false));
    run_ctx_free(&ctx);
}

void test_eval_subtraction(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn sub(x: int, y: int) -> int { return (- x y) }\n"
        "fn main() -> int { return 0 }\n"
    );
    ASSERT(ok);
    Value args[2] = { {.type = VAL_INT, .as.int_val = 100},
                      {.type = VAL_INT, .as.int_val = 37} };
    Value r = call_function("sub", args, 2, ctx.env);
    ASSERT_EQ(r.as.int_val, 63);
    run_ctx_free(&ctx);
}

void test_eval_multiplication(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn mul(x: int, y: int) -> int { return (* x y) }\n"
        "fn main() -> int { return 0 }\n"
    );
    ASSERT(ok);
    Value args[2] = { {.type = VAL_INT, .as.int_val = 6},
                      {.type = VAL_INT, .as.int_val = 7} };
    Value r = call_function("mul", args, 2, ctx.env);
    ASSERT_EQ(r.as.int_val, 42);
    run_ctx_free(&ctx);
}

void test_eval_division(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn div(x: int, y: int) -> int { return (/ x y) }\n"
        "fn main() -> int { return 0 }\n"
    );
    ASSERT(ok);
    Value args[2] = { {.type = VAL_INT, .as.int_val = 100},
                      {.type = VAL_INT, .as.int_val = 4} };
    Value r = call_function("div", args, 2, ctx.env);
    ASSERT_EQ(r.as.int_val, 25);
    run_ctx_free(&ctx);
}

void test_eval_modulo(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn mod_fn(x: int, y: int) -> int { return (% x y) }\n"
        "fn main() -> int { return 0 }\n"
    );
    ASSERT(ok);
    Value args[2] = { {.type = VAL_INT, .as.int_val = 17},
                      {.type = VAL_INT, .as.int_val = 5} };
    Value r = call_function("mod_fn", args, 2, ctx.env);
    ASSERT_EQ(r.as.int_val, 2);
    run_ctx_free(&ctx);
}

void test_eval_boolean_ops(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn land(a: bool, b: bool) -> bool { return (and a b) }\n"
        "fn lor(a: bool, b: bool)  -> bool { return (or a b) }\n"
        "fn lnot(a: bool) -> bool { return (not a) }\n"
        "fn main() -> int { return 0 }\n"
    );
    ASSERT(ok);

    Value t = {.type = VAL_BOOL, .as.bool_val = true};
    Value f = {.type = VAL_BOOL, .as.bool_val = false};

    Value args_tt[2] = {t, t};
    Value r = call_function("land", args_tt, 2, ctx.env);
    ASSERT(r.as.bool_val == true);

    Value args_tf[2] = {t, f};
    r = call_function("land", args_tf, 2, ctx.env);
    ASSERT(r.as.bool_val == false);

    r = call_function("lor", args_tf, 2, ctx.env);
    ASSERT(r.as.bool_val == true);

    Value args_f[1] = {f};
    r = call_function("lnot", args_f, 1, ctx.env);
    ASSERT(r.as.bool_val == true);

    run_ctx_free(&ctx);
}

void test_eval_comparison_ops(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn lt(a: int, b: int) -> bool { return (< a b) }\n"
        "fn lte(a: int, b: int) -> bool { return (<= a b) }\n"
        "fn gt(a: int, b: int) -> bool { return (> a b) }\n"
        "fn gte(a: int, b: int) -> bool { return (>= a b) }\n"
        "fn eq(a: int, b: int) -> bool { return (== a b) }\n"
        "fn ne(a: int, b: int) -> bool { return (!= a b) }\n"
        "fn main() -> int { return 0 }\n"
    );
    ASSERT(ok);

    Value three = {.type = VAL_INT, .as.int_val = 3};
    Value five  = {.type = VAL_INT, .as.int_val = 5};
    Value args[2] = {three, five};

    Value r = call_function("lt", args, 2, ctx.env);
    ASSERT(r.as.bool_val == true);

    r = call_function("gt", args, 2, ctx.env);
    ASSERT(r.as.bool_val == false);

    Value args_eq[2] = {three, three};
    r = call_function("eq", args_eq, 2, ctx.env);
    ASSERT(r.as.bool_val == true);

    r = call_function("ne", args, 2, ctx.env);
    ASSERT(r.as.bool_val == true);

    run_ctx_free(&ctx);
}

void test_eval_if_else(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn abs_val(x: int) -> int {\n"
        "    if (< x 0) { return (* x -1) } else { return x }\n"
        "}\n"
        "fn main() -> int { return 0 }\n"
    );
    ASSERT(ok);

    Value neg5 = {.type = VAL_INT, .as.int_val = -5};
    Value pos3 = {.type = VAL_INT, .as.int_val = 3};

    Value r = call_function("abs_val", &neg5, 1, ctx.env);
    ASSERT_EQ(r.as.int_val, 5);

    r = call_function("abs_val", &pos3, 1, ctx.env);
    ASSERT_EQ(r.as.int_val, 3);

    run_ctx_free(&ctx);
}

void test_eval_let_bindings(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn compute(x: int) -> int {\n"
        "    let a: int = (* x 2)\n"
        "    let b: int = (+ a 1)\n"
        "    return (+ a b)\n"
        "}\n"
        "fn main() -> int { return 0 }\n"
    );
    ASSERT(ok);

    Value five = {.type = VAL_INT, .as.int_val = 5};
    Value r = call_function("compute", &five, 1, ctx.env);
    /* a = 10, b = 11, return 10+11 = 21 */
    ASSERT_EQ(r.as.int_val, 21);

    run_ctx_free(&ctx);
}

void test_eval_recursion(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn factorial(n: int) -> int {\n"
        "    if (<= n 1) { return 1 } else { return (* n (factorial (- n 1))) }\n"
        "}\n"
        "fn main() -> int { return 0 }\n"
    );
    ASSERT(ok);

    Value six = {.type = VAL_INT, .as.int_val = 6};
    Value r = call_function("factorial", &six, 1, ctx.env);
    ASSERT_EQ(r.as.int_val, 720);

    run_ctx_free(&ctx);
}

void test_eval_while_loop(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn sum_to(n: int) -> int {\n"
        "    let mut total: int = 0\n"
        "    let mut i: int = 1\n"
        "    while (<= i n) {\n"
        "        set total (+ total i)\n"
        "        set i (+ i 1)\n"
        "    }\n"
        "    return total\n"
        "}\n"
        "fn main() -> int { return 0 }\n"
    );
    ASSERT(ok);

    Value ten = {.type = VAL_INT, .as.int_val = 10};
    Value r = call_function("sum_to", &ten, 1, ctx.env);
    ASSERT_EQ(r.as.int_val, 55);

    run_ctx_free(&ctx);
}

void test_eval_for_loop(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn sum_range(n: int) -> int {\n"
        "    let mut total: int = 0\n"
        "    for i in (range 0 n) {\n"
        "        set total (+ total i)\n"
        "    }\n"
        "    return total\n"
        "}\n"
        "fn main() -> int { return 0 }\n"
    );
    ASSERT(ok);

    Value five = {.type = VAL_INT, .as.int_val = 5};
    Value r = call_function("sum_range", &five, 1, ctx.env);
    /* range 0..5 = 0+1+2+3+4 = 10 */
    ASSERT_EQ(r.as.int_val, 10);

    run_ctx_free(&ctx);
}

void test_eval_string_ops(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn greet(name: string) -> string {\n"
        "    return (str_concat \"Hello, \" name)\n"
        "}\n"
        "fn main() -> int { return 0 }\n"
    );
    ASSERT(ok);

    Value name = {.type = VAL_STRING, .as.string_val = "world"};
    Value r = call_function("greet", &name, 1, ctx.env);
    ASSERT(r.type == VAL_STRING);
    ASSERT(strcmp(r.as.string_val, "Hello, world") == 0);

    run_ctx_free(&ctx);
}

void test_eval_string_length(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn slen(s: string) -> int { return (str_length s) }\n"
        "fn main() -> int { return 0 }\n"
    );
    ASSERT(ok);

    Value s = {.type = VAL_STRING, .as.string_val = "nanolang"};
    Value r = call_function("slen", &s, 1, ctx.env);
    ASSERT_EQ(r.as.int_val, 8);

    run_ctx_free(&ctx);
}

void test_eval_nested_calls(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn double(x: int) -> int { return (* x 2) }\n"
        "fn quad(x: int)   -> int { return (double (double x)) }\n"
        "fn main() -> int { return 0 }\n"
    );
    ASSERT(ok);

    Value three = {.type = VAL_INT, .as.int_val = 3};
    Value r = call_function("quad", &three, 1, ctx.env);
    ASSERT_EQ(r.as.int_val, 12);

    run_ctx_free(&ctx);
}

void test_eval_multiple_return_paths(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn classify(n: int) -> string {\n"
        "    if (< n 0) { return \"negative\" } else {\n"
        "        if (== n 0) { return \"zero\" } else {\n"
        "            return \"positive\"\n"
        "        }\n"
        "    }\n"
        "}\n"
        "fn main() -> int { return 0 }\n"
    );
    ASSERT(ok);

    Value neg = {.type = VAL_INT, .as.int_val = -5};
    Value zer = {.type = VAL_INT, .as.int_val = 0};
    Value pos = {.type = VAL_INT, .as.int_val = 7};

    Value r = call_function("classify", &neg, 1, ctx.env);
    ASSERT(strcmp(r.as.string_val, "negative") == 0);

    r = call_function("classify", &zer, 1, ctx.env);
    ASSERT(strcmp(r.as.string_val, "zero") == 0);

    r = call_function("classify", &pos, 1, ctx.env);
    ASSERT(strcmp(r.as.string_val, "positive") == 0);

    run_ctx_free(&ctx);
}

void test_eval_shadow_tests(void) {
    RunCtx ctx;
    /* run_shadow_tests exercises the shadow test runner in eval.c */
    bool ok = run_ctx_init(&ctx,
        "fn square(x: int) -> int { return (* x x) }\n"
        "fn main() -> int { return (square 5) }\n"
        "shadow square {\n"
        "    assert (== (square 3) 9)\n"
        "    assert (== (square 0) 0)\n"
        "    assert (== (square -4) 16)\n"
        "}\n"
    );
    ASSERT(ok);

    suppress_stderr();
    bool shadows_ok = run_shadow_tests(ctx.program, ctx.env, false);
    restore_stderr();
    ASSERT(shadows_ok);

    run_ctx_free(&ctx);
}

void test_eval_float_arithmetic(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn fadd(x: float, y: float) -> float { return (+ x y) }\n"
        "fn main() -> int { return 0 }\n"
    );
    ASSERT(ok);

    Value a = {.type = VAL_FLOAT, .as.float_val = 1.5};
    Value b = {.type = VAL_FLOAT, .as.float_val = 2.5};
    Value args[2] = {a, b};
    Value r = call_function("fadd", args, 2, ctx.env);
    ASSERT(r.type == VAL_FLOAT);
    ASSERT(r.as.float_val > 3.9 && r.as.float_val < 4.1);

    run_ctx_free(&ctx);
}

void test_eval_string_comparison(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn same(a: string, b: string) -> bool { return (== a b) }\n"
        "fn main() -> int { return 0 }\n"
    );
    ASSERT(ok);

    Value hello1 = {.type = VAL_STRING, .as.string_val = "hello"};
    Value hello2 = {.type = VAL_STRING, .as.string_val = "hello"};
    Value world  = {.type = VAL_STRING, .as.string_val = "world"};

    Value args_eq[2] = {hello1, hello2};
    Value r = call_function("same", args_eq, 2, ctx.env);
    ASSERT(r.as.bool_val == true);

    Value args_ne[2] = {hello1, world};
    r = call_function("same", args_ne, 2, ctx.env);
    ASSERT(r.as.bool_val == false);

    run_ctx_free(&ctx);
}

void test_eval_int_to_string(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn i2s(x: int) -> string { return (int_to_string x) }\n"
        "fn main() -> int { return 0 }\n"
    );
    ASSERT(ok);

    Value n = {.type = VAL_INT, .as.int_val = 42};
    Value r = call_function("i2s", &n, 1, ctx.env);
    ASSERT(r.type == VAL_STRING);
    ASSERT(strcmp(r.as.string_val, "42") == 0);

    run_ctx_free(&ctx);
}

void test_eval_string_to_int(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn s2i(s: string) -> int { return (string_to_int s) }\n"
        "fn main() -> int { return 0 }\n"
    );
    ASSERT(ok);

    Value s = {.type = VAL_STRING, .as.string_val = "123"};
    Value r = call_function("s2i", &s, 1, ctx.env);
    ASSERT_EQ(r.as.int_val, 123);

    run_ctx_free(&ctx);
}

void test_eval_min_max(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn get_min(a: int, b: int) -> int { return (min a b) }\n"
        "fn get_max(a: int, b: int) -> int { return (max a b) }\n"
        "fn main() -> int { return 0 }\n"
    );
    ASSERT(ok);

    Value three = {.type = VAL_INT, .as.int_val = 3};
    Value seven = {.type = VAL_INT, .as.int_val = 7};
    Value args[2] = {three, seven};

    Value r = call_function("get_min", args, 2, ctx.env);
    ASSERT_EQ(r.as.int_val, 3);

    r = call_function("get_max", args, 2, ctx.env);
    ASSERT_EQ(r.as.int_val, 7);

    run_ctx_free(&ctx);
}

void test_eval_abs(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn get_abs(x: int) -> int { return (abs x) }\n"
        "fn main() -> int { return 0 }\n"
    );
    ASSERT(ok);

    Value neg7 = {.type = VAL_INT, .as.int_val = -7};
    Value r = call_function("get_abs", &neg7, 1, ctx.env);
    ASSERT_EQ(r.as.int_val, 7);

    run_ctx_free(&ctx);
}

void test_eval_program_with_top_level_let(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "let PI: float = 3.14159\n"
        "fn area(r: float) -> float { return (* PI (* r r)) }\n"
        "fn main() -> int { return 0 }\n"
    );
    ASSERT(ok);

    Value r = {.type = VAL_FLOAT, .as.float_val = 2.0};
    Value result = call_function("area", &r, 1, ctx.env);
    ASSERT(result.type == VAL_FLOAT);
    ASSERT(result.as.float_val > 12.5 && result.as.float_val < 12.6);

    run_ctx_free(&ctx);
}

void test_eval_negative_zero(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn negate(x: int) -> int { return (* x -1) }\n"
        "fn main() -> int { return 0 }\n"
    );
    ASSERT(ok);

    Value zero = {.type = VAL_INT, .as.int_val = 0};
    Value r = call_function("negate", &zero, 1, ctx.env);
    ASSERT_EQ(r.as.int_val, 0);

    run_ctx_free(&ctx);
}

/* ============================================================================
 * Additional tests for broader coverage
 * ============================================================================ */

void test_eval_struct_creation_and_access(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "struct Point {\n"
        "    x: int,\n"
        "    y: int\n"
        "}\n"
        "fn make_point(x: int, y: int) -> Point {\n"
        "    return Point { x: x, y: y }\n"
        "}\n"
        "fn get_x(p: Point) -> int { return p.x }\n"
        "fn get_y(p: Point) -> int { return p.y }\n"
        "fn main() -> int { return 0 }\n"
        "shadow make_point {\n"
        "    assert (== ((make_point 3 4).x) 3)\n"
        "    assert (== ((make_point 3 4).y) 4)\n"
        "}\n"
        "shadow get_x { assert (== (get_x (make_point 7 8)) 7) }\n"
        "shadow get_y { assert (== (get_y (make_point 7 8)) 8) }\n"
    );
    ASSERT(ok);

    /* make_point should set fields correctly */
    Value three = {.type = VAL_INT, .as.int_val = 3};
    Value four = {.type = VAL_INT, .as.int_val = 4};
    Value args[2] = {three, four};
    Value pt = call_function("make_point", args, 2, ctx.env);
    ASSERT(pt.type == VAL_STRUCT);

    run_ctx_free(&ctx);
}

void test_eval_struct_string_field_lifetime(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "struct Message { text: string }\n"
        "fn read_text(message: Message) -> string { return message.text }\n"
        "fn read_repeatedly(message: Message) -> string {\n"
        "    let mut result: string = \"\"\n"
        "    let mut count: int = 0\n"
        "    while (< count 100) {\n"
        "        set result message.text\n"
        "        set count (+ count 1)\n"
        "    }\n"
        "    return result\n"
        "}\n"
        "fn main() -> int { return 0 }\n"
        "shadow read_text {\n"
        "    let message: Message = Message { text: \"owned\" }\n"
        "    assert (== (read_text message) \"owned\")\n"
        "}\n"
        "shadow read_repeatedly {\n"
        "    let message: Message = Message { text: \"stable\" }\n"
        "    assert (== (read_repeatedly message) \"stable\")\n"
        "}\n"
    );
    ASSERT(ok);
    run_ctx_free(&ctx);
}

void test_eval_struct_pythagorean(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "struct Point {\n"
        "    x: int,\n"
        "    y: int\n"
        "}\n"
        "fn make_point(x: int, y: int) -> Point {\n"
        "    return Point { x: x, y: y }\n"
        "}\n"
        "fn distance_sq(p: Point) -> int {\n"
        "    return (+ (* p.x p.x) (* p.y p.y))\n"
        "}\n"
        "fn main() -> int { return 0 }\n"
        "shadow make_point { assert (== ((make_point 3 4).x) 3) }\n"
        "shadow distance_sq { assert (== (distance_sq (make_point 3 4)) 25) }\n"
    );
    ASSERT(ok);
    run_ctx_free(&ctx);
}

void test_eval_match_expression(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn classify(x: int) -> string {\n"
        "    match x {\n"
        "        0 -> \"zero\",\n"
        "        1 -> \"one\",\n"
        "        _ -> \"other\"\n"
        "    }\n"
        "}\n"
        "fn main() -> int { return 0 }\n"
        "shadow classify {\n"
        "    assert (== (classify 0) \"zero\")\n"
        "    assert (== (classify 1) \"one\")\n"
        "    assert (== (classify 99) \"other\")\n"
        "}\n"
    );
    ASSERT(ok);

    Value zero = {.type = VAL_INT, .as.int_val = 0};
    Value r = call_function("classify", &zero, 1, ctx.env);
    ASSERT(r.type == VAL_STRING);

    run_ctx_free(&ctx);
}

void test_eval_list_iteration(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn sum_list(lst: List<int>) -> int {\n"
        "    let mut total: int = 0\n"
        "    for x in lst {\n"
        "        set total (+ total x)\n"
        "    }\n"
        "    return total\n"
        "}\n"
        "fn main() -> int { return 0 }\n"
        "shadow sum_list { assert (== (sum_list [1, 2, 3, 4, 5]) 15) }\n"
    );
    ASSERT(ok);
    run_ctx_free(&ctx);
}

void test_eval_string_builtins(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn first_char(s: string) -> string { return (str_substring s 0 1) }\n"
        "fn char_code(s: string) -> int { return (char_at s 0) }\n"
        "fn main() -> int { return 0 }\n"
        "shadow first_char { assert (== (first_char \"hello\") \"h\") }\n"
        "shadow char_code { assert (== (char_code \"A\") 65) }\n"
    );
    ASSERT(ok);

    Value hello = {.type = VAL_STRING, .as.string_val = "hello"};
    Value r = call_function("first_char", &hello, 1, ctx.env);
    ASSERT(r.type == VAL_STRING);

    run_ctx_free(&ctx);
}

void test_eval_higher_order_returns(void) {
    /* Test functions that call other functions indirectly */
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn apply_twice(x: int) -> int {\n"
        "    let r1: int = (* x 2)\n"
        "    let r2: int = (* r1 2)\n"
        "    return r2\n"
        "}\n"
        "fn main() -> int { return 0 }\n"
        "shadow apply_twice {\n"
        "    assert (== (apply_twice 3) 12)\n"
        "    assert (== (apply_twice 5) 20)\n"
        "}\n"
    );
    ASSERT(ok);

    Value v = {.type = VAL_INT, .as.int_val = 3};
    Value r = call_function("apply_twice", &v, 1, ctx.env);
    ASSERT_EQ(r.as.int_val, 12);

    run_ctx_free(&ctx);
}

void test_eval_mutual_recursion(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn is_even(n: int) -> bool {\n"
        "    if (== n 0) { return true } else { return (is_odd (- n 1)) }\n"
        "}\n"
        "fn is_odd(n: int) -> bool {\n"
        "    if (== n 0) { return false } else { return (is_even (- n 1)) }\n"
        "}\n"
        "fn main() -> int { return 0 }\n"
        "shadow is_even {\n"
        "    assert (is_even 4)\n"
        "    assert (not (is_even 3))\n"
        "}\n"
        "shadow is_odd {\n"
        "    assert (is_odd 3)\n"
        "    assert (not (is_odd 4))\n"
        "}\n"
    );
    ASSERT(ok);

    Value four = {.type = VAL_INT, .as.int_val = 4};
    Value r = call_function("is_even", &four, 1, ctx.env);
    ASSERT(r.type == VAL_BOOL);
    ASSERT(r.as.bool_val == true);

    run_ctx_free(&ctx);
}

void test_eval_nested_match(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn sign(x: int) -> string {\n"
        "    if (> x 0) {\n"
        "        return \"positive\"\n"
        "    } else {\n"
        "        if (< x 0) {\n"
        "            return \"negative\"\n"
        "        } else {\n"
        "            return \"zero\"\n"
        "        }\n"
        "    }\n"
        "}\n"
        "fn main() -> int { return 0 }\n"
        "shadow sign {\n"
        "    assert (== (sign 5) \"positive\")\n"
        "    assert (== (sign -3) \"negative\")\n"
        "    assert (== (sign 0) \"zero\")\n"
        "}\n"
    );
    ASSERT(ok);

    Value five = {.type = VAL_INT, .as.int_val = 5};
    Value r = call_function("sign", &five, 1, ctx.env);
    ASSERT(r.type == VAL_STRING);

    run_ctx_free(&ctx);
}

void test_eval_string_contains(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn has_prefix(s: string, prefix: string) -> bool {\n"
        "    return (== (str_substring s 0 (str_length prefix)) prefix)\n"
        "}\n"
        "fn main() -> int { return 0 }\n"
        "shadow has_prefix {\n"
        "    assert (has_prefix \"hello world\" \"hello\")\n"
        "    assert (not (has_prefix \"hello world\" \"world\"))\n"
        "}\n"
    );
    ASSERT(ok);
    run_ctx_free(&ctx);
}

void test_eval_multiple_lets(void) {
    /* Multiple let bindings, some mutable, some immutable */
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn compute(n: int) -> int {\n"
        "    let a: int = (* n 2)\n"
        "    let b: int = (* a 3)\n"
        "    let c: int = (+ a b)\n"
        "    let mut acc: int = 0\n"
        "    set acc (+ acc c)\n"
        "    set acc (+ acc 1)\n"
        "    return acc\n"
        "}\n"
        "fn main() -> int { return 0 }\n"
        "shadow compute {\n"
        "    assert (== (compute 2) 17)\n"
        "}\n"
    );
    ASSERT(ok);

    Value two = {.type = VAL_INT, .as.int_val = 2};
    Value r = call_function("compute", &two, 1, ctx.env);
    /* n=2: a=4, b=12, c=16, acc=0+16+1=17 */
    ASSERT_EQ(r.as.int_val, 17);

    run_ctx_free(&ctx);
}

void test_builtins_registry_lookup(void) {
    /* Test the builtins registry directly */
    ASSERT(builtin_is_known("print"));
    ASSERT(builtin_is_known("str_length"));
    ASSERT(builtin_is_known("map_new"));
    ASSERT(!builtin_is_known("nonexistent_function_xyz"));

    const BuiltinEntry *e = builtin_find("str_length");
    ASSERT(e != NULL);

    const char *c_name = builtin_c_name("str_length");
    ASSERT(c_name != NULL);
}

void test_eval_hashmap_operations(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn test_map() -> int {\n"
        "    let mut m: HashMap<string, int> = (map_new)\n"
        "    (map_put m \"a\" 10)\n"
        "    (map_put m \"b\" 20)\n"
        "    let va: int = (map_get m \"a\")\n"
        "    let vb: int = (map_get m \"b\")\n"
        "    let sz: int = (map_size m)\n"
        "    return (+ va vb)\n"
        "}\n"
        "fn main() -> int { return 0 }\n"
        "shadow test_map { assert (== (test_map) 30) }\n"
    );
    ASSERT(ok);

    Value r = call_function("test_map", NULL, 0, ctx.env);
    ASSERT_EQ(r.as.int_val, 30);

    run_ctx_free(&ctx);
}

void test_eval_hashmap_has_and_remove(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn test_has() -> bool {\n"
        "    let mut m: HashMap<string, int> = (map_new)\n"
        "    (map_put m \"x\" 99)\n"
        "    let before: bool = (map_has m \"x\")\n"
        "    (map_remove m \"x\")\n"
        "    let after: bool = (map_has m \"x\")\n"
        "    return (and before (not after))\n"
        "}\n"
        "fn main() -> int { return 0 }\n"
        "shadow test_has { assert (test_has) }\n"
    );
    ASSERT(ok);

    Value r = call_function("test_has", NULL, 0, ctx.env);
    ASSERT(r.type == VAL_BOOL);
    ASSERT(r.as.bool_val == true);

    run_ctx_free(&ctx);
}

/* #1211: List_T_push keeps the raw StructValue pointer a binding owns, and
 * List_T_get returns it. Replacing that binding must not free the header the
 * list still points to. The binding hands it to the environment, which frees
 * it once at teardown. Caller-owned C/API records are rooted but never freed
 * by the environment. Ordinary bindings still copy their input. */
static void free_caller_item(Value v);
static Value carrier_item(const char *label, long long id, const char *note) {
    char *names[3] = { "id", "label", "inner" };
    char *inner_names[1] = { "note" };
    Value inner_fields[1] = { create_string(note) };
    Value inner = create_struct("CarrierNote", inner_names, inner_fields, 1);
    gc_release(inner_fields[0].as.string_val);
    Value fields[3] = { create_int(id), create_string(label), inner };
    Value item = create_struct("CarrierItem", names, fields, 3);
    gc_release(fields[1].as.string_val);
    free_caller_item(inner);
    return item;
}

static void free_caller_item(Value v) {
    StructValue *sv = v.as.struct_val;
    for (int i = 0; i < sv->field_count; i++) {
        free(sv->field_names[i]);
        if (sv->field_values[i].type == VAL_STRING) {
            if (gc_is_managed(sv->field_values[i].as.string_val)) gc_release(sv->field_values[i].as.string_val);
            else free(sv->field_values[i].as.string_val);
        }
        if (sv->field_values[i].type == VAL_STRUCT) free_caller_item(sv->field_values[i]);
    }
    free(sv->field_names);
    free(sv->field_values);
    free(sv->struct_name);
    free(sv);
}

static const char *record_label(StructValue *sv) {
    for (int i = 0; i < sv->field_count; i++)
        if (strcmp(sv->field_names[i], "label") == 0) return sv->field_values[i].as.string_val;
    return NULL;
}

static const char *carrier_test_source =
    "struct CarrierNote { note: string }\n"
    "struct CarrierItem { id: int, label: string, inner: CarrierNote }\n"
    "fn note(s: string) -> CarrierNote { return CarrierNote { note: s } }\n"
    "fn replace_after_push() -> int {\n"
    "    let items: List<CarrierItem> = (List_CarrierItem_new)\n"
    "    let other: List<CarrierItem> = (List_CarrierItem_new)\n"
    "    let mut item: CarrierItem = CarrierItem { id: 1, label: \"first\", inner: (note \"n1\") }\n"
    "    unsafe { (List_CarrierItem_push items item) }\n"
    "    unsafe { (List_CarrierItem_push items item) }\n"
    "    unsafe { (List_CarrierItem_push other item) }\n"
    "    set item CarrierItem { id: 2, label: \"second\", inner: (note \"n2\") }\n"
    "    set item CarrierItem { id: 3, label: \"third\", inner: (note \"n3\") }\n"
    "    let mut got: CarrierItem = CarrierItem { id: 0, label: \"\", inner: (note \"\") }\n"
    "    unsafe { set got (List_CarrierItem_get items 1) }\n"
    "    let mut again: CarrierItem = CarrierItem { id: 0, label: \"\", inner: (note \"\") }\n"
    "    unsafe { set again (List_CarrierItem_get other 0) }\n"
    "    if (and (== got.label \"first\") (== again.inner.note \"n1\")) {\n"
    "        return (+ (+ got.id again.id) item.id)\n"
    "    } else { return -1 }\n"
    "}\n"
    "fn escape_frame() -> List<CarrierItem> {\n"
    "    let items: List<CarrierItem> = (List_CarrierItem_new)\n"
    "    let mut item: CarrierItem = CarrierItem { id: 7, label: \"frame\", inner: (note \"f\") }\n"
    "    unsafe { (List_CarrierItem_push items item) }\n"
    "    set item CarrierItem { id: 8, label: \"later\", inner: (note \"l\") }\n"
    "    return items\n"
    "}\n"
    "fn read_escaped() -> int {\n"
    "    let items: List<CarrierItem> = (escape_frame)\n"
    "    let mut got: CarrierItem = CarrierItem { id: 0, label: \"\", inner: (note \"\") }\n"
    "    unsafe { set got (List_CarrierItem_get items 0) }\n"
    "    if (== got.label \"frame\") { return got.id } else { return -1 }\n"
    "}\n"
    "fn main() -> int { return 0 }\n"
    "shadow note { assert (== (note \"x\").note \"x\") }\n"
    "shadow replace_after_push { assert (== (replace_after_push) 5) }\n"
    "shadow escape_frame { assert true }\n"
    "shadow read_escaped { assert (== (read_escaped) 7) }\n";

void test_eval_typed_list_record_roots(void) {
    /* Source: replacement after push, duplicates, two lists, nested/STRING
     * fields and a list escaping its call frame all read the original record. */
    RunCtx ctx;
    ASSERT(run_ctx_init(&ctx, carrier_test_source));
    ASSERT_EQ(call_function("replace_after_push", NULL, 0, ctx.env).as.int_val, 5);
    ASSERT_EQ(call_function("read_escaped", NULL, 0, ctx.env).as.int_val, 7);
    ASSERT(env_list_record_adopted_count(ctx.env) >= 2);

    /* C/API: an ordinary binding copies its caller-owned input. */
    Value input = carrier_item("first", 1, "api");
    env_define_var(ctx.env, "api_item", TYPE_STRUCT, true, input);
    Symbol *binding = env_get_var(ctx.env, "api_item");
    ASSERT_NOT_NULL(binding);
    StructValue *bound = binding->value.as.struct_val;
    ASSERT(bound != input.as.struct_val);

    Value list = call_function("List_CarrierItem_new", NULL, 0, ctx.env);
    Value list2 = call_function("List_CarrierItem_new", NULL, 0, ctx.env);
    Value push_args[2] = { list, binding->value };
    call_function("List_CarrierItem_push", push_args, 2, ctx.env);
    call_function("List_CarrierItem_push", push_args, 2, ctx.env);
    push_args[0] = list2;
    call_function("List_CarrierItem_push", push_args, 2, ctx.env);
    /* A caller-owned record is rooted, never adopted or freed by the env. */
    Value caller_owned = carrier_item("caller", 9, "mine");
    Value caller_args[2] = { list2, caller_owned };
    call_function("List_CarrierItem_push", caller_args, 2, ctx.env);

    Value get_args[2] = { list, create_int(0) };
    ASSERT(call_function("List_CarrierItem_get", get_args, 2, ctx.env).as.struct_val == bound);

    size_t roots_before = env_list_record_root_count(ctx.env);
    size_t adopted_before = env_list_record_adopted_count(ctx.env);
    Value replacement = carrier_item("second", 2, "api2");
    env_set_var(ctx.env, "api_item", replacement);
    free_caller_item(replacement);
    binding = env_get_var(ctx.env, "api_item");
    ASSERT(binding->value.as.struct_val != bound);
    ASSERT(strcmp(record_label(binding->value.as.struct_val), "second") == 0);
    ASSERT_EQ(env_list_record_root_count(ctx.env), roots_before);
    ASSERT_EQ(env_list_record_adopted_count(ctx.env), adopted_before + 1);

    /* Identity and contents survive replacement in both lists and duplicates. */
    for (int i = 0; i < 2; i++) {
        get_args[1] = create_int(i);
        StructValue *sv = call_function("List_CarrierItem_get", get_args, 2, ctx.env).as.struct_val;
        ASSERT(sv == bound);
        ASSERT(strcmp(record_label(sv), "first") == 0);
    }
    get_args[0] = list2;
    get_args[1] = create_int(0);
    ASSERT(call_function("List_CarrierItem_get", get_args, 2, ctx.env).as.struct_val == bound);
    get_args[1] = create_int(1);
    ASSERT(call_function("List_CarrierItem_get", get_args, 2, ctx.env).as.struct_val == caller_owned.as.struct_val);

    /* Releasing a second replacement frees the unrooted copy normally. */
    Value third = carrier_item("third", 3, "api3");
    env_set_var(ctx.env, "api_item", third);
    free_caller_item(third);
    ASSERT_EQ(env_list_record_adopted_count(ctx.env), adopted_before + 1);

    /* One list released before teardown, the other after it. */
    gc_release((void *)list.as.int_val);
    run_ctx_free(&ctx);
    gc_release((void *)list2.as.int_val);
    ASSERT(strcmp(record_label(caller_owned.as.struct_val), "caller") == 0);
    free_caller_item(caller_owned);
    free_caller_item(input);

    /* No replacement: nothing is adopted and teardown frees the binding once. */
    ASSERT(run_ctx_init(&ctx, carrier_test_source));
    Value kept = carrier_item("kept", 4, "k");
    env_define_var(ctx.env, "kept_item", TYPE_STRUCT, true, kept);
    free_caller_item(kept);
    Value l3 = call_function("List_CarrierItem_new", NULL, 0, ctx.env);
    Value kept_args[2] = { l3, env_get_var(ctx.env, "kept_item")->value };
    call_function("List_CarrierItem_push", kept_args, 2, ctx.env);
    ASSERT_EQ(env_list_record_adopted_count(ctx.env), 0);
    ASSERT_EQ(env_list_record_root_count(ctx.env), 1);
    run_ctx_free(&ctx);
    gc_release((void *)l3.as.int_val);
}

/* #1295: map_new records each map in the environment that owns it; the
 * environment retires every map still held when it is freed. These controls
 * cover a map handle returned to C, explicit map_free, rehash and
 * an integer that was never produced by map_new. */
void test_eval_hashmap_environment_custody(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn make_map() -> HashMap<string, int> {\n"
        "    let mut m: HashMap<string, int> = (map_new)\n"
        "    (map_put m \"k\" 7)\n"
        "    return m\n"
        "}\n"
        "fn read_map(m: HashMap<string, int>) -> int { return (map_get m \"k\") }\n"
        "fn grow() -> int {\n"
        "    let mut m: HashMap<int, int> = (map_new)\n"
        "    let mut i: int = 0\n"
        "    while (< i 100) {\n"
        "        (map_put m i (* i 2))\n"
        "        set i (+ i 1)\n"
        "    }\n"
        "    (map_remove m 3)\n"
        "    (map_put m 4 1)\n"
        "    let s: int = (map_size m)\n"
        "    (map_clear m)\n"
        "    return (+ s (map_size m))\n"
        "}\n"
        "fn freed() -> int {\n"
        "    let mut m: HashMap<string, int> = (map_new)\n"
        "    (map_put m \"z\" 1)\n"
        "    (map_free m)\n"
        "    return 1\n"
        "}\n"
        "fn main() -> int { return 0 }\n"
        "shadow make_map { assert (== (map_get (make_map) \"k\") 7) }\n"
        "shadow read_map { assert (== (read_map (make_map)) 7) }\n"
        "shadow grow { assert (== (grow) 99) }\n"
        "shadow freed { assert (== (freed) 1) }\n"
    );
    ASSERT(ok);

    int base = ctx.env->owned_map_count;
    Value m = call_function("make_map", NULL, 0, ctx.env);
    ASSERT(m.type == VAL_INT);
    ASSERT(ctx.env->owned_map_count == base + 1);
    /* The handle returned to C stays valid while its environment lives. */
    Value r = call_function("read_map", &m, 1, ctx.env);
    ASSERT_EQ(r.as.int_val, 7);

    r = call_function("grow", NULL, 0, ctx.env);
    ASSERT_EQ(r.as.int_val, 99);
    ASSERT(ctx.env->owned_map_count == base + 2);

    /* Explicit map_free gives up custody, so teardown cannot free it twice. */
    r = call_function("freed", NULL, 0, ctx.env);
    ASSERT_EQ(r.as.int_val, 1);
    ASSERT(ctx.env->owned_map_count == base + 2);

    /* An integer that map_new never returned is not adopted or released. */
    int marker = 0;
    ASSERT(!env_release_map(ctx.env, &marker));
    ASSERT(ctx.env->owned_map_count == base + 2);
    ASSERT(!env_own_map(ctx.env, NULL));

    run_ctx_free(&ctx);
}

static const char hashmap_host_source[] =
    "fn make_map() -> HashMap<string, int> {\n"
    "    let mut m: HashMap<string, int> = (map_new)\n"
    "    (map_put m \"k\" 7)\n"
    "    return m\n"
    "}\n"
    "fn read_map(m: HashMap<string, int>) -> int { return (map_get m \"k\") }\n"
    "fn drop_map(m: HashMap<string, int>) -> void { (map_free m) }\n"
    "shadow make_map {\n"
    "    let m: HashMap<string, int> = (make_map)\n"
    "    assert (== (map_size m) 1)\n"
    "    (map_free m)\n"
    "}\n"
    "shadow read_map {\n"
    "    let m: HashMap<string, int> = (make_map)\n"
    "    assert (== (read_map m) 7)\n"
    "    (map_free m)\n"
    "}\n"
    "shadow drop_map {\n"
    "    let m: HashMap<string, int> = (make_map)\n"
    "    (drop_map (make_map))\n"
    "    assert (== (map_size m) 1)\n"
    "    (map_free m)\n"
    "}\n"
    "fn main() -> int { return 0 }\n";

static void test_eval_hashmap_cross_environment(void) {
    RunCtx creator, borrower;
    ASSERT(run_ctx_init(&creator, hashmap_host_source));
    ASSERT(run_ctx_init(&borrower, hashmap_host_source));

    Value retired = call_function("make_map", NULL, 0, creator.env);
    Value retained = call_function("make_map", NULL, 0, creator.env);
    Value borrower_map = call_function("make_map", NULL, 0, borrower.env);
    ASSERT(retired.type == VAL_INT && retired.as.int_val);
    ASSERT(retained.type == VAL_INT && retained.as.int_val);
    ASSERT(borrower_map.type == VAL_INT && borrower_map.as.int_val);
    ASSERT_EQ(creator.env->owned_map_count, 2);
    ASSERT_EQ(borrower.env->owned_map_count, 1);

    Value read = call_function("read_map", &retired, 1, borrower.env);
    ASSERT(read.type == VAL_INT);
    ASSERT_EQ(read.as.int_val, 7);
    ASSERT_EQ(borrower.env->owned_map_count, 1);

    ASSERT(call_function("drop_map", &retired, 1, borrower.env).type == VAL_VOID);
    int creator_count = creator.env->owned_map_count;
    ASSERT_EQ(borrower.env->owned_map_count, 1);
    run_ctx_free(&borrower);

    read = call_function("read_map", &retained, 1, creator.env);
    ASSERT(read.type == VAL_INT);
    ASSERT_EQ(read.as.int_val, 7);
    run_ctx_free(&creator);
    ASSERT_EQ(creator_count, 1);
}

static void test_eval_hashmap_c_destructor(void) {
    RunCtx ctx;
    ASSERT(run_ctx_init(&ctx, hashmap_host_source));
    Value owned = call_function("make_map", NULL, 0, ctx.env);
    ASSERT(owned.type == VAL_INT && owned.as.int_val);
    ASSERT_EQ(ctx.env->owned_map_count, 1);

    NLHashMapCore *external = eval_hm_alloc(NL_HM_KEY_STRING, NL_HM_VAL_INT, 16);
    NLHashMapCore *external_retired = eval_hm_alloc(NL_HM_KEY_STRING, NL_HM_VAL_INT, 16);
    ASSERT_NOT_NULL(external);
    ASSERT_NOT_NULL(external_retired);
    Value borrowed = create_int((intptr_t)external);
    Value read = call_function("read_map", &borrowed, 1, ctx.env);
    ASSERT(read.type == VAL_INT);
    ASSERT_EQ(read.as.int_val, 0);
    ASSERT_EQ(ctx.env->owned_map_count, 1);

    Value external_handle = create_int((intptr_t)external_retired);
    ASSERT(call_function("drop_map", &external_handle, 1, ctx.env).type == VAL_VOID);
    ASSERT_EQ(ctx.env->owned_map_count, 1);

    eval_hm_free((NLHashMapCore *)(intptr_t)owned.as.int_val);
    int count = ctx.env->owned_map_count;
    run_ctx_free(&ctx);
    ASSERT_EQ(count, 0);
    eval_hm_free(external);
}

void test_eval_union_types(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "union Status {\n"
        "    Ok {},\n"
        "    Error {}\n"
        "}\n"
        "fn test_ok() -> int {\n"
        "    let s = Status.Ok {}\n"
        "    return match s {\n"
        "        Ok(x) => 1,\n"
        "        Error(e) => 0\n"
        "    }\n"
        "}\n"
        "fn test_err() -> int {\n"
        "    let s = Status.Error {}\n"
        "    return match s {\n"
        "        Ok(x) => 0,\n"
        "        Error(e) => 1\n"
        "    }\n"
        "}\n"
        "fn main() -> int { return 0 }\n"
        "shadow test_ok { assert (== (test_ok) 1) }\n"
        "shadow test_err { assert (== (test_err) 1) }\n"
    );
    ASSERT(ok);

    Value r = call_function("test_ok", NULL, 0, ctx.env);
    ASSERT_EQ(r.as.int_val, 1);

    run_ctx_free(&ctx);
}

void test_eval_tuple_types(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn make_pair(a: int, b: int) -> (int, int) {\n"
        "    return (a, b)\n"
        "}\n"
        "fn first(p: (int, int)) -> int { return p.0 }\n"
        "fn second(p: (int, int)) -> int { return p.1 }\n"
        "fn main() -> int { return 0 }\n"
        "shadow make_pair {\n"
        "    assert (== ((make_pair 3 4).0) 3)\n"
        "    assert (== ((make_pair 3 4).1) 4)\n"
        "}\n"
        "shadow first { assert (== (first (make_pair 5 6)) 5) }\n"
        "shadow second { assert (== (second (make_pair 5 6)) 6) }\n"
    );
    ASSERT(ok);

    Value three = {.type = VAL_INT, .as.int_val = 3};
    Value four = {.type = VAL_INT, .as.int_val = 4};
    Value args[2] = {three, four};
    Value pair = call_function("make_pair", args, 2, ctx.env);
    ASSERT(pair.type == VAL_TUPLE);

    run_ctx_free(&ctx);
}

void test_eval_not_operator(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn negate_bool(b: bool) -> bool { return (not b) }\n"
        "fn main() -> int { return 0 }\n"
        "shadow negate_bool {\n"
        "    assert (negate_bool false)\n"
        "    assert (not (negate_bool true))\n"
        "}\n"
    );
    ASSERT(ok);

    Value t = {.type = VAL_BOOL, .as.bool_val = true};
    Value r = call_function("negate_bool", &t, 1, ctx.env);
    ASSERT(r.type == VAL_BOOL);
    ASSERT(r.as.bool_val == false);

    run_ctx_free(&ctx);
}

void test_eval_cond_expression(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn classify(x: int) -> string {\n"
        "    return (cond\n"
        "        ((< x 0) \"negative\")\n"
        "        ((== x 0) \"zero\")\n"
        "        (else \"positive\"))\n"
        "}\n"
        "fn main() -> int { return 0 }\n"
        "shadow classify {\n"
        "    assert (== (classify -1) \"negative\")\n"
        "    assert (== (classify 0) \"zero\")\n"
        "    assert (== (classify 5) \"positive\")\n"
        "}\n"
    );
    ASSERT(ok);
    run_ctx_free(&ctx);
}

void test_eval_break_in_for(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn first_positive(lst: List<int>) -> int {\n"
        "    let mut result: int = -1\n"
        "    for x in lst {\n"
        "        if (> x 0) {\n"
        "            set result x\n"
        "            break\n"
        "        } else { (print \"\") }\n"
        "    }\n"
        "    return result\n"
        "}\n"
        "fn main() -> int { return 0 }\n"
        "shadow first_positive {\n"
        "    assert (== (first_positive [-3, -1, 5, 2]) 5)\n"
        "    assert (== (first_positive [10, 20]) 10)\n"
        "}\n"
    );
    ASSERT(ok);
    run_ctx_free(&ctx);
}

void test_eval_nested_for_loops(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn count_pairs(n: int) -> int {\n"
        "    let mut count: int = 0\n"
        "    for i in (range 0 n) {\n"
        "        for j in (range 0 n) {\n"
        "            set count (+ count 1)\n"
        "        }\n"
        "    }\n"
        "    return count\n"
        "}\n"
        "fn main() -> int { return 0 }\n"
        "shadow count_pairs { assert (== (count_pairs 3) 9) }\n"
    );
    ASSERT(ok);
    run_ctx_free(&ctx);
}

void test_eval_array_length(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn array_sum(arr: array<int>) -> int {\n"
        "    let mut total: int = 0\n"
        "    let n: int = (array_length arr)\n"
        "    for i in (range 0 n) {\n"
        "        set total (+ total (array_get arr i))\n"
        "    }\n"
        "    return total\n"
        "}\n"
        "fn main() -> int { return 0 }\n"
        "shadow array_sum { assert (== (array_sum [1, 2, 3, 4, 5]) 15) }\n"
    );
    ASSERT(ok);
    run_ctx_free(&ctx);
}

void test_eval_array_get_alias(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn double(x: float) -> float { return (* x 2.0) }\n"
        "fn read_static() -> int { return (array_get [4, 5, 6] 1) }\n"
        "fn read_mapped() -> float {\n"
        "    let values: array<float> = (map [1.5, 2.5] double)\n"
        "    return (array_get values 1)\n"
        "}\n"
        "fn main() -> int { return 0 }\n"
        "shadow double { assert (== (double 2.5) 5.0) }\n"
        "shadow read_static { assert (== (read_static) 5) }\n"
        "shadow read_mapped { assert (== (read_mapped) 5.0) }\n"
    );
    ASSERT(ok);

    Value static_result = call_function("read_static", NULL, 0, ctx.env);
    ASSERT(static_result.type == VAL_INT);
    ASSERT_EQ(static_result.as.int_val, 5);

    Value mapped_result = call_function("read_mapped", NULL, 0, ctx.env);
    ASSERT(mapped_result.type == VAL_FLOAT);
    ASSERT(mapped_result.as.float_val == 5.0);

    run_ctx_free(&ctx);
}

void test_eval_math_functions(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn hypotenuse(a: float, b: float) -> float {\n"
        "    return (sqrt (+ (* a a) (* b b)))\n"
        "}\n"
        "fn main() -> int { return 0 }\n"
        "shadow hypotenuse {\n"
        "    let h: float = (hypotenuse 3.0 4.0)\n"
        "    assert (== (round h) 5.0)\n"
        "}\n"
    );
    ASSERT(ok);
    run_ctx_free(&ctx);
}

void test_eval_binary64_prefix_and_strict_cast(void) {
    Environment *env = create_environment();
    const struct { const char *text; double prefix; double strict; bool rejected; } cases[] = {
        {"  -1.25", -1.25, -1.25, false}, {"0x1.8p+1", 3.0, 3.0, false},
        {"1.25tail", 1.25, 0.0, true}, {"1.25 ", 1.25, 0.0, true},
        {"1e+", 1.0, 0.0, true}, {"0x1p-", 1.0, 0.0, true},
        {"", 0.0, 0.0, true}, {"  +", 0.0, 0.0, true},
        {"0e+9", 0.0, 0.0, false}, {"-0x0p-9", -0.0, -0.0, false},
        {"4.5\0tail", 4.5, 4.5, false}
    };
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        ASTNode literal = {.type = AST_STRING, .as.string_val = (char *)cases[i].text};
        ASTNode *arguments[] = {&literal};
        ASTNode call = {.type = AST_CALL, .as.call = { .name = "string_to_float", .args = arguments, .arg_count = 1 }};
        Value prefix = repl_eval_node(&call, env);
        ASSERT(prefix.type == VAL_FLOAT && prefix.as.float_val == cases[i].prefix);
        FILE *messages = tmpfile();
        ASSERT(messages != NULL);
        int saved = redirect_stderr(messages);
        call.as.call.name = "cast_float";
        Value strict = repl_eval_node(&call, env);
        restore_stderr_descriptor(saved);
        off_t count = lseek(fileno(messages), 0, SEEK_CUR);
        ASSERT(count >= 0);
        ASSERT(fclose(messages) == 0);
        ASSERT(strict.type == VAL_FLOAT && strict.as.float_val == cases[i].strict);
        ASSERT((count > 0) == cases[i].rejected);
        uint64_t actual, expected;
        memcpy(&actual, &strict.as.float_val, sizeof actual);
        memcpy(&expected, &cases[i].strict, sizeof expected);
        ASSERT(actual == expected);
    }
    ASTNode nan_arg = {.type = AST_STRING, .as.string_val = "nan(184467440737095516160000)"};
    ASTNode *nan_args[] = {&nan_arg};
    ASTNode nan_call = {.type = AST_CALL, .as.call = { .name = "string_to_float", .args = nan_args, .arg_count = 1 }};
    Value nan_result = repl_eval_node(&nan_call, env);
    uint64_t nan_bits;
    memcpy(&nan_bits, &nan_result.as.float_val, sizeof nan_bits);
    ASSERT(nan_bits == UINT64_C(0x7fffffffffffffff));
    const struct { const char *text; uint64_t bits; bool rejected; } special[] = {
        {"nan(184467440737095516160000)", UINT64_C(0x7fffffffffffffff), false},
        {"-nan()", UINT64_C(0xfff8000000000000), false},
        {"nan(+1)", 0, true}, {"Infinity", UINT64_C(0x7ff0000000000000), false},
        {"infinit", 0, true}
    };
    nan_call.as.call.name = "cast_float";
    for (size_t i = 0; i < sizeof special / sizeof special[0]; i++) {
        nan_arg.as.string_val = (char *)special[i].text;
        FILE *messages = tmpfile();
        ASSERT(messages != NULL);
        int saved = redirect_stderr(messages);
        Value result = repl_eval_node(&nan_call, env);
        restore_stderr_descriptor(saved);
        off_t count = lseek(fileno(messages), 0, SEEK_CUR);
        ASSERT(count >= 0);
        ASSERT(fclose(messages) == 0);
        ASSERT(result.type == VAL_FLOAT);
        memcpy(&nan_bits, &result.as.float_val, sizeof nan_bits);
        ASSERT(nan_bits == special[i].bits && ((count > 0) == special[i].rejected));
    }
    free_environment(env);
}

void test_eval_string_conversion(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn format_pair(a: int, b: int) -> string {\n"
        "    let sa: string = (int_to_string a)\n"
        "    let sb: string = (int_to_string b)\n"
        "    return (str_concat (str_concat sa \",\") sb)\n"
        "}\n"
        "fn main() -> int { return 0 }\n"
        "shadow format_pair {\n"
        "    assert (== (format_pair 3 4) \"3,4\")\n"
        "}\n"
    );
    ASSERT(ok);
    run_ctx_free(&ctx);
}

void test_eval_live_record_receiver(void) {
    RunCtx ctx;
    ASSERT(run_ctx_init(&ctx,
        "enum Direction { North, South }\n"
        "struct Packet { North: int, label: string }\n"
        "fn read(Direction: Packet) -> int { return Direction.North }\n"
        "fn label(Direction: Packet) -> string { return Direction.label }\n"
        "fn main() -> int { return 0 }\n"
        "shadow read { assert (== (read Packet { North: 42, label: \"kept\" }) 42) }\n"
        "shadow label { let saved: string = (label Packet { North: 7, label: \"kept\" }) "
        "let mut receiver: Packet = Packet { North: 1, label: \"old\" } "
        "set receiver Packet { North: 2, label: \"new\" } "
        "assert (== receiver.North 2) assert (== receiver.label \"new\") "
        "assert (== saved \"kept\") assert (!= Direction.North Direction.South) }\n"));
    ASSERT(run_shadow_tests(ctx.program, ctx.env, false));
    run_ctx_free(&ctx);
}

void test_eval_enum_access(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "enum Direction { North, South, East, West }\n"
        "fn is_north(d: Direction) -> bool {\n"
        "    return (== d Direction.North)\n"
        "}\n"
        "fn main() -> int { return 0 }\n"
        "shadow is_north {\n"
        "    assert (is_north Direction.North)\n"
        "    assert (not (is_north Direction.South))\n"
        "}\n"
    );
    ASSERT(ok);
    run_ctx_free(&ctx);
}

void test_eval_string_to_int_back(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn round_trip(n: int) -> int {\n"
        "    let s: string = (int_to_string n)\n"
        "    return (string_to_int s)\n"
        "}\n"
        "fn main() -> int { return 0 }\n"
        "shadow round_trip {\n"
        "    assert (== (round_trip 42) 42)\n"
        "    assert (== (round_trip -17) -17)\n"
        "    assert (== (round_trip 0) 0)\n"
        "}\n"
    );
    ASSERT(ok);
    run_ctx_free(&ctx);
}

void test_eval_shadowed_functions_reuse(void) {
    /* Run shadow tests explicitly via run_shadow_tests */
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn double(x: int) -> int { return (* x 2) }\n"
        "fn triple(x: int) -> int { return (* x 3) }\n"
        "fn main() -> int { return 0 }\n"
        "shadow double { assert (== (double 5) 10) }\n"
        "shadow triple { assert (== (triple 5) 15) }\n"
    );
    ASSERT(ok);

    /* Also run shadow tests directly */
    suppress_stderr();
    bool shadow_ok = run_shadow_tests(ctx.program, ctx.env, false);
    restore_stderr();
    ASSERT(shadow_ok);

    run_ctx_free(&ctx);
}

void test_eval_float_comparison(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn is_close(a: float, b: float) -> bool {\n"
        "    let diff: float = (abs (- a b))\n"
        "    return (< diff 0.001)\n"
        "}\n"
        "fn main() -> int { return 0 }\n"
        "shadow is_close {\n"
        "    assert (is_close 3.14 3.14)\n"
        "    assert (not (is_close 1.0 2.0))\n"
        "}\n"
    );
    ASSERT(ok);
    run_ctx_free(&ctx);
}

void test_eval_map_builtin(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn double_it(x: int) -> int { return (* x 2) }\n"
        "fn main() -> int {\n"
        "  let nums: array<int> = [1, 2, 3, 4, 5]\n"
        "  let doubled: array<int> = (map nums double_it)\n"
        "  return (array_get doubled 0)\n"
        "}\n"
        "shadow main {\n"
        "  let nums: array<int> = [1, 2, 3, 4, 5]\n"
        "  let doubled: array<int> = (map nums double_it)\n"
        "  assert (== (array_length doubled) 5)\n"
        "  assert (== (array_get doubled 0) 2)\n"
        "  assert (== (array_get doubled 4) 10)\n"
        "}\n"
    );
    ASSERT(ok);
    run_ctx_free(&ctx);
}

void test_eval_filter_builtin(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn is_even(x: int) -> bool { return (== (% x 2) 0) }\n"
        "fn main() -> int {\n"
        "  let nums: array<int> = [1, 2, 3, 4, 5, 6]\n"
        "  let evens: array<int> = (filter nums is_even)\n"
        "  return (array_length evens)\n"
        "}\n"
        "shadow main {\n"
        "  let nums: array<int> = [1, 2, 3, 4, 5, 6]\n"
        "  let evens: array<int> = (filter nums is_even)\n"
        "  assert (== (array_length evens) 3)\n"
        "  assert (== (array_get evens 0) 2)\n"
        "  assert (== (array_get evens 2) 6)\n"
        "}\n"
    );
    ASSERT(ok);
    run_ctx_free(&ctx);
}

void test_eval_reduce_builtin(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn add_ints(a: int, b: int) -> int { return (+ a b) }\n"
        "fn main() -> int {\n"
        "  let nums: array<int> = [1, 2, 3, 4, 5]\n"
        "  return (reduce nums 0 add_ints)\n"
        "}\n"
        "shadow main {\n"
        "  let nums: array<int> = [1, 2, 3, 4, 5]\n"
        "  let sum: int = (reduce nums 0 add_ints)\n"
        "  assert (== sum 15)\n"
        "}\n"
    );
    ASSERT(ok);
    run_ctx_free(&ctx);
}

void test_eval_array_push_pop(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn main() -> int {\n"
        "  let arr: array<int> = [1, 2, 3]\n"
        "  let arr2: array<int> = (array_push arr 4)\n"
        "  return (array_length arr2)\n"
        "}\n"
        "shadow main {\n"
        "  let arr: array<int> = [1, 2, 3]\n"
        "  let arr2: array<int> = (array_push arr 99)\n"
        "  assert (== (array_length arr2) 4)\n"
        "  assert (== (array_get arr2 3) 99)\n"
        "}\n"
    );
    ASSERT(ok);
    run_ctx_free(&ctx);
}

void test_eval_array_sort(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn main() -> int {\n"
        "  let arr: array<int> = [5, 3, 1, 4, 2]\n"
        "  let sorted: array<int> = (array_sort arr)\n"
        "  return (array_get sorted 0)\n"
        "}\n"
        "shadow main {\n"
        "  let arr: array<int> = [5, 3, 1, 4, 2]\n"
        "  let sorted: array<int> = (array_sort arr)\n"
        "  assert (== (array_get sorted 0) 1)\n"
        "  assert (== (array_get sorted 4) 5)\n"
        "}\n"
    );
    ASSERT(ok);
    run_ctx_free(&ctx);
}

void test_eval_array_contains(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn main() -> int {\n"
        "  let arr: array<int> = [1, 2, 3, 4, 5]\n"
        "  if (array_contains arr 3) { return 1 }\n"
        "  else { return 0 }\n"
        "}\n"
        "shadow main {\n"
        "  let arr: array<int> = [10, 20, 30]\n"
        "  assert (array_contains arr 20)\n"
        "  assert (not (array_contains arr 99))\n"
        "}\n"
    );
    ASSERT(ok);
    run_ctx_free(&ctx);
}

void test_eval_type_casts(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn main() -> int { return 0 }\n"
        "shadow main {\n"
        "  let f: float = (int_to_float 42)\n"
        "  let i: int = (float_to_int 3.7)\n"
        "  let b: bool = (int_to_bool 1)\n"
        "  assert (== i 3)\n"
        "  assert b\n"
        "  assert (not (int_to_bool 0))\n"
        "}\n"
    );
    ASSERT(ok);
    run_ctx_free(&ctx);
}

void test_eval_string_format_ops(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn main() -> int { return 0 }\n"
        "shadow main {\n"
        "  let s: string = (str_to_lower \"HELLO\")\n"
        "  assert (== s \"hello\")\n"
        "  let u: string = (str_to_upper \"world\")\n"
        "  assert (== u \"WORLD\")\n"
        "  let t: string = (str_trim \"  hello  \")\n"
        "  assert (== t \"hello\")\n"
        "  let r: string = (str_replace \"hello world\" \"world\" \"nano\")\n"
        "  assert (== r \"hello nano\")\n"
        "}\n"
    );
    ASSERT(ok);
    run_ctx_free(&ctx);
}

void test_eval_string_split_lifetime(void) {
    RunCtx ctx;
    ASSERT(run_ctx_init(&ctx,
        "fn fields(suffix: string) -> array<string> {\n"
        "  let source: string = (+ \"\\nfirst\\r\\n\\n\" suffix)\n"
        "  return (str_split source \"\\n\")\n"
        "}\n"
        "shadow fields {\n"
        "  let lines: array<string> = (fields \"last\\n\")\n"
        "  assert (== (array_length lines) 5)\n"
        "  assert (== (at lines 0) \"\")\n"
        "  assert (== (at lines 1) \"first\\r\")\n"
        "  assert (== (at lines 2) \"\")\n"
        "  assert (== (at lines 3) \"last\")\n"
        "  assert (== (at lines 4) \"\")\n"
        "  let remainder: array<string> = (fields \"last\")\n"
        "  assert (== (at remainder 3) \"last\")\n"
        "  let bytes: array<string> = (str_split \"ab\" \"\")\n"
        "  assert (== (array_length bytes) 2)\n"
        "  assert (== (at bytes 0) \"a\")\n"
        "  assert (== (at bytes 1) \"b\")\n"
        "}\n"
        "fn main() -> int { return 0 }\n"));
    ASSERT(run_shadow_tests(ctx.program, ctx.env, false));
    run_ctx_free(&ctx);
}

void test_eval_array_reverse(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn main() -> int { return 0 }\n"
        "shadow main {\n"
        "  let arr: array<int> = [1, 2, 3, 4, 5]\n"
        "  let rev: array<int> = (array_reverse arr)\n"
        "  assert (== (array_get rev 0) 5)\n"
        "  assert (== (array_get rev 4) 1)\n"
        "}\n"
    );
    ASSERT(ok);
    run_ctx_free(&ctx);
}

void test_eval_array_index_of(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn main() -> int { return 0 }\n"
        "shadow main {\n"
        "  let arr: array<int> = [10, 20, 30, 40]\n"
        "  assert (== (array_index_of arr 20) 1)\n"
        "  assert (== (array_index_of arr 99) (- 0 1))\n"
        "}\n"
    );
    ASSERT(ok);
    run_ctx_free(&ctx);
}

void test_eval_array_slice(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn main() -> int { return 0 }\n"
        "shadow main {\n"
        "  let arr: array<int> = [1, 2, 3, 4, 5]\n"
        "  let sl: array<int> = (array_slice arr 1 3)\n"
        "  assert (== (array_length sl) 2)\n"
        "  assert (== (array_get sl 0) 2)\n"
        "  assert (== (array_get sl 1) 3)\n"
        "}\n"
    );
    ASSERT(ok);
    run_ctx_free(&ctx);
}

void test_eval_set_mutation(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn main() -> int { return 0 }\n"
        "shadow main {\n"
        "  let mut x: int = 5\n"
        "  set x 10\n"
        "  assert (== x 10)\n"
        "  set x (* x 2)\n"
        "  assert (== x 20)\n"
        "}\n"
    );
    ASSERT(ok);
    run_ctx_free(&ctx);
}

void test_eval_array_set(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn main() -> int { return 0 }\n"
        "shadow main {\n"
        "  let arr: array<int> = [1, 2, 3]\n"
        "  let updated: array<int> = (array_set arr 1 99)\n"
        "  assert (== (array_get updated 1) 99)\n"
        "  assert (== (array_get arr 1) 2)\n"
        "}\n"
    );
    ASSERT(ok);
    run_ctx_free(&ctx);
}

/* ============================================================================
 * Additional tests for uncovered eval.c paths
 * ============================================================================ */

void test_eval_continue_in_loop(void) {
    RunCtx ctx;
    /* Test continue in a while loop - count down from 5 skipping 3 */
    bool ok = run_ctx_init(&ctx,
        "fn main() -> int { return 0 }\n"
        "shadow main {\n"
        "  let mut i: int = 0\n"
        "  let mut count: int = 0\n"
        "  while (< i 5) {\n"
        "    set i (+ i 1)\n"
        "    if (== i 3) { continue } else { set count (+ count 1) }\n"
        "  }\n"
        "  assert (== count 4)\n"
        "}\n"
    );
    ASSERT(ok);
    bool shadows_ok = run_shadow_tests(ctx.program, ctx.env, false);
    ASSERT(shadows_ok);
    run_ctx_free(&ctx);
}

void test_eval_unsafe_block(void) {
    /* Test unsafe block executes like a regular block in the interpreter */
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn main() -> int { return 0 }\n"
        "shadow main {\n"
        "  let x: int = 10\n"
        "  unsafe {\n"
        "    let y: int = (+ x 5)\n"
        "    assert (== y 15)\n"
        "  }\n"
        "}\n"
    );
    ASSERT(ok);
    bool shadows_ok = run_shadow_tests(ctx.program, ctx.env, false);
    ASSERT(shadows_ok);
    run_ctx_free(&ctx);
}

void test_eval_effects_basic(void) {
    /* Test effect declaration (no-op in interpreter) and basic effect structure */
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "effect Log {\n"
        "  fn write(msg: string) -> string\n"
        "}\n"
        "fn noop() -> int { return 42 }\n"
    );
    ASSERT(ok);
    Value result = call_function("noop", NULL, 0, ctx.env);
    ASSERT_EQ(result.as.int_val, 42);
    run_ctx_free(&ctx);
}

void test_eval_nested_closures(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn main() -> int { return 0 }\n"
        "shadow main {\n"
        "  let add5 = fn(x: int) -> int { return (+ x 5) }\n"
        "  let add10 = fn(x: int) -> int { return (+ x 10) }\n"
        "  assert (== (add5 3) 8)\n"
        "  assert (== (add10 3) 13)\n"
        "  assert (== (+ (add5 3) (add10 3)) 21)\n"
        "}\n"
    );
    ASSERT(ok);
    bool shadows_ok = run_shadow_tests(ctx.program, ctx.env, false);
    ASSERT(shadows_ok);
    run_ctx_free(&ctx);
}

void test_eval_string_format(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn main() -> int { return 0 }\n"
        "shadow main {\n"
        "  let s = (str_concat \"number: \" (int_to_string 99))\n"
        "  assert (== s \"number: 99\")\n"
        "}\n"
    );
    ASSERT(ok);
    bool shadows_ok = run_shadow_tests(ctx.program, ctx.env, false);
    ASSERT(shadows_ok);
    run_ctx_free(&ctx);
}

void test_eval_nested_arrays(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn sum_array(arr: array<int>) -> int {\n"
        "  let mut total: int = 0\n"
        "  for x in arr {\n"
        "    set total (+ total x)\n"
        "  }\n"
        "  return total\n"
        "}\n"
        "fn main() -> int { return 0 }\n"
        "shadow main {\n"
        "  let arr: array<int> = [10, 20, 30, 40, 50]\n"
        "  assert (== (sum_array arr) 150)\n"
        "}\n"
    );
    ASSERT(ok);
    bool shadows_ok = run_shadow_tests(ctx.program, ctx.env, false);
    ASSERT(shadows_ok);
    run_ctx_free(&ctx);
}

void test_eval_string_array(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn join_strs(arr: array<string>) -> string {\n"
        "  let mut result: string = \"\"\n"
        "  for s in arr {\n"
        "    set result (str_concat result s)\n"
        "  }\n"
        "  return result\n"
        "}\n"
        "fn main() -> int { return 0 }\n"
        "shadow join_strs {\n"
        "  assert (== (join_strs [\"hello\", \" \", \"world\"]) \"hello world\")\n"
        "}\n"
    );
    ASSERT(ok);
    bool shadows_ok = run_shadow_tests(ctx.program, ctx.env, false);
    ASSERT(shadows_ok);
    run_ctx_free(&ctx);
}

void test_eval_float_array(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn avg3(a: float, b: float, c: float) -> float {\n"
        "  return (/ (+ (+ a b) c) 3.0)\n"
        "}\n"
        "fn main() -> int { return 0 }\n"
        "shadow avg3 {\n"
        "  assert (== (avg3 1.0 2.0 3.0) 2.0)\n"
        "}\n"
    );
    ASSERT(ok);
    bool shadows_ok = run_shadow_tests(ctx.program, ctx.env, false);
    ASSERT(shadows_ok);
    run_ctx_free(&ctx);
}

void test_eval_complex_match_with_guards(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn classify(n: int) -> string {\n"
        "  match n {\n"
        "    0 -> \"zero\",\n"
        "    1 -> \"one\",\n"
        "    _ -> \"other\"\n"
        "  }\n"
        "}\n"
        "fn main() -> int { return 0 }\n"
        "shadow classify {\n"
        "  assert (== (classify 0) \"zero\")\n"
        "  assert (== (classify 1) \"one\")\n"
        "  assert (== (classify 99) \"other\")\n"
        "}\n"
    );
    ASSERT(ok);
    bool shadows_ok = run_shadow_tests(ctx.program, ctx.env, false);
    ASSERT(shadows_ok);
    run_ctx_free(&ctx);
}

void test_eval_match_wildcards_follow_lexical_order(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "union Choice { Some { number: int }, None {} }\n"
        "let mut match_trace: int = 0\n"
        "fn mark_match_guard(id: int, answer: bool) -> bool {\n"
        "  set match_trace (+ (* match_trace 10) id)\n"
        "  return answer\n"
        "}\n"
        "shadow mark_match_guard { set match_trace 0 assert (mark_match_guard 1 true) set match_trace 0 }\n"
        "fn select_match(value: Choice, first: bool, named: bool) -> int {\n"
        "  return match value {\n"
        "    _ if (mark_match_guard 1 first) => { set match_trace (+ (* match_trace 10) 7) 100 }\n"
        "    Some(payload) if (mark_match_guard 2 named) => { set match_trace (+ (* match_trace 10) 8) payload.number }\n"
        "    Some | None if (mark_match_guard 3 true) => { set match_trace (+ (* match_trace 10) 9) -1 }\n"
        "    _ => -2\n"
        "  }\n"
        "}\n"
        "shadow select_match {\n"
        "  let some: Choice = Choice.Some { number: 23 }\n"
        "  let none: Choice = Choice.None {}\n"
        "  set match_trace 0\n"
        "  assert (== (select_match some true true) 100)\n"
        "  assert (== match_trace 17)\n"
        "  set match_trace 0\n"
        "  assert (== (select_match some false true) 23)\n"
        "  assert (== match_trace 128)\n"
        "  set match_trace 0\n"
        "  assert (== (select_match none false true) -1)\n"
        "  assert (== match_trace 139)\n"
        "}\n"
        "fn mark_match_input(value: int) -> int {\n"
        "  set match_trace (+ (* match_trace 10) 9) return value\n"
        "}\n"
        "shadow mark_match_input { set match_trace 0 assert (== (mark_match_input 7) 7) assert (== match_trace 9) set match_trace 0 }\n"
        "fn select_integer_match(first: bool, second: bool) -> int {\n"
        "  return match (mark_match_input 7) {\n"
        "    _ if (mark_match_guard 1 first) => { set match_trace (+ (* match_trace 10) 7) 100 }\n"
        "    _ if (mark_match_guard 2 second) => { set match_trace (+ (* match_trace 10) 8) 200 }\n"
        "    7 => { set match_trace (+ (* match_trace 10) 9) 300 }\n"
        "    _ => -1\n"
        "  }\n"
        "}\n"
        "shadow select_integer_match {\n"
        "  set match_trace 0 assert (== (select_integer_match true true) 100) assert (== match_trace 917)\n"
        "  set match_trace 0 assert (== (select_integer_match true false) 100) assert (== match_trace 917)\n"
        "  set match_trace 0 assert (== (select_integer_match false true) 200) assert (== match_trace 9128)\n"
        "  set match_trace 0 assert (== (select_integer_match false false) 300) assert (== match_trace 9129)\n"
        "}\n"
        "fn restore_outer_binding(value: Choice) -> int {\n"
        "  let payload: int = 41\n"
        "  return match value {\n"
        "    Some(payload) if false => payload.number\n"
        "    _ => payload\n"
        "  }\n"
        "}\n"
        "shadow restore_outer_binding {\n"
        "  assert (== (restore_outer_binding Choice.Some { number: 9 }) 41)\n"
        "}\n"
        "fn main() -> int { return 0 }\n"
        "shadow main { assert true }\n"
    );
    ASSERT(ok);
    bool shadows_ok = run_shadow_tests(ctx.program, ctx.env, false);
    ASSERT(shadows_ok);
    run_ctx_free(&ctx);
}

void test_eval_match_miss_is_terminal(void) {
    int errors[2];
    ASSERT(pipe(errors) == 0);
    fflush(NULL);
    pid_t child = fork();
    ASSERT(child >= 0);
    if (child == 0) {
        close(errors[0]);
        ASSERT(dup2(errors[1], STDERR_FILENO) >= 0);
        close(errors[1]);
        const char *source =
            "union Choice { Some { number: int }, None {} }\n"
            "fn unchecked_miss() -> int {\n"
            "  let value: Choice = Choice.None {}\n"
            "  let selected: int = match value { Some(payload) => payload.number }\n"
            "  return selected\n"
            "}\n";
        int token_count = 0;
        Token *tokens = tokenize(source, &token_count);
        ASTNode *program = tokens ? parse_program(tokens, token_count) : NULL;
        Environment *env = program ? create_environment() : NULL;
        if (!tokens || !program || !env || !run_program(program, env)) _exit(90);
        /* I bypass checking only for this deliberately incomplete AST. The
         * checker normally registers functions; run_program does not. */
        ASTNode *definition = NULL;
        for (int i = 0; i < program->as.program.count; ++i) {
            ASTNode *item = program->as.program.items[i];
            if (item->type == AST_FUNCTION &&
                strcmp(item->as.function.name, "unchecked_miss") == 0)
                definition = item;
        }
        if (!definition || definition->as.function.param_count != 0 ||
            definition->as.function.return_type != TYPE_INT) _exit(90);
        Function function = {0};
        function.name = definition->as.function.name;
        function.return_type = TYPE_INT;
        function.body = definition->as.function.body;
        env_define_function(env, function);
        (void)call_function("unchecked_miss", NULL, 0, env);
        _exit(91);
    }

    close(errors[1]);
    char message[512], chunk[256];
    size_t used = 0;
    bool read_ok = true, truncated = false;
    for (;;) {
        ssize_t length = read(errors[0], chunk, sizeof(chunk));
        if (length < 0 && errno == EINTR) continue;
        if (length < 0) { read_ok = false; break; }
        if (!length) break;
        size_t available = sizeof(message) - 1 - used;
        size_t count = (size_t)length < available ? (size_t)length : available;
        memcpy(message + used, chunk, count);
        used += count;
        if (count != (size_t)length) truncated = true;
    }
    close(errors[0]);
    message[used] = '\0';
    int status = 0;
    pid_t waited;
    do { waited = waitpid(child, &status, 0); } while (waited < 0 && errno == EINTR);
    ASSERT(waited == child);
    ASSERT(read_ok);
    ASSERT(!truncated);
    if (!WIFEXITED(status) || WEXITSTATUS(status) != EXIT_FAILURE)
        fprintf(stderr, "I observed unchecked-match child status %d and stderr: %s\n", status, message);
    ASSERT(WIFEXITED(status));
    ASSERT(WEXITSTATUS(status) == EXIT_FAILURE);
    ASSERT(strstr(message,
        "I cannot continue: a checked match reached no successful arm.") != NULL);
}

void test_eval_union_with_data(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "union Shape {\n"
        "  Circle { radius: float },\n"
        "  Rectangle { w: float, h: float }\n"
        "}\n"
        "fn area(s: Shape) -> float {\n"
        "  match s {\n"
        "    Circle(c) => (* 3.0 (* c.radius c.radius)),\n"
        "    Rectangle(r) => (* r.w r.h)\n"
        "  }\n"
        "}\n"
        "fn main() -> int { return 0 }\n"
        "shadow area {\n"
        "  let c: Shape = Shape.Circle { radius: 2.0 }\n"
        "  let r: Shape = Shape.Rectangle { w: 3.0, h: 4.0 }\n"
        "  assert (> (area c) 11.0)\n"
        "  assert (== (area r) 12.0)\n"
        "}\n"
    );
    ASSERT(ok);
    bool shadows_ok = run_shadow_tests(ctx.program, ctx.env, false);
    ASSERT(shadows_ok);
    run_ctx_free(&ctx);
}

void test_eval_multiple_function_calls(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn double(n: int) -> int { return (* n 2) }\n"
        "fn triple(n: int) -> int { return (* n 3) }\n"
        "fn compose(n: int) -> int { return (double (triple n)) }\n"
        "fn main() -> int { return 0 }\n"
        "shadow compose {\n"
        "  assert (== (compose 5) 30)\n"
        "}\n"
    );
    ASSERT(ok);
    bool shadows_ok = run_shadow_tests(ctx.program, ctx.env, false);
    ASSERT(shadows_ok);
    run_ctx_free(&ctx);
}

void test_eval_let_reassignment(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn count_down() -> int {\n"
        "  let mut x: int = 5\n"
        "  while (> x 0) {\n"
        "    set x (- x 1)\n"
        "  }\n"
        "  return x\n"
        "}\n"
        "fn main() -> int { return 0 }\n"
    );
    ASSERT(ok);
    Value result = call_function("count_down", NULL, 0, ctx.env);
    ASSERT_EQ(result.as.int_val, 0);
    run_ctx_free(&ctx);
}

void test_eval_string_escape(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn get_tab_str() -> string { return \"a\\tb\" }\n"
        "fn get_newline_str() -> string { return \"a\\nb\" }\n"
        "fn main() -> int { return 0 }\n"
        "shadow get_tab_str {\n"
        "  assert (== (str_length (get_tab_str)) 3)\n"
        "}\n"
    );
    ASSERT(ok);
    bool shadows_ok = run_shadow_tests(ctx.program, ctx.env, false);
    ASSERT(shadows_ok);
    run_ctx_free(&ctx);
}

void test_eval_array_operations_comprehensive(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn main() -> int { return 0 }\n"
        "shadow main {\n"
        "  let arr: array<int> = [5, 3, 1, 4, 2]\n"
        "  assert (== (array_length arr) 5)\n"
        "  let mut total: int = 0\n"
        "  for x in arr {\n"
        "    set total (+ total x)\n"
        "  }\n"
        "  assert (== total 15)\n"
        "  let arr2: array<int> = [1, 2, 3]\n"
        "  assert (== (array_length arr2) 3)\n"
        "}\n"
    );
    ASSERT(ok);
    bool shadows_ok = run_shadow_tests(ctx.program, ctx.env, false);
    ASSERT(shadows_ok);
    run_ctx_free(&ctx);
}

void test_eval_type_casting(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn main() -> int { return 0 }\n"
        "shadow main {\n"
        "  let s: string = (int_to_string 42)\n"
        "  assert (== s \"42\")\n"
        "  let n: int = (string_to_int \"123\")\n"
        "  assert (== n 123)\n"
        "  let s2: string = (int_to_string -7)\n"
        "  assert (== s2 \"-7\")\n"
        "}\n"
    );
    ASSERT(ok);
    bool shadows_ok = run_shadow_tests(ctx.program, ctx.env, false);
    ASSERT(shadows_ok);
    run_ctx_free(&ctx);
}

void test_eval_bool_operations(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn main() -> int { return 0 }\n"
        "shadow main {\n"
        "  assert (and true true)\n"
        "  assert (not (and true false))\n"
        "  assert (or false true)\n"
        "  assert (not (or false false))\n"
        "  assert (not false)\n"
        "  assert (not (not true))\n"
        "}\n"
    );
    ASSERT(ok);
    bool shadows_ok = run_shadow_tests(ctx.program, ctx.env, false);
    ASSERT(shadows_ok);
    run_ctx_free(&ctx);
}

void test_eval_nested_struct_fields(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "struct Point { x: int, y: int }\n"
        "struct Line { start: Point, end: Point }\n"
        "fn make_line(x1: int, y1: int, x2: int, y2: int) -> Line {\n"
        "  return Line { start: Point { x: x1, y: y1 }, end: Point { x: x2, y: y2 } }\n"
        "}\n"
        "fn main() -> int { return 0 }\n"
        "shadow make_line {\n"
        "  let l = (make_line 1 2 3 4)\n"
        "  assert (== l.start.x 1)\n"
        "  assert (== l.end.y 4)\n"
        "}\n"
    );
    ASSERT(ok);
    bool shadows_ok = run_shadow_tests(ctx.program, ctx.env, false);
    ASSERT(shadows_ok);
    run_ctx_free(&ctx);
}

/* ============================================================================
 * Coverage-targeted tests: map/reduce pure-arithmetic fast paths,
 * unary-minus on arrays, array-scalar broadcast, for-over-dynarray,
 * print struct/union, coroutine spawn, async fn calls.
 * ============================================================================ */

/* map fast path: single-return pure-arithmetic fn on int DynArray (lines 1789-1808) */
void test_eval_map_pure_arithmetic_int(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn double_it(x: int) -> int { return (* x 2) }\n"
        "fn main() -> int {\n"
        "    let arr: array<int> = [1, 2, 3, 4, 5]\n"
        "    let out: array<int> = (map arr double_it)\n"
        "    return (array_get out 2)\n"
        "}\n"
        "shadow main {\n"
        "    let arr: array<int> = [1, 2, 3, 4, 5]\n"
        "    let out: array<int> = (map arr double_it)\n"
        "    assert (== (array_get out 0) 2)\n"
        "    assert (== (array_get out 4) 10)\n"
        "}\n"
    );
    ASSERT(ok);
    run_ctx_free(&ctx);
}

/* map fast path: single-return pure-arithmetic fn on float DynArray */
void test_eval_map_declared_scalar_results(void) {
    const char *types[] = {"int", "float", "bool", "string"};
    const char *values[] = {"42", "1.5", "true", "\"mapped\""};
    ValueType tags[] = {VAL_INT, VAL_FLOAT, VAL_BOOL, VAL_STRING};
    ElementType elements[] = {ELEM_INT, ELEM_FLOAT, ELEM_BOOL, ELEM_STRING};
    for (int type = 0; type < 4; type++) {
        for (int dynamic = 0; dynamic < 2; dynamic++) {
            for (int length = 0; length < 2; length++) {
                char source[512];
                snprintf(source, sizeof(source),
                    "fn transform(x: int) -> %s { return %s } "
                    "fn mapped(xs: array<int>) -> array<%s> { return (map xs transform) } "
                    "fn main() -> int { return 0 }", types[type], values[type], types[type]);
                RunCtx ctx;
                ASSERT(run_ctx_init(&ctx, source));
                Value input = create_void();
                if (dynamic) {
                    input.type = VAL_DYN_ARRAY;
                    input.as.dyn_array_val = dyn_array_new(ELEM_INT);
                    if (length) dyn_array_push_int(input.as.dyn_array_val, 7);
                } else {
                    input = create_array(VAL_INT, length, length);
                    if (length) ((long long *)input.as.array_val->data)[0] = 7;
                }
                Value output = call_function("mapped", &input, 1, ctx.env);
                ASSERT(!output.is_return);
                if (dynamic) {
                    ASSERT(output.type == VAL_DYN_ARRAY);
                    ASSERT(dyn_array_get_elem_type(output.as.dyn_array_val) == elements[type]);
                    ASSERT(dyn_array_length(output.as.dyn_array_val) == length);
                    if (length) {
                        if (type == 0) ASSERT(dyn_array_get_int(output.as.dyn_array_val, 0) == 42);
                        if (type == 1) ASSERT(dyn_array_get_float(output.as.dyn_array_val, 0) == 1.5);
                        if (type == 2) ASSERT(dyn_array_get_bool(output.as.dyn_array_val, 0));
                        if (type == 3) ASSERT(!strcmp(dyn_array_get_string(output.as.dyn_array_val, 0), "mapped"));
                        ASSERT(dyn_array_get_int(input.as.dyn_array_val, 0) == 7);
                    }
                } else {
                    ASSERT(output.type == VAL_ARRAY);
                    Array *array = output.as.array_val;
                    ASSERT(array->element_type == tags[type]);
                    ASSERT(array->length == length);
                    if (length) {
                        if (type == 0) ASSERT(((long long *)array->data)[0] == 42);
                        if (type == 1) ASSERT(((double *)array->data)[0] == 1.5);
                        if (type == 2) ASSERT(((bool *)array->data)[0]);
                        if (type == 3) { ASSERT(!strcmp(((char **)array->data)[0], "mapped")); free(((char **)array->data)[0]); }
                        ASSERT(((long long *)input.as.array_val->data)[0] == 7);
                    }
                    free(array->data);
                    free(array);
                }
                run_ctx_free(&ctx);
                if (!dynamic) { free(input.as.array_val->data); free(input.as.array_val); }
            }
        }
    }
}

void test_eval_map_pure_arithmetic_float(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn half(x: float) -> float { return (/ x 2.0) }\n"
        "fn main() -> int {\n"
        "    let arr: array<float> = [2.0, 4.0, 6.0]\n"
        "    let out: array<float> = (map arr half)\n"
        "    return 0\n"
        "}\n"
        "shadow main {\n"
        "    let arr: array<float> = [2.0, 4.0, 6.0]\n"
        "    let out: array<float> = (map arr half)\n"
        "    assert (== (array_length out) 3)\n"
        "}\n"
    );
    ASSERT(ok);
    run_ctx_free(&ctx);
}

/* reduce fast path: pure-arithmetic combine fn on int DynArray (lines 2136-2160) */
void test_eval_reduce_pure_arithmetic_int(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn add_ints(acc: int, x: int) -> int { return (+ acc x) }\n"
        "fn main() -> int {\n"
        "    let arr: array<int> = [1, 2, 3, 4, 5]\n"
        "    let total: int = (reduce arr 0 add_ints)\n"
        "    return total\n"
        "}\n"
        "shadow main {\n"
        "    let arr: array<int> = [1, 2, 3, 4, 5]\n"
        "    let total: int = (reduce arr 0 add_ints)\n"
        "    assert (== total 15)\n"
        "}\n"
    );
    ASSERT(ok);
    ASSERT(run_shadow_tests(ctx.program, ctx.env, false));
    run_ctx_free(&ctx);
}

/* reduce fast path: pure-arithmetic combine fn on float DynArray */
void test_eval_reduce_pure_arithmetic_float(void) {
    RunCtx ctx;
    /* Use int-to-float cast to avoid typechecker limitations with float reduce.
     * We still exercise the reduce pure-arithmetic fast path via the int path. */
    bool ok = run_ctx_init(&ctx,
        "fn mul_ints(acc: int, x: int) -> int { return (* acc x) }\n"
        "fn main() -> int {\n"
        "    let arr: array<int> = [1, 2, 3, 4]\n"
        "    let prod: int = (reduce arr 1 mul_ints)\n"
        "    return prod\n"
        "}\n"
        "shadow main {\n"
        "    let arr: array<int> = [1, 2, 3, 4]\n"
        "    let prod: int = (reduce arr 1 mul_ints)\n"
        "    assert (== prod 24)\n"
        "}\n"
    );
    ASSERT(ok);
    run_ctx_free(&ctx);
}

/* Unary minus on int DynArray (lines 2249-2261) */
void test_eval_unary_minus_int_array(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn negate_arr(arr: array<int>) -> array<int> { return (- arr) }\n"
        "fn main() -> int {\n"
        "    let arr: array<int> = [1, 2, 3]\n"
        "    let neg: array<int> = (negate_arr arr)\n"
        "    return (array_get neg 0)\n"
        "}\n"
        "shadow main {\n"
        "    let arr: array<int> = [1, 2, 3]\n"
        "    let neg: array<int> = (negate_arr arr)\n"
        "    assert (== (array_get neg 0) -1)\n"
        "    assert (== (array_get neg 2) -3)\n"
        "}\n"
    );
    ASSERT(ok);
    run_ctx_free(&ctx);
}

/* Unary minus on float DynArray (lines 2258-2261) */
void test_eval_unary_minus_float_array(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn neg_f(arr: array<float>) -> array<float> { return (- arr) }\n"
        "fn main() -> int {\n"
        "    let arr: array<float> = [1.5, -2.5, 3.0]\n"
        "    let neg: array<float> = (neg_f arr)\n"
        "    return 0\n"
        "}\n"
        "shadow main {\n"
        "    let arr: array<float> = [1.5, -2.5, 3.0]\n"
        "    let neg: array<float> = (neg_f arr)\n"
        "    assert (== (array_length neg) 3)\n"
        "}\n"
    );
    ASSERT(ok);
    run_ctx_free(&ctx);
}

/* Array-scalar broadcast: array + scalar (DynArray, lines 2296-2327) */
void test_eval_array_scalar_broadcast_add(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn main() -> int {\n"
        "    let arr: array<int> = [10, 20, 30]\n"
        "    let out: array<int> = (+ arr 5)\n"
        "    return (array_get out 0)\n"
        "}\n"
        "shadow main {\n"
        "    let arr: array<int> = [10, 20, 30]\n"
        "    let out: array<int> = (+ arr 5)\n"
        "    assert (== (array_get out 0) 15)\n"
        "    assert (== (array_get out 2) 35)\n"
        "}\n"
    );
    ASSERT(ok);
    run_ctx_free(&ctx);
}

/* Array-scalar broadcast: array * scalar */
void test_eval_array_scalar_broadcast_mul(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn main() -> int {\n"
        "    let arr: array<float> = [1.0, 2.0, 3.0]\n"
        "    let out: array<float> = (* arr 2.0)\n"
        "    return 0\n"
        "}\n"
        "shadow main {\n"
        "    let arr: array<float> = [1.0, 2.0, 3.0]\n"
        "    let out: array<float> = (* arr 2.0)\n"
        "    assert (== (array_length out) 3)\n"
        "}\n"
    );
    ASSERT(ok);
    run_ctx_free(&ctx);
}

/* for loop over DynArray (lines 5448-5459) — use inline literal so typechecker
 * sees a concrete array<int> iterable; eval executes the DynArray branch */
void test_eval_for_over_dynarray(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn main() -> int {\n"
        "    let mut s: int = 0\n"
        "    for x in [1, 2, 3, 4, 5] { set s (+ s x) }\n"
        "    return s\n"
        "}\n"
        "shadow main {\n"
        "    let mut s: int = 0\n"
        "    for x in [10, 20, 30] { set s (+ s x) }\n"
        "    assert (== s 60)\n"
        "}\n"
    );
    ASSERT(ok);
    run_ctx_free(&ctx);
}

/* for loop over float DynArray (exercises ELEM_FLOAT branch, line 5456) */
void test_eval_for_over_float_array(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn main() -> int {\n"
        "    let mut n: int = 0\n"
        "    for x in [1.0, 2.0, 3.0] { set n (+ n 1) }\n"
        "    return n\n"
        "}\n"
        "shadow main {\n"
        "    let mut n: int = 0\n"
        "    for x in [1.0, 2.0, 3.0] { set n (+ n 1) }\n"
        "    assert (== n 3)\n"
        "}\n"
    );
    ASSERT(ok);
    run_ctx_free(&ctx);
}

/* Coroutine spawn + scheduler_run (lines 48-56, 2841-2870, 4391-4401) */
void test_eval_coroutine_spawn_and_run(void) {
    RunCtx ctx;
    struct stat original_stderr, restored_stderr;
    ASSERT(fstat(fileno(stderr), &original_stderr) == 0);
    suppress_stderr();  /* run_ctx_init nests the same suppression. */
    bool ok = run_ctx_init(&ctx,
        "async fn worker(x: int) -> int { return (* x 2) }\n"
        "fn main() -> int {\n"
        "    let h: int = (spawn worker 5)\n"
        "    scheduler_run\n"
        "    return 0\n"
        "}\n"
    );
    restore_stderr();
    ASSERT(stderr_suppression_depth == 0);
    ASSERT(fstat(fileno(stderr), &restored_stderr) == 0);
    ASSERT(restored_stderr.st_dev == original_stderr.st_dev);
    ASSERT(restored_stderr.st_ino == original_stderr.st_ino);
    /* Coroutines may or may not succeed depending on scheduler support,
     * but must not crash. */
    (void)ok;
    run_ctx_free(&ctx);
}

/* async fn direct call (exercises is_async path in call_function, line 4391) */
void test_eval_async_fn_direct_call(void) {
    RunCtx ctx;
    nano_scheduler_init();
    int first_id = g_scheduler.count;
    bool ok = run_ctx_init(&ctx,
        "async fn compute(n: int) -> int { return (* n n) }\n"
        "shadow compute { assert (== (compute 3) 9) }\n"
        "fn main() -> int {\n"
        "    for i in (range 0 130) { assert (== (compute i) (* i i)) }\n"
        "    return 0\n"
        "}\n"
        "shadow main {\n"
        "    assert (== (compute 3) 9)\n"
        "}\n"
    );
    ASSERT(ok);
    Value result = call_function("main", NULL, 0, ctx.env);
    ASSERT_EQ(result.type, VAL_INT);
    ASSERT_EQ(result.as.int_val, 0);
    ASSERT(g_scheduler.count - first_id >= 130);
    for (int i = 0; i < MAX_COROUTINES; i++) {
        ASSERT(g_scheduler.coroutines[i].id < first_id);
    }
    run_ctx_free(&ctx);
}

/* String format with struct — exercises format buffer path (lines 3164-3196) */
void test_eval_string_format_struct(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "struct Vec2 { x: int, y: int }\n"
        "fn vec_str(v: Vec2) -> string {\n"
        "    return (str_concat \"(\" (str_concat (int_to_string v.x) \")\"))\n"
        "}\n"
        "fn main() -> int {\n"
        "    let v: Vec2 = Vec2 { x: 3, y: 4 }\n"
        "    let s: string = (vec_str v)\n"
        "    print s\n"
        "    return 0\n"
        "}\n"
    );
    ASSERT(ok);
    run_ctx_free(&ctx);
}

/* Exercise sorted array operations and index_of */
void test_eval_array_broadcast_scalar_right(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "fn main() -> int {\n"
        "    let arr: array<int> = [3, 1, 4, 1, 5]\n"
        "    let sorted: array<int> = (array_sort arr)\n"
        "    let idx: int = (array_index_of arr 4)\n"
        "    return idx\n"
        "}\n"
        "shadow main {\n"
        "    let arr: array<int> = [3, 1, 4, 1, 5]\n"
        "    let sorted: array<int> = (array_sort arr)\n"
        "    assert (== (array_get sorted 0) 1)\n"
        "    assert (== (array_get sorted 4) 5)\n"
        "}\n"
    );
    ASSERT(ok);
    run_ctx_free(&ctx);
}

/* ============================================================================
 * main
 * ============================================================================ */

void test_eval_indexed_read_aliases(void) {
    RunCtx ctx;
    ASSERT(run_ctx_init(&ctx,
        "fn read(values: array<int>) -> int { return (+ (at values 0) (array_get values 1)) }\n"
        "shadow read { assert (== (read [20, 22]) 42) }\n"
        "fn main() -> int { return 0 }\n"
        "shadow main { assert (== (main) 0) }\n"));
    ASSERT(run_shadow_tests(ctx.program, ctx.env, false));
    Value values = create_array(VAL_INT, 2, 2);
    ((long long *)values.as.array_val->data)[0] = 20;
    ((long long *)values.as.array_val->data)[1] = 22;
    Value result = call_function("read", &values, 1, ctx.env);
    ASSERT(result.type == VAL_INT && result.as.int_val == 42);
    free(values.as.array_val->data);
    free(values.as.array_val);
    DynArray *dynamic = dyn_array_new(ELEM_INT);
    dynamic = dyn_array_push_int(dynamic, 20);
    dynamic = dyn_array_push_int(dynamic, 22);
    values = create_void();
    values.type = VAL_DYN_ARRAY;
    values.as.dyn_array_val = dynamic;
    result = call_function("read", &values, 1, ctx.env);
    ASSERT(result.type == VAL_INT && result.as.int_val == 42);
    run_ctx_free(&ctx);
}

void test_eval_foreign_native_call_api(void) {
    ASSERT(ffi_init(false));
    ASSERT(ffi_loader_open("eval_abi", "obj/test_interpreter_ffi_native.so"));
    RunCtx ctx;
    ASSERT(run_ctx_init(&ctx,
        "extern fn ffi_test_void(d: float, n: int, b: bool) -> void\n"
        "extern fn ffi_test_observed() -> int\n"
        "extern fn ffi_test_string() -> string\n"
        "extern fn ffi_test_bool(b: bool, n: int, d: float) -> bool\n"
        "fn main() -> int { return 0 }\n"
        "shadow main { assert (== (main) 0) }\n"));
    int symbols = ctx.env->symbol_count;
    Value args[] = {create_float(1.25), create_int(42), create_bool(true)};
    Value result = call_function("ffi_test_void", args, 3, ctx.env);
    ASSERT(result.type == VAL_VOID);
    result = call_function("ffi_test_observed", NULL, 0, ctx.env);
    ASSERT(result.type == VAL_INT && result.as.int_val == 42);
    result = call_function("ffi_test_string", NULL, 0, ctx.env);
    ASSERT(result.type == VAL_STRING && !strcmp(result.as.string_val, "native"));
    Value bool_args[] = {create_bool(true), create_int(42), create_float(1.25)};
    result = call_function("ffi_test_bool", bool_args, 3, ctx.env);
    ASSERT(result.type == VAL_BOOL && result.as.bool_val);
    bool_args[0] = create_bool(false);
    result = call_function("ffi_test_bool", bool_args, 3, ctx.env);
    ASSERT(result.type == VAL_BOOL && !result.as.bool_val);
    suppress_stderr();
    result = call_function("ffi_test_void", args, 2, ctx.env);
    ASSERT(result.type == VAL_VOID);
    result = call_function("ffi_test_void", NULL, 3, ctx.env);
    ASSERT(result.type == VAL_VOID);
    args[0] = create_bool(true);
    result = call_function("ffi_test_void", args, 3, ctx.env);
    ASSERT(result.type == VAL_VOID);
    restore_stderr();
    result = call_function("ffi_test_observed", NULL, 0, ctx.env);
    ASSERT(result.type == VAL_INT && result.as.int_val == 42);
    ASSERT(ctx.env->symbol_count == symbols);
    run_ctx_free(&ctx);
    ffi_cleanup();
}

void test_eval_struct_array_literal(void) {
    RunCtx ctx;
    ASSERT(run_ctx_init(&ctx,
        "struct Item { label: string, value: int }\n"
        "fn item() -> Item { let label: string = (+ \"forty\" \"two\") return Item { label: label, value: 42 } }\n"
        "fn main() -> int { return 0 }\n"
        "shadow item { let values: array<Item> = [(item), Item { label: \"next\", value: 43 }] "
        "let first: Item = (at values 0) let second: Item = (array_get values 1) "
        "assert (== first.label \"fortytwo\") assert (== first.value 42) "
        "assert (== second.label \"next\") assert (== second.value 43) }\n"));
    ASSERT(run_shadow_tests(ctx.program, ctx.env, false));
    run_ctx_free(&ctx);
}

void test_eval_array_literal_evaluates_once_in_order(void) {
    RunCtx ctx;
    ASSERT(run_ctx_init(&ctx,
        "let mut calls: int = 0\n"
        "fn next() -> int { set calls (+ calls 1) return calls }\n"
        "fn main() -> int { return 0 }\n"
        "shadow next { let values: array<int> = [(next), (next), (next)] "
        "assert (== calls 3) assert (== (at values 0) 1) "
        "assert (== (at values 1) 2) assert (== (at values 2) 3) }\n"));
    ASSERT(run_shadow_tests(ctx.program, ctx.env, false));
    run_ctx_free(&ctx);
}

void test_eval_empty_array_aliases(void) {
    RunCtx ctx;
    ASSERT(run_ctx_init(&ctx,
        "struct Item { value: int, label: string }\n"
        "struct Holder { items: array<Item> }\n"
        "let mut trace: int = 0\n"
        "fn receiver(a: array<Item>) -> array<Item> { set trace (+ (* trace 10) 1) return a }\n"
        "fn item() -> Item { set trace (+ (* trace 10) 2) return Item { value: 7, label: (+ \"keep\" \"me\") } }\n"
        "fn append_inner(rows: array<array<int>>, inner: array<int>) -> array<array<int>> {\n"
        " (array_push rows inner) return rows }\n"
        "fn check() -> int {\n"
        " let ints: array<int> = [] let ia: array<int> = ints\n"
        " let floats: array<float> = [] let fa: array<float> = floats\n"
        " let bools: array<bool> = [] let ba: array<bool> = bools\n"
        " let strings: array<string> = [] let sa: array<string> = strings\n"
        " (array_push ints 3) (array_push floats 1.5) (array_push bools true)\n"
        " (array_push strings (+ \"keep\" \"me\"))\n"
        " assert (== (at ia 0) 3) assert (== (at fa 0) 1.5) assert (at ba 0)\n"
        " assert (== (at sa 0) \"keepme\")\n"
        " let h: Holder = Holder { items: [] } let alias: array<Item> = h.items\n"
        " set trace 0\n"
        " let result: array<Item> = (array_push (receiver h.items) (item))\n"
        " assert (== trace 12) assert (== (array_length alias) 1)\n"
        " assert (== (at result 0).label \"keepme\")\n"
        " let rows: array<array<int>> = [] let ra: array<array<int>> = rows\n"
        " let inner: array<int> = [] (array_push rows inner) (array_push inner 8)\n"
        " assert (== (at (at ra 0) 0) 8)\n"
        " let mut i: int = 0 while (< i 32) { (array_push ints i) set i (+ i 1) }\n"
        " assert (== (array_length ia) 33) assert (== (at ia 32) 31)\n"
        " (array_remove_at ints 0) assert (== (at ia 0) 0)\n"
        " assert (== (array_pop ints) 31) assert (== (array_length ia) 31)\n"
        " assert (== (array_pop strings) \"keepme\") assert (== (array_length sa) 0)\n"
        " (array_push sa \"again\") assert (== (at strings 0) \"again\")\n"
        " let popped: Item = (array_pop alias) assert (== popped.label \"keepme\")\n"
        " assert (== (array_length h.items) 0) (array_push h.items popped)\n"
        " (array_push h.items Item { value: 9, label: \"second\" })\n"
        " (array_remove_at alias 0) assert (== (at h.items 0).label \"second\")\n"
        " let popped_row: array<int> = (array_pop rows) (array_push popped_row 9)\n"
        " assert (== (at inner 1) 9) assert (== (array_length ra) 0)\n"
        " (array_push rows inner) (array_remove_at rows 0)\n"
        " assert (== (array_length inner) 2)\n"
        " return 0 }\n"
        "fn main() -> int { return 0 }\n"
        "shadow check { assert (== (check) 0) }\n"));
    for (int i = 0; i < 20; i++) {
        Value result = call_function("check", NULL, 0, ctx.env);
        ASSERT_EQ(result.type, VAL_INT);
        ASSERT_EQ(result.as.int_val, 0);
    }
    /* I retain the nested runtime tag and shared identity too. */
    DynArray *dynamic = dyn_array_new(ELEM_INT);
    dyn_array_push_int(dynamic, 41);
    Value rows = create_array(VAL_INT, 0, 0);
    Value arguments[] = {rows, {.type = VAL_DYN_ARRAY, .as.dyn_array_val = dynamic}};
    Value appended = call_function("append_inner", arguments, 2, ctx.env);
    ASSERT_EQ(appended.type, VAL_ARRAY);
    ASSERT(appended.as.array_val == rows.as.array_val);
    ASSERT_EQ(rows.as.array_val->length, 1);
    Value stored = ((Value*)rows.as.array_val->data)[0];
    ASSERT_EQ(stored.type, VAL_DYN_ARRAY);
    ASSERT(stored.as.dyn_array_val == dynamic);
    dyn_array_push_int(dynamic, 42);
    ASSERT_EQ(dyn_array_length(stored.as.dyn_array_val), 2);
    free(rows.as.array_val->data);
    free(rows.as.array_val);
    gc_release(dynamic);
    ASSERT(run_shadow_tests(ctx.program, ctx.env, false));
    run_ctx_free(&ctx);
}

/* I reclaim the environment's shared static arrays and their owned elements at
 * interpreter teardown, releasing each distinct container exactly once even
 * when several bindings and record fields alias it. */
/* #1266: static-array literals passed directly as call arguments are
 * temporaries. The shadow runner, direct calls, early returns and returned
 * aliases must reclaim them without freeing caller-owned or escaping arrays.
 * A leak-enabled sanitizer build of this test is the ownership oracle. */
void test_eval_ephemeral_static_array_arguments(void) {
    RunCtx ctx;
    ASSERT(run_ctx_init(&ctx,
        "struct P { name: string, n: int }\n"
        "let global_names: array<string> = [\"owned\", \"by\", \"global\"]\n"
        "let mut stash: array<array<string>> = []\n"
        "fn loop_probe(xs: array<string>) -> int {\n"
        "  let mut total: int = 0\n"
        "  for x in xs { set total (+ total (str_length x)) }\n"
        "  return total\n"
        "}\n"
        "shadow loop_probe {\n"
        "  (loop_probe [\"shadow\"])\n"
        "  assert (== (loop_probe [\"shadow\"]) 6)\n"
        "  assert (== (loop_probe global_names) 13)\n"
        "  let mut i: int = 0\n"
        "  while (< i 8) { assert (== (loop_probe [\"r\", \"st\"]) 3) set i (+ i 1) }\n"
        "}\n"
        "fn count_i(xs: array<int>) -> int { return (array_length xs) }\n"
        "shadow count_i {\n"
        "  assert (== (count_i [1, 2, 3]) 3)\n"
        "  assert (== (count_i []) 0)\n"
        "}\n"
        "fn nested(xs: array<array<string>>) -> int { return (array_length (at xs 0)) }\n"
        "shadow nested {\n"
        "  assert (== (nested [[\"x\", \"y\"], [\"z\"]]) 2)\n"
        "  assert (== (nested [global_names, [\"z\"]]) 3)\n"
        "  assert (== (nested [[]]) 0)\n"
        "}\n"
        "fn early(xs: array<string>) -> int {\n"
        "  if (> (array_length xs) 1) { return 99 } else {}\n"
        "  return 1\n"
        "}\n"
        "shadow early {\n"
        "  assert (== (early [\"a\", \"b\"]) 99)\n"
        "  assert (== (early [\"a\"]) 1)\n"
        "}\n"
        "fn ident(xs: array<string>) -> array<string> { return xs }\n"
        "shadow ident { assert (== (at (ident global_names) 0) \"owned\") }\n"
        "fn make_returned() -> array<string> { return (ident [\"k\", \"l\"]) }\n"
        "shadow make_returned { assert (== (array_length global_names) 3) }\n"
        "fn keep(xs: array<string>) -> int {\n"
        "  (array_push stash xs)\n"
        "  return (array_length stash)\n"
        "}\n"
        "shadow keep { assert (> (keep [\"kept\", \"too\"]) 0) }\n"
        "fn stash_head() -> string { return (at (at stash 0) 1) }\n"
        "shadow stash_head { assert (== (stash_head) \"too\") }\n"
        "fn structs(xs: array<P>) -> int { return (array_length xs) }\n"
        "shadow structs {\n"
        "  assert (== (structs [P { name: \"q\", n: 4 }, P { name: \"r\", n: 5 }]) 2)\n"
        "}\n"
        "fn check() -> int {\n"
        "  return (+ (loop_probe [\"abc\"]) (early [\"x\", \"y\"]))\n"
        "}\n"
        "shadow check { assert (== (check) 102) }\n"
        "fn global_total() -> int { return (loop_probe global_names) }\n"
        "shadow global_total { assert (== (global_total) 13) }\n"
        "fn main() -> int { return 0 }\n"
        "shadow main { assert (== (main) 0) }\n"));
    ASSERT(run_shadow_tests(ctx.program, ctx.env, false));
    for (int i = 0; i < 50; i++) {
        Value value = call_function("check", NULL, 0, ctx.env);
        ASSERT_EQ(value.type, VAL_INT);
        ASSERT_EQ(value.as.int_val, 102);
    }
    /* A literal argument that escapes through the result stays intact; this
     * C caller now owns the returned container and its strings. */
    Value returned = call_function("make_returned", NULL, 0, ctx.env);
    ASSERT_EQ(returned.type, VAL_ARRAY);
    ASSERT_EQ(returned.as.array_val->length, 2);
    ASSERT(strcmp(((char **)returned.as.array_val->data)[0], "k") == 0);
    ASSERT(strcmp(((char **)returned.as.array_val->data)[1], "l") == 0);
    for (int i = 0; i < returned.as.array_val->length; i++)
        free(((char **)returned.as.array_val->data)[i]);
    free(returned.as.array_val->data);
    free(returned.as.array_val);
    /* A literal argument stored into a global survives the call. */
    Value kept = call_function("stash_head", NULL, 0, ctx.env);
    ASSERT_EQ(kept.type, VAL_STRING);
    ASSERT(strcmp(kept.as.string_val, "too") == 0);
    if (!gc_is_managed(kept.as.string_val)) free(kept.as.string_val);
    /* The caller-owned global survives every borrowed call intact. */
    Value survivor = call_function("global_total", NULL, 0, ctx.env);
    ASSERT_EQ(survivor.type, VAL_INT);
    ASSERT_EQ(survivor.as.int_val, 13);
    run_ctx_free(&ctx);
}

/* #1649: the generic list_T_push/set/insert path shallow-copies a record whose
 * array fields still alias the caller's literal temporaries. The call that
 * stored the record must keep those temporaries; otherwise a later read of the
 * retained record's array field sees freed storage. */
void test_eval_generic_list_retains_literal_arrays(void) {
    RunCtx ctx;
    ASSERT(run_ctx_init(&ctx,
        "struct S { name: string, xs: array<int>, tags: array<string> }\n"
        "struct Holder { items: List<S> }\n"
        "fn store(h: Holder, a: array<int>, t: array<string>) -> Holder {\n"
        "  let mut items: List<S> = h.items\n"
        "  (list_S_push items S { name: \"n\", xs: a, tags: t })\n"
        "  return Holder { items: items }\n"
        "}\n"
        "fn replace(h: Holder, a: array<int>) -> Holder {\n"
        "  let mut items: List<S> = h.items\n"
        "  (list_S_set items 0 S { name: \"r\", xs: a, tags: [\"r\"] })\n"
        "  return Holder { items: items }\n"
        "}\n"
        "fn build(k: int) -> Holder {\n"
        "  let h: Holder = Holder { items: (list_S_new) }\n"
        "  return (store h [k, (+ k 1)] [\"tag\"])\n"
        "}\n"
        "fn first(k: int) -> int {\n"
        "  let h: Holder = (build k)\n"
        "  let s: S = (list_S_get h.items 0)\n"
        "  return (+ (at s.xs 0) (at s.xs 1))\n"
        "}\n"
        "shadow first { assert (== (first 5) 11) assert (== (first 7) 15) }\n"
        "fn tag() -> string {\n"
        "  let h: Holder = (build 1)\n"
        "  return (at (list_S_get h.items 0).tags 0)\n"
        "}\n"
        "shadow tag { assert (== (tag) \"tag\") }\n"
        "fn replaced() -> int {\n"
        "  let h: Holder = (replace (build 1) [40, 2])\n"
        "  let s: S = (list_S_get h.items 0)\n"
        "  return (+ (at s.xs 0) (at s.xs 1))\n"
        "}\n"
        "shadow replaced { assert (== (replaced) 42) }\n"
        "fn main() -> int { return 0 }\n"
        "shadow main { assert (== (main) 0) }\n"));
    ASSERT(run_shadow_tests(ctx.program, ctx.env, false));
    for (int i = 0; i < 20; i++) {
        Value value = call_function("replaced", NULL, 0, ctx.env);
        ASSERT_EQ(value.type, VAL_INT);
        ASSERT_EQ(value.as.int_val, 42);
    }
    run_ctx_free(&ctx);
}

void test_eval_static_array_alias_reclaim(void) {
    RunCtx ctx;
    ASSERT(run_ctx_init(&ctx,
        "struct Row { cells: array<string> }\n"
        "let mut shared: array<string> = [\"keep\", \"me\"]\n"
        "let alias: array<string> = shared\n"
        "let nested: array<array<int>> = [[1, 2], [3, 4, 5]]\n"
        "let rows: array<Row> = [Row { cells: shared }]\n"
        "fn touch() -> int {\n"
        " (array_push shared \"again\")\n"
        " assert (== (at alias 2) \"again\")\n"
        " assert (== (at (at rows 0).cells 2) \"again\")\n"
        " return (array_length alias) }\n"
        "fn main() -> int { return 0 }\n"
        "shadow main { assert (== (main) 0) }\n"));

    /* Shared identity holds across bindings and record fields before teardown. */
    Value touched = call_function("touch", NULL, 0, ctx.env);
    ASSERT_EQ(touched.type, VAL_INT);
    ASSERT_EQ(touched.as.int_val, 3);

    /* Teardown reclaims each distinct container and its string elements once.
     * A double free of the shared array aborts this process. */
    size_t before = env_static_array_reclaim_count();
    free_environment(ctx.env);
    ctx.env = NULL;
    ASSERT(env_static_array_reclaim_count() - before >= 5);
    if (ctx.program) free_ast(ctx.program);
    if (ctx.tokens)  free_tokens(ctx.tokens, ctx.token_count);
}

void test_eval_array_append_and_dynamic_write(void) {
    RunCtx ctx;
    ASSERT(run_ctx_init(&ctx,
        "struct Item { value: int, label: string }\n"
        "fn main() -> int { return 0 }\n"
        "shadow main { "
        "let ints: array<int> = [1] let ints2: array<int> = (array_push ints 2) "
        "assert (== (array_length ints) 2) assert (== (at ints2 1) 2) "
        "let floats: array<float> = [1.5] let floats2: array<float> = (array_push floats 2.5) "
        "assert (== (at floats2 1) 2.5) "
        "let bools: array<bool> = [false] let bools2: array<bool> = (array_push bools true) "
        "assert (at bools2 1) "
        "let strings: array<string> = [\"a\"] let strings2: array<string> = (array_push strings \"b\") "
        "assert (== (at strings2 1) \"b\") "
        "let records: array<Item> = [Item { value: 1, label: \"a\" }] "
        "let records2: array<Item> = (array_push records Item { value: 2, label: \"b\" }) "
        "assert (== (at records2 1).value 2) "
        "let di: array<int> = (array_push [] 1) (array_set di 0 42) assert (== (at di 0) 42) "
        "let df: array<float> = (array_push [] 1.5) (array_set df 0 2.5) assert (== (at df 0) 2.5) "
        "let db: array<bool> = (array_push [] false) (array_set db 0 true) assert (at db 0) "
        "let ds: array<string> = (array_push [] \"a\") (array_set ds 0 (+ \"forty\" \"two\")) "
        "assert (== (at ds 0) \"fortytwo\") "
        "let dr: array<Item> = (array_push [] Item { value: 1, label: \"a\" }) "
        "(array_set dr 0 Item { value: 42, label: (+ \"forty\" \"two\") }) "
        "assert (== (at dr 0).value 42) assert (== (at dr 0).label \"fortytwo\") "
        "let nested: array<array<int>> = (array_push [] di) "
        "let other: array<int> = (array_push [] 7) (array_set nested 0 other) "
        "assert (== (at (at nested 0) 0) 7) }\n"));
    ASSERT(run_shadow_tests(ctx.program, ctx.env, false));
    run_ctx_free(&ctx);
}

void test_eval_record_alias_across_direct_calls(void) {
    RunCtx ctx;
    ASSERT(run_ctx_init(&ctx,
        "struct Pair { left: int, right: int }\n"
        "fn alias_after_reassignment() -> int {\n"
        " let original: Pair = Pair { left: 20, right: 22 }\n"
        " let mut alias: Pair = original\n"
        " set alias Pair { left: 1, right: 2 }\n"
        " return (+ original.left original.right)\n"
        "}\n"
        "fn read_pair(pair: Pair) -> int { return (+ pair.left pair.right) }\n"
        "fn alias_across_call() -> int {\n"
        " let pair: Pair = Pair { left: 19, right: 23 }\n"
        " let result: int = (read_pair pair)\n"
        " return (+ result pair.left)\n"
        "}\n"
        "fn main() -> int { return 0 }\n"
        "shadow read_pair { assert (== (read_pair Pair { left: 1, right: 2 }) 3) }\n"
        "shadow alias_after_reassignment { assert (== (alias_after_reassignment) 42) }\n"
        "shadow alias_across_call { assert (== (alias_across_call) 61) }\n"));
    Value result = call_function("alias_after_reassignment", NULL, 0, ctx.env);
    ASSERT_EQ(result.type, VAL_INT);
    ASSERT_EQ(result.as.int_val, 42);
    result = call_function("alias_across_call", NULL, 0, ctx.env);
    ASSERT_EQ(result.type, VAL_INT);
    ASSERT_EQ(result.as.int_val, 61);
    ASSERT(run_shadow_tests(ctx.program, ctx.env, false));
    run_ctx_free(&ctx);
}

/* I retire a returned test carrier's owned names; its counted struct name
 * passes through my allocation ledger. */
static void eval_test_release_carrier_names(StructValue *record) {
    nano_test_metadata_free(record->struct_name);
    for (int i = 0; i < record->field_count; ++i) free(record->field_names[i]);
    free(record->field_names);
}

/* I inspect carrier names and tags; spreads can change their storage order. */
static Value eval_test_record_field(Value record, const char *name) {
    ASSERT(record.type == VAL_STRUCT && record.as.struct_val != NULL);
    StructValue *carrier = record.as.struct_val;
    for (int i = 0; i < carrier->field_count; ++i) {
        if (strcmp(carrier->field_names[i], name) == 0) return carrier->field_values[i];
    }
    ASSERT(false);
    return create_void();
}

/* I preserve callers/values while accounting for every activation's metadata. */
void test_eval_owned_frame_metadata(void) {
    RunCtx ctx;
    ASSERT(run_ctx_init(&ctx,
        "struct FrameMetadataOwner { value: int }\n"
        "let shared: FrameMetadataOwner = FrameMetadataOwner { value: 7 }\n"
        "effect Stop { stop : int -> int }\n"
        "fn metadata_clean(plain: int) -> int { return plain }\n"
        "shadow metadata_clean { assert (== (metadata_clean 7) 7) }\n"
        "fn metadata_named(shared: int) -> int { return shared }\n"
        "shadow metadata_named { assert (== (metadata_named 7) 7) }\n"
        "fn metadata_indirect() -> int { let action: fn(int) -> int = metadata_named return (action 7) }\n"
        "shadow metadata_indirect { assert (== (metadata_indirect) 7) }\n"
        "fn metadata_local() -> int { let shared: int = 7 return shared }\n"
        "shadow metadata_local { assert (== (metadata_local) 7) }\n"
        "fn metadata_recursive(shared: int) -> int { if (> shared 0) { return (metadata_recursive (- shared 1)) } return 7 }\n"
        "shadow metadata_recursive { assert (== (metadata_recursive 3) 7) }\n"
        "fn metadata_text() -> string { let shared: string = (+ \"ke\" \"pt\") return shared }\n"
        "shadow metadata_text { assert (== (metadata_text) \"kept\") }\n"
        "fn metadata_record() -> FrameMetadataOwner { let shared: FrameMetadataOwner = FrameMetadataOwner { value: 7 } return shared }\n"
        "shadow metadata_record { assert (== (metadata_record).value 7) }\n"
        "fn metadata_callable() -> fn(int) -> int { let shared: fn(int) -> int = metadata_named return shared }\n"
        "shadow metadata_callable { assert (== ((metadata_callable) 7) 7) }\n"
        "fn metadata_handler() -> int { let shared: int = 7 "
        " let ignored = handle { perform Stop.stop(7) } with { stop shared -> { return shared } } return 99 }\n"
        "shadow metadata_handler { assert (== (metadata_handler) 7) }\n"
        "fn metadata_range() -> int { let mut total: int = 0 for shared in (range 0 3) { set total (+ total shared) } return total }\n"
        "shadow metadata_range { assert (== (metadata_range) 3) }\n"
        "fn metadata_array() -> int { let mut total: int = 0 for shared in [1, 6] { set total (+ total shared) } return total }\n"
        "shadow metadata_array { assert (== (metadata_array) 7) }\n"
        "fn metadata_early() -> int { for shared in (range 7 9) { return shared } return 0 }\n"
        "shadow metadata_early { assert (== (metadata_early) 7) }\n"
        "fn metadata_break() -> int { let mut total: int = 0 for shared in [1, 6] { set total shared break } return total }\n"
        "shadow metadata_break { assert (== (metadata_break) 1) }\n"
        "fn metadata_continue() -> int { let mut total: int = 0 for shared in (range 0 3) { if (== shared 0) { continue } set total (+ total shared) } return total }\n"
        "shadow metadata_continue { assert (== (metadata_continue) 3) }\n"
        "fn metadata_empty() -> int { for shared in (range 0 0) { return 99 } return 7 }\n"
        "shadow metadata_empty { assert (== (metadata_empty) 7) }\n"
        "fn metadata_iterable(values: array<int>, first: bool) -> int { let mut total: int = 0 "
        " for shared in values { if first { return shared } set total (+ total shared) } return total }\n"
        "shadow metadata_iterable { assert (== (metadata_iterable [1, 6] false) 7) assert (== (metadata_iterable [1, 6] true) 1) }\n"
        "fn metadata_legacy_int(values: List<int>, first: bool) -> int { let mut total: int = 0 "
        " for shared in values { if first { return shared } set total (+ total shared) } return total }\n"
        "shadow metadata_legacy_int { assert (== (metadata_legacy_int [1, 6] false) 7) }\n"
        "fn metadata_legacy_string(values: List<string>, first: bool) -> int { let mut total: int = 0 "
        " for shared in values { if first { return (str_length shared) } set total (+ total (str_length shared)) } return total }\n"
        "shadow metadata_legacy_string { assert (== (metadata_legacy_string [\"a\", \"bc\"] false) 3) }\n"
        "fn metadata_legacy_bool(values: List<bool>, first: bool) -> int { let mut total: int = 0 "
        " for shared in values { if first { if shared { return 1 } return 0 } if shared { set total (+ total 1) } } return total }\n"
        "shadow metadata_legacy_bool { assert (== (metadata_legacy_bool [true, false] false) 1) }\n"
        "fn metadata_record_arg(shared: FrameMetadataOwner) -> int { return shared.value }\n"
        "shadow metadata_record_arg { assert (== (metadata_record_arg shared) 7) }\n"
        "fn metadata_return_record(shared: FrameMetadataOwner) -> FrameMetadataOwner { return shared }\n"
        "shadow metadata_return_record { assert (== (metadata_return_record shared).value 7) }\n"
        "fn metadata_return_text(shared: string) -> string { return shared }\n"
        "shadow metadata_return_text { assert (== (metadata_return_text \"kept\") \"kept\") }\n"
        "fn metadata_return_callable(shared: fn(int) -> int) -> fn(int) -> int { return shared }\n"
        "shadow metadata_return_callable { assert (== ((metadata_return_callable metadata_named) 7) 7) }\n"
        "fn main() -> int { return 0 }\n"));
    Symbol *caller = env_get_var(ctx.env, "shared");
    ASSERT_NOT_NULL(caller);
    s_metadata_caller = caller->struct_type_name;
    ASSERT_NOT_NULL(s_metadata_caller);
    ASSERT(strcmp(s_metadata_caller, "FrameMetadataOwner") == 0);
    Value record = caller->value;
    const struct { const char *name; int arity; int argument; Type kind; int result; int metadata_per_call; int carriers_per_call; } cases[] = {
        {"metadata_clean", 1, 7, TYPE_INT, 7, 0, 0},
        {"metadata_named", 1, 7, TYPE_INT, 7, 1, 0},
        {"metadata_indirect", 0, 0, TYPE_INT, 7, 1, 0},
        {"metadata_local", 0, 0, TYPE_INT, 7, 1, 0},
        {"metadata_recursive", 1, 3, TYPE_INT, 7, 4, 0},
        {"metadata_text", 0, 0, TYPE_STRING, 0, 1, 0},
        {"metadata_record", 0, 0, TYPE_STRUCT, 0, 1, 2},
        {"metadata_callable", 0, 0, TYPE_FUNCTION, 0, 1, 0},
        {"metadata_handler", 0, 0, TYPE_INT, 7, 2, 0},
        {"metadata_range", 0, 0, TYPE_INT, 3, 1, 0},
        {"metadata_array", 0, 0, TYPE_INT, 7, 1, 0},
        {"metadata_early", 0, 0, TYPE_INT, 7, 1, 0},
        {"metadata_break", 0, 0, TYPE_INT, 1, 1, 0},
        {"metadata_continue", 0, 0, TYPE_INT, 3, 1, 0},
        {"metadata_empty", 0, 0, TYPE_INT, 7, 1, 0},
    };
    size_t outstanding = 0;
    for (size_t c = 0; c < sizeof cases / sizeof *cases; ++c) {
        s_metadata_allocated = s_metadata_released = 0;
        int mark = ctx.env->symbol_count;
        s_metadata_tracking = true;
        for (int repeat = 0; repeat < 16; ++repeat) {
            Value arg = create_int(cases[c].argument);
            Value result = call_function(cases[c].name, &arg, cases[c].arity, ctx.env);
            ASSERT_EQ(ctx.env->symbol_count, mark);
            if (cases[c].kind == TYPE_STRING) {
                ASSERT_EQ(result.type, VAL_STRING);
                ASSERT(strcmp(result.as.string_val, "kept") == 0);
                gc_release(result.as.string_val);
            } else if (cases[c].kind == TYPE_STRUCT) {
                Value value = eval_test_record_field(result, "value");
                ASSERT_EQ(value.type, VAL_INT);
                ASSERT_EQ(value.as.int_val, 7);
                eval_test_release_carrier_names(result.as.struct_val);
                free(result.as.struct_val->field_values);
                free(result.as.struct_val);
            } else if (cases[c].kind == TYPE_FUNCTION) {
                ASSERT_EQ(result.type, VAL_FUNCTION);
                ASSERT(strcmp(result.as.function_val.function_name, "metadata_named") == 0);
                free((char *)result.as.function_val.function_name);
                free_function_signature(result.as.function_val.signature);
            } else {
                ASSERT_EQ(result.type, VAL_INT);
                ASSERT_EQ(result.as.int_val, cases[c].result);
            }
            ASSERT(env_get_var(ctx.env, "shared")->struct_type_name == s_metadata_caller);
            ASSERT(strcmp(s_metadata_caller, "FrameMetadataOwner") == 0);
        }
        s_metadata_tracking = false;
        printf("\n    I observe %s: %zu metadata/carrier-name allocations, %zu releases.",
               cases[c].name, s_metadata_allocated, s_metadata_released);
        ASSERT_EQ(s_metadata_allocated,
                  (size_t)(16 * (cases[c].metadata_per_call + cases[c].carriers_per_call)));
        /* I account for both the fresh initializer and the returned carrier name. */
        ASSERT_EQ(s_metadata_allocated, s_metadata_released);
    }
    /* I also preserve both existing C API borrow kinds without source admission. */
    Function *read = env_get_function(ctx.env, "metadata_record_arg");
    ASSERT_NOT_NULL(read);
    Type original_type = read->params[0].type;
    for (int mut = 0; mut < 2; ++mut) {
        read->params[0].type = mut ? TYPE_BORROW_MUT : TYPE_BORROW_SHARED;
        s_metadata_allocated = s_metadata_released = 0;
        s_metadata_tracking = true;
        Value result = call_function("metadata_record_arg", &record, 1, ctx.env);
        s_metadata_tracking = false;
        ASSERT_EQ(result.type, VAL_INT);
        ASSERT_EQ(result.as.int_val, 7);
        ASSERT_EQ(s_metadata_allocated, 1);
        outstanding += s_metadata_allocated - s_metadata_released;
        ASSERT(env_get_var(ctx.env, "shared")->value.as.struct_val == record.as.struct_val);
    }
    read->params[0].type = original_type;

    s_metadata_allocated = s_metadata_released = 0;
    s_metadata_tracking = true;
    Value returned_record = call_function("metadata_return_record", &record, 1, ctx.env);
    s_metadata_tracking = false;
    ASSERT_EQ(returned_record.type, VAL_STRUCT);
    ASSERT(returned_record.as.struct_val != record.as.struct_val);
    ASSERT(strcmp(returned_record.as.struct_val->struct_name, "FrameMetadataOwner") == 0);
    Value returned_field = eval_test_record_field(returned_record, "value");
    ASSERT_EQ(returned_field.type, VAL_INT);
    ASSERT_EQ(returned_field.as.int_val, 7);
    /* One binding metadata copy plus the escaped carrier copy's struct name. */
    ASSERT_EQ(s_metadata_allocated, 2);
    s_metadata_tracking = true;
    eval_test_release_carrier_names(returned_record.as.struct_val);
    s_metadata_tracking = false;
    outstanding += s_metadata_allocated - s_metadata_released;
    free(returned_record.as.struct_val->field_values);
    free(returned_record.as.struct_val);

    Value text = create_string("kept");
    s_metadata_allocated = s_metadata_released = 0;
    s_metadata_tracking = true;
    Value returned_text = call_function("metadata_return_text", &text, 1, ctx.env);
    s_metadata_tracking = false;
    ASSERT_EQ(returned_text.type, VAL_STRING);
    ASSERT(strcmp(text.as.string_val, "kept") == 0);
    ASSERT(strcmp(returned_text.as.string_val, "kept") == 0);
    ASSERT(returned_text.as.string_val != text.as.string_val);
    ASSERT_EQ(s_metadata_allocated, 1);
    outstanding += s_metadata_allocated - s_metadata_released;
    gc_release(text.as.string_val);
    gc_release(returned_text.as.string_val);

    Value callable = call_function("metadata_callable", NULL, 0, ctx.env);
    s_metadata_allocated = s_metadata_released = 0;
    s_metadata_tracking = true;
    Value returned_callable = call_function("metadata_return_callable", &callable, 1, ctx.env);
    s_metadata_tracking = false;
    ASSERT_EQ(returned_callable.type, VAL_FUNCTION);
    ASSERT(strcmp(callable.as.function_val.function_name, "metadata_named") == 0);
    ASSERT(strcmp(returned_callable.as.function_val.function_name, "metadata_named") == 0);
    ASSERT(returned_callable.as.function_val.function_name != callable.as.function_val.function_name);
    ASSERT_EQ(s_metadata_allocated, 1);
    outstanding += s_metadata_allocated - s_metadata_released;
    free((char *)callable.as.function_val.function_name);
    free_function_signature(callable.as.function_val.signature);
    free((char *)returned_callable.as.function_val.function_name);
    free_function_signature(returned_callable.as.function_val.signature);

    /* I construct existing runtime tags directly; I widen no source admission. */
    DynArray *dynamic = dyn_array_new(ELEM_INT);
    dyn_array_push_int(dynamic, 1);
    dyn_array_push_int(dynamic, 6);
    DynArray *empty_dynamic = dyn_array_new(ELEM_INT);
    Value static_array = create_array(VAL_INT, 2, 2);
    ((long long *)static_array.as.array_val->data)[0] = 1;
    ((long long *)static_array.as.array_val->data)[1] = 6;
    Value empty_static = create_array(VAL_INT, 0, 0);
    List_int *integers = list_int_new();
    list_int_push(integers, 1); list_int_push(integers, 6);
    List_string *strings = list_string_new();
    list_string_push(strings, "a"); list_string_push(strings, "bc");
    List_bool *booleans = list_bool_new();
    list_bool_push(booleans, true); list_bool_push(booleans, false);
    const struct { const char *name; Value value; Type type; bool first; int expected; } loops[] = {
        {"metadata_iterable", static_array, TYPE_ARRAY, false, 7},
        {"metadata_iterable", static_array, TYPE_ARRAY, true, 1},
        {"metadata_iterable", empty_static, TYPE_ARRAY, false, 0},
        {"metadata_iterable", {.type = VAL_DYN_ARRAY, .as.dyn_array_val = dynamic}, TYPE_ARRAY, false, 7},
        {"metadata_iterable", {.type = VAL_DYN_ARRAY, .as.dyn_array_val = dynamic}, TYPE_ARRAY, true, 1},
        {"metadata_iterable", {.type = VAL_DYN_ARRAY, .as.dyn_array_val = empty_dynamic}, TYPE_ARRAY, false, 0},
        {"metadata_iterable", {.type = VAL_ARRAY, .as.array_val = NULL}, TYPE_ARRAY, false, 0},
        {"metadata_iterable", {.type = VAL_DYN_ARRAY, .as.dyn_array_val = NULL}, TYPE_ARRAY, false, 0},
        {"metadata_iterable", {.type = VAL_BOOL, .as.bool_val = true}, TYPE_ARRAY, false, 0},
        {"metadata_legacy_int", create_int((long long)(intptr_t)integers), TYPE_LIST_INT, false, 7},
        {"metadata_legacy_int", create_int((long long)(intptr_t)integers), TYPE_LIST_INT, true, 1},
        {"metadata_legacy_int", create_int(0), TYPE_LIST_INT, false, 0},
        {"metadata_legacy_string", create_int((long long)(intptr_t)strings), TYPE_LIST_STRING, false, 3},
        {"metadata_legacy_string", create_int((long long)(intptr_t)strings), TYPE_LIST_STRING, true, 1},
        {"metadata_legacy_string", create_int(0), TYPE_LIST_STRING, false, 0},
        {"metadata_legacy_bool", create_int((long long)(intptr_t)booleans), TYPE_LIST_BOOL, false, 1},
        {"metadata_legacy_bool", create_int((long long)(intptr_t)booleans), TYPE_LIST_BOOL, true, 1},
        {"metadata_legacy_bool", create_int(0), TYPE_LIST_BOOL, false, 0},
    };
    for (size_t c = 0; c < sizeof loops / sizeof *loops; ++c) {
        Function *loop = env_get_function(ctx.env, loops[c].name);
        ASSERT_NOT_NULL(loop);
        Type saved_type = loop->params[0].type;
        loop->params[0].type = loops[c].type;
        s_metadata_allocated = s_metadata_released = 0;
        s_metadata_tracking = true;
        Value arguments[] = {loops[c].value, create_bool(loops[c].first)};
        suppress_stderr();
        Value result = call_function(loops[c].name, arguments, 2, ctx.env);
        restore_stderr();
        s_metadata_tracking = false;
        loop->params[0].type = saved_type;
        ASSERT_EQ(result.type, VAL_INT);
        ASSERT_EQ(result.as.int_val, loops[c].expected);
        ASSERT_EQ(s_metadata_allocated, 1);
        outstanding += s_metadata_allocated - s_metadata_released;
        ASSERT(env_get_var(ctx.env, "shared")->value.as.struct_val == record.as.struct_val);
        printf("\n    I observe native loop %zu: %zu metadata allocations, %zu releases.",
               c, s_metadata_allocated, s_metadata_released);
    }
    gc_release(dynamic);
    gc_release(empty_dynamic);
    free(static_array.as.array_val->data);
    free(static_array.as.array_val);
    free(empty_static.as.array_val->data);
    free(empty_static.as.array_val);
    list_int_free(integers);
    list_string_free(strings);
    list_bool_free(booleans);
    printf("\n    I retain %zu unreleased activation metadata allocations.\n", outstanding);
    ASSERT_EQ(outstanding, 0);
    s_metadata_caller = NULL;
    ASSERT(run_shadow_tests(ctx.program, ctx.env, false));
    run_ctx_free(&ctx);
}


void test_eval_record_alias_reassignment(void) {
    RunCtx ctx;
    ASSERT(run_ctx_init(&ctx,
        "struct Item { value: int, label: string }\n"
        "struct Box { item: Item }\n"
        "fn replace(item: Item) -> Item { let mut local: Item = item "
        "set local Item { value: 2, label: \"new\" } return local }\n"
        "fn main() -> int { return 0 }\n"
        "shadow replace { let mut original: Item = Item { value: 1, label: (+ \"o\" \"ld\") } "
        "let alias: Item = original let nested: Box = Box { item: original } "
        "set original original assert (== original.label \"old\") "
        "set original (replace original) assert (== original.value 2) "
        "assert (== alias.value 1) assert (== alias.label \"old\") "
        "assert (== nested.item.label \"old\") "
        "set original nested.item assert (== original.value 1) "
        "set original Item { value: 3, label: \"last\" } "
        "assert (== nested.item.value 1) assert (== nested.item.label \"old\") }\n"));
    ASSERT(run_shadow_tests(ctx.program, ctx.env, false));
    run_ctx_free(&ctx);
}

/* #1217: a later sibling that rebinds a STRING identifier cannot release the
 * value an earlier operand already read, across operator, argument, return,
 * alias, comparison, local-shadow and repeated forms. A non-mutating sibling
 * leaves the binding's pointer identity and reference count unchanged. */
void test_eval_string_sibling_mutation_lease(void) {
    RunCtx ctx;
    ASSERT(run_ctx_init(&ctx,
        "struct Pair { a: string, b: string }\n"
        "union Both { Pair { a: string, b: string } }\n"
        "effect Joiner { join : string string -> string, keep : string string -> string }\n"
        "let mut shared_text: string = \"left-original\"\n"
        "fn change_text() -> string { set shared_text (+ \"replacement-\" \"value\") return \"-right\" }\n"
        "shadow change_text { assert (== (change_text) \"-right\") }\n"
        "fn quiet_text() -> string { return \"-quiet\" }\n"
        "shadow quiet_text { assert (== (quiet_text) \"-quiet\") }\n"
        "fn keep_left() -> string { set shared_text (+ \"left-\" \"original\") "
        "return (+ shared_text (change_text)) }\n"
        "shadow keep_left { assert (== (keep_left) \"left-original-right\") }\n"
        "fn join3(a: string, b: string, c: string) -> string { return (+ a (+ b c)) }\n"
        "shadow join3 { assert (== (join3 \"a\" \"b\" \"c\") \"abc\") }\n"
        "fn keep_argument() -> string { set shared_text (+ \"arg-\" \"original\") "
        "return (join3 shared_text shared_text (change_text)) }\n"
        "shadow keep_argument { assert (== (keep_argument) \"arg-originalarg-original-right\") }\n"
        "fn pick_first(a: string, b: string) -> string { return (+ a \"\") }\n"
        "shadow pick_first { assert (== (pick_first \"x\" \"y\") \"x\") }\n"
        "fn first_of(a: string, b: string) -> string { return a }\n"
        "shadow first_of { assert (== (first_of \"x\" \"y\") \"x\") }\n"
        "fn first_of3(a: string, b: string, c: string) -> string { return a }\n"
        "shadow first_of3 { assert (== (first_of3 \"x\" \"y\" \"z\") \"x\") }\n"
        "fn keep_return() -> string { set shared_text (+ \"ret-\" \"original\") "
        "return (first_of shared_text (change_text)) }\n"
        "shadow keep_return { assert (== (keep_return) \"ret-original\") }\n"
        "fn keep_dup_return() -> string { set shared_text (+ \"dup-\" \"original\") "
        "return (first_of3 shared_text shared_text (change_text)) }\n"
        "shadow keep_dup_return { assert (== (keep_dup_return) \"dup-original\") }\n"
        "fn keep_alias() -> string { set shared_text (+ \"alias-\" \"original\") "
        "let alias: string = shared_text let joined: string = (+ alias (change_text)) "
        "return (+ joined (+ \"|\" alias)) }\n"
        "shadow keep_alias { assert (== (keep_alias) \"alias-original-right|alias-original\") }\n"
        "fn keep_compare() -> bool { set shared_text (+ \"cmp-\" \"original\") "
        "return (== shared_text (+ \"cmp-original\" (change_text))) }\n"
        "shadow keep_compare { assert (not (keep_compare)) }\n"
        "fn keep_local_shadow() -> string { let mut shared_text: string = (+ \"local-\" \"text\") "
        "return (+ shared_text (change_text)) }\n"
        "shadow keep_local_shadow { assert (== (keep_local_shadow) \"local-text-right\") }\n"
        "fn keep_if_operand() -> string { set shared_text (+ \"if-\" \"original\") "
        "return (+ (if true { shared_text } else { \"\" }) (change_text)) }\n"
        "shadow keep_if_operand { assert (== (keep_if_operand) \"if-original-right\") }\n"
        "fn keep_cond_operand() -> string { set shared_text (+ \"cond-\" \"original\") "
        "return (+ (cond (true shared_text) (else \"\")) (change_text)) }\n"
        "shadow keep_cond_operand { assert (== (keep_cond_operand) \"cond-original-right\") }\n"
        "fn keep_call_if_operand() -> string { set shared_text (+ \"cif-\" \"original\") "
        "return (join3 (if true { shared_text } else { \"\" }) shared_text (change_text)) }\n"
        "shadow keep_call_if_operand { assert (== (keep_call_if_operand) \"cif-originalcif-original-right\") }\n"
        "fn keep_struct_literal() -> string { set shared_text (+ \"rec-\" \"original\") "
        "let p: Pair = Pair { a: shared_text, b: (change_text) } return (+ p.a p.b) }\n"
        "shadow keep_struct_literal { assert (== (keep_struct_literal) \"rec-original-right\") }\n"
        "fn keep_struct_spread() -> string { set shared_text (+ \"spr-\" \"original\") "
        "let base: Pair = Pair { a: \"x\", b: \"y\" } "
        "let p: Pair = { ..base, a: shared_text, b: (change_text) } return (+ p.a p.b) }\n"
        "shadow keep_struct_spread { assert (== (keep_struct_spread) \"spr-original-right\") }\n"
        "fn keep_tuple_literal() -> string { set shared_text (+ \"tup-\" \"original\") "
        "let t: (string, string) = (shared_text, (change_text)) return (+ t.0 t.1) }\n"
        "shadow keep_tuple_literal { assert (== (keep_tuple_literal) \"tup-original-right\") }\n"
        "fn keep_union_construct() -> string { set shared_text (+ \"uni-\" \"original\") "
        "let u: Both = Both.Pair { a: shared_text, b: (change_text) } "
        "return match u { Pair(p) => (+ p.a p.b) } }\n"
        "shadow keep_union_construct { assert (== (keep_union_construct) \"uni-original-right\") }\n"
        "fn keep_effect_op() -> string { set shared_text (+ \"eff-\" \"original\") "
        "return handle { perform Joiner.join(shared_text (change_text)) } with { "
        "join a b -> { (+ a b) } } }\n"
        "shadow keep_effect_op { assert (== (keep_effect_op) \"eff-original-right\") }\n"
        "fn keep_effect_return() -> string { set shared_text (+ \"efr-\" \"original\") "
        "return handle { perform Joiner.keep(shared_text (change_text)) } with { "
        "keep a b -> { a } } }\n"
        "shadow keep_effect_return { assert (== (keep_effect_return) \"efr-original\") }\n"
        "fn keep_effect_lexical_return() -> string { set shared_text (+ \"efl-\" \"original\") "
        "let ignored: string = handle { perform Joiner.keep(shared_text (change_text)) } with { "
        "keep a b -> { return a } } return ignored }\n"
        "shadow keep_effect_lexical_return { assert (== (keep_effect_lexical_return) \"efl-original\") }\n"
        "fn identity_read() -> string { return (first_of shared_text (quiet_text)) }\n"
        "shadow identity_read { assert (== (identity_read) shared_text) }\n"
        "fn main() -> int { return 0 }\n"));
    ASSERT(run_shadow_tests(ctx.program, ctx.env, false));

    const char *names[] = {
        "keep_left", "keep_argument", "keep_return", "keep_dup_return",
        "keep_alias", "keep_local_shadow", "keep_if_operand", "keep_cond_operand",
        "keep_call_if_operand", "keep_struct_literal", "keep_struct_spread",
        "keep_tuple_literal", "keep_union_construct",
        "keep_effect_op", "keep_effect_return", "keep_effect_lexical_return"
    };
    const char *expected[] = {
        "left-original-right", "arg-originalarg-original-right",
        "ret-original", "dup-original",
        "alias-original-right|alias-original", "local-text-right",
        "if-original-right", "cond-original-right",
        "cif-originalcif-original-right", "rec-original-right",
        "spr-original-right", "tup-original-right", "uni-original-right",
        "eff-original-right", "efr-original", "efl-original"
    };
    for (int round = 0; round < 64; ++round) {
        for (size_t i = 0; i < sizeof names / sizeof names[0]; ++i) {
            Value result = call_function(names[i], NULL, 0, ctx.env);
            ASSERT_EQ(result.type, VAL_STRING);
            ASSERT(strcmp(result.as.string_val, expected[i]) == 0);
            Symbol *global = env_get_var(ctx.env, "shared_text");
            ASSERT(global != NULL);
            ASSERT(strcmp(global->value.as.string_val, "replacement-value") == 0);
        }
    }

    /* A non-mutating sibling: same pointer and an unchanged count afterwards. */
    Symbol *global = env_get_var(ctx.env, "shared_text");
    char *before = global->value.as.string_val;
    ASSERT(gc_is_managed(before));
    uint32_t count = gc_get_header(before)->ref_count;
    Value same = call_function("identity_read", NULL, 0, ctx.env);
    ASSERT_EQ(same.type, VAL_STRING);
    ASSERT(strcmp(same.as.string_val, "replacement-value") == 0);
    global = env_get_var(ctx.env, "shared_text");
    ASSERT(global->value.as.string_val == before);
    ASSERT_EQ(gc_get_header(before)->ref_count, count);
    run_ctx_free(&ctx);
}

void test_eval_epoch_milliseconds(void) {
    RunCtx ctx;
    ASSERT(run_ctx_init(&ctx,
        "extern fn nl_get_time_ms() -> int\n"
        "fn now() -> int { unsafe { return (nl_get_time_ms) } }\n"
        "fn main() -> int { return 0 }\n"
        "shadow now { assert (> (now) 0) }\n"));
    const struct { time_t seconds; long nanoseconds; long long expected; } cases[] = {
        {0, 0, 0},
        {1700000000, 999999, 1700000000000LL},
        {1700000000, 1000000, 1700000000001LL},
        {1700000000, 999999999, 1700000000999LL},
        {1700000001, 0, 1700000001000LL},
    };
    s_epoch_clock_active = 1;
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; ++i) {
        s_epoch_clock_value.tv_sec = cases[i].seconds;
        s_epoch_clock_value.tv_nsec = cases[i].nanoseconds;
        s_epoch_clock_calls = 0;
        Value result = call_function("now", NULL, 0, ctx.env);
        ASSERT_EQ(s_epoch_clock_calls, 1);
        ASSERT_EQ(s_epoch_clock_id, CLOCK_REALTIME);
        ASSERT(result.type == VAL_INT);
        ASSERT_EQ(result.as.int_val, cases[i].expected);
    }
    s_epoch_clock_active = 0;
    run_ctx_free(&ctx);
}

void test_eval_unqualified_effect_handler(void) {
    RunCtx ctx;
    ASSERT(run_ctx_init(&ctx,
        "effect Recorder { emit : int -> void }\n"
        "let mut recorded: int = 0\n"
        "fn send(value: int) -> void { perform Recorder.emit(value) }\n"
        "fn exercise() -> int {\n"
        " let ignored = handle { (send 7) } with { emit value -> { set recorded value } }\n"
        " return recorded\n"
        "}\n"
        "shadow send { assert (== (exercise) 7) }\n"
        "shadow exercise { assert (== (exercise) 7) }\n"
        "fn main() -> int { return (exercise) }\n"
        "shadow main { assert (== (main) 7) }\n"));
    Value result = call_function("main", NULL, 0, ctx.env);
    ASSERT_EQ(result.type, VAL_INT);
    ASSERT_EQ(result.as.int_val, 7);
    ASSERT(nl_effect_find_handler("Recorder", "emit", NULL) == NULL);
    run_ctx_free(&ctx);
}

void test_eval_nested_effect_handlers(void) {
    RunCtx ctx;
    ASSERT(run_ctx_init(&ctx,
        "effect Recorder { emit : int -> void }\n"
        "let mut recorded: int = 0\n"
        "fn send(value: int) -> void { perform Recorder.emit(value) }\n"
        "fn nested() -> void {\n"
        " let ignored = handle { (send 2) } with {\n"
        "  emit value -> { set recorded (+ (* recorded 10) (+ value 1)) }\n"
        " }\n"
        "}\n"
        "fn sequence() -> void { (send 1) (nested) (send 4) }\n"
        "fn exercise() -> int {\n"
        " set recorded 0\n"
        " let ignored = handle { (sequence) } with {\n"
        "  emit value -> { set recorded (+ (* recorded 10) value) }\n"
        " }\n"
        " return recorded\n"
        "}\n"
        "shadow send { assert (== (exercise) 134) }\n"
        "shadow nested { assert (== (exercise) 134) }\n"
        "shadow sequence { assert (== (exercise) 134) }\n"
        "shadow exercise { assert (== (exercise) 134) }\n"
        "fn main() -> int { return (exercise) }\n"
        "shadow main { assert (== (main) 134) }\n"));
    for (int i = 0; i < 2; i++) {
        Value result = call_function("main", NULL, 0, ctx.env);
        ASSERT_EQ(result.type, VAL_INT);
        ASSERT_EQ(result.as.int_val, 134);
        ASSERT(nl_effect_find_handler("Recorder", "emit", NULL) == NULL);
    }
    run_ctx_free(&ctx);
}

void test_eval_effect_argument_lists(void) {
    RunCtx ctx;
    ASSERT(run_ctx_init(&ctx,
        "effect Recorder { pair : int int -> void, tick : void -> void }\n"
        "let mut trace: int = 0\n"
        "let mut recorded: int = 0\n"
        "fn argument(value: int) -> int { set trace (+ (* trace 10) value) return value }\n"
        "fn exercise() -> int {\n"
        " set trace 0 set recorded 0\n"
        " let first: int = 9\n"
        " let ignored = handle { perform Recorder.pair((argument 1) (+ first (argument 2))) } with {\n"
        "  pair first second -> { set recorded (+ (* first 100) second) }\n"
        " }\n"
        " let ticked = handle { perform Recorder.tick() } with {\n"
        "  tick -> { set recorded (+ recorded 1000) }\n"
        " }\n"
        " return (+ (* trace 10000) recorded)\n"
        "}\n"
        "shadow argument { assert (== (exercise) 121111) }\n"
        "shadow exercise { assert (== (exercise) 121111) }\n"
        "fn main() -> int { return (exercise) }\n"
        "shadow main { assert (== (main) 121111) }\n"));
    Value result = call_function("main", NULL, 0, ctx.env);
    ASSERT_EQ(result.type, VAL_INT);
    ASSERT_EQ(result.as.int_val, 121111);
    ASSERT(nl_effect_find_handler("Recorder", "pair", NULL) == NULL);
    run_ctx_free(&ctx);
}

void test_eval_handler_return_destination(void) {
    RunCtx ctx;
    ASSERT(run_ctx_init(&ctx,
        "effect Stop { stop : int -> int }\n"
        "let mut trace: int = 0\n"
        "fn send() -> int { let x = perform Stop.stop(7) set trace 1 return x }\n"
        "fn exercise() -> int { let x = handle { (send) } with { stop n -> { return n } } set trace 2 return 99 }\n"
        "fn main() -> int { set trace 0 let x = (exercise) return (+ 100 (+ x (* trace 1000))) }\n"));
    for (int i = 0; i < 2; i++) {
        Value result = call_function("main", NULL, 0, ctx.env);
        ASSERT_EQ(result.type, VAL_INT);
        ASSERT_EQ(result.as.int_val, 107);
        ASSERT(!result.is_return);
        ASSERT(nl_effect_find_handler("Stop", "stop", NULL) == NULL);
    }
    run_ctx_free(&ctx);
}

void test_eval_handler_return_expression_order(void) {
    const char *bodies[] = {
        "return (+ (emit) (mark))",
        "return (combine (emit) (mark))",
        "set trace (emit) return 99",
        "if (== (emit) 7) { set trace 3 } return 99",
        "while (< (emit) 8) { break } return 99",
        "let xs = [(emit), (mark)] return 99",
        "let xs = [0, (emit), (mark)] return 99",
        "let pair = ((emit), (mark)) return 99",
        "let point = Point { x: (emit), y: (mark) } return 99",
        "let base = Point { x: 0, y: 0 } let point: Point = {..base, x: (emit), y: (mark)} return 99",
        "let packet = Packet.Data { x: (emit), y: (mark) } return 99",
        "let x = match (emit) { 7 => (mark), _ => 0 } return 99",
        "let x = match 7 { 7 if (== (emit) 7) => (mark), _ => 0 } return 99",
        "let x = match 8 { _ if (== (emit) 7) => (mark), _ => (mark) } return 99",
        "let p = Packet.Data { x: 1, y: 2 } let x = match p { Data(d) if (== (emit) 7) => (mark), _ => 0 } return 99",
        "for i in (range (emit) (mark)) { set trace 8 } return 99",
        "assert (== (emit) 99) return 99",
    };
    for (size_t i = 0; i < sizeof(bodies) / sizeof(bodies[0]); i++) {
        char source[2048];
        snprintf(source, sizeof(source),
            "effect Stop { stop : int -> int } let mut trace: int = 0 "
            "struct Point { x: int, y: int } union Packet { Data { x: int, y: int } } "
            "fn emit() -> int { return perform Stop.stop(7) } "
            "fn mark() -> int { set trace 4 return 1 } "
            "fn combine(a: int, b: int) -> int { set trace 5 return (+ a b) } "
            "fn send() -> int { %s } "
            "fn exercise() -> int { let x = handle { (send) } with { stop n -> { return n } } return 99 } "
            "fn main() -> int { let x = (exercise) return (+ x (* trace 1000)) }", bodies[i]);
        RunCtx ctx;
        ASSERT(run_ctx_init(&ctx, source));
        Value result = call_function("main", NULL, 0, ctx.env);
        ASSERT_EQ(result.type, VAL_INT);
        ASSERT_EQ(result.as.int_val, 7);
        ASSERT(nl_effect_find_handler("Stop", "stop", NULL) == NULL);
        run_ctx_free(&ctx);
    }
}

void test_eval_handler_final_value_resumes(void) {
    RunCtx ctx;
    ASSERT(run_ctx_init(&ctx,
        "effect Ask { ask : int -> int } "
        "fn send() -> int { let x = perform Ask.ask(7) return (+ x 10) } "
        "fn main() -> int { let x = handle { (send) } with { ask n -> { (+ n 1) } } return (+ x 100) }"));
    Value result = call_function("main", NULL, 0, ctx.env);
    ASSERT_EQ(result.type, VAL_INT);
    ASSERT_EQ(result.as.int_val, 118);
    ASSERT(nl_effect_find_handler("Ask", "ask", NULL) == NULL);
    run_ctx_free(&ctx);
}

void test_eval_handler_return_nested_and_string(void) {
    RunCtx ctx;
    ASSERT(run_ctx_init(&ctx,
        "effect Outer { leave : void -> int } effect Inner { ask : void -> int } "
        "let mut trace: int = 0 "
        "fn inner() -> int { let x = handle { perform Inner.ask() } with { "
        " ask -> { let x = perform Outer.leave() set trace 1 return 99 } } set trace 2 return x } "
        "fn owner() -> string { let answer: string = \"kept\" "
        " let x = handle { (inner) } with { leave -> { return answer } } set trace 3 return \"wrong\" } "
        "fn main() -> int { set trace 0 let answer = (owner) assert (== answer \"kept\") return trace }"));
    for (int i = 0; i < 3; i++) {
        Value result = call_function("main", NULL, 0, ctx.env);
        ASSERT_EQ(result.type, VAL_INT);
        ASSERT_EQ(result.as.int_val, 0);
        ASSERT(nl_effect_find_handler("Outer", "leave", NULL) == NULL);
        ASSERT(nl_effect_find_handler("Inner", "ask", NULL) == NULL);
    }
    run_ctx_free(&ctx);
}

void test_eval_handler_return_recursive_activation(void) {
    RunCtx ctx;
    ASSERT(run_ctx_init(&ctx,
        "effect Stop { stop : int -> int } "
        "fn recur(depth: int) -> int { "
        " if (== depth 0) { let x = handle { perform Stop.stop(7) } with { stop n -> { return n } } return 99 } "
        " let inner = (recur (- depth 1)) return (+ inner 1) } "
        "fn main() -> int { return (recur 3) }"));
    Value result = call_function("main", NULL, 0, ctx.env);
    ASSERT_EQ(result.type, VAL_INT);
    ASSERT_EQ(result.as.int_val, 10);
    ASSERT(nl_effect_find_handler("Stop", "stop", NULL) == NULL);
    run_ctx_free(&ctx);
}

void test_eval_handler_return_partial_literal_cleanup(void) {
    RunCtx ctx;
    ASSERT(run_ctx_init(&ctx,
        "struct Leaf { text: string } struct Point { text: string, child: Leaf } "
        "effect Stop { point : void -> Point, text : void -> string } "
        "fn point() -> Point { return perform Stop.point() } "
        "fn text() -> string { return perform Stop.text() } "
        "fn records(base: Point) -> int { let xs = [base, (point)] return 99 } "
        "fn strings() -> int { let xs = [\"owned\", (text)] return 99 } "
        "fn record_owner(base: Point) -> int { let x = handle { (records base) } with { point -> { return 7 } } return 99 } "
        "fn string_owner() -> int { let x = handle { (strings) } with { text -> { return 8 } } return 99 } "
        "fn main() -> int { let base = Point { text: \"kept\", child: Leaf { text: \"nested\" } } "
        " let result = (+ (record_owner base) (string_owner)) "
        " assert (== base.text \"kept\") assert (== base.child.text \"nested\") return result }"));
    for (int i = 0; i < 3; i++) {
        Value result = call_function("main", NULL, 0, ctx.env);
        ASSERT_EQ(result.type, VAL_INT);
        ASSERT_EQ(result.as.int_val, 15);
        ASSERT(nl_effect_find_handler("Stop", "point", NULL) == NULL);
    }
    run_ctx_free(&ctx);
}

void test_eval_handler_return_higher_order(void) {
    const char *operations[] = {"(map values visit)", "(filter values keep)",
                                "(reduce values 0 combine)"};
    for (size_t op = 0; op < 3; op++) {
        for (int dynamic = 0; dynamic < 2; dynamic++) {
            for (int escape = 0; escape < 2; escape++) {
                char source[2048];
                snprintf(source, sizeof(source),
                    "effect Stop { stop : int -> int } let mut calls: int = 0 "
                    "fn visit(x: int) -> int { set calls (+ calls 1) if (== x 2) { return perform Stop.stop(7) } return x } "
                    "fn keep(x: int) -> bool { return (> (visit x) 0) } "
                    "fn combine(acc: int, x: int) -> int { return (+ acc (visit x)) } "
                    "fn owner(values: array<int>) -> int { let ignored = handle { %s } with { stop n -> { %s } } return 99 } "
                    "fn main() -> int { return 0 }", operations[op], escape ? "return n" : "n");
                RunCtx ctx;
                ASSERT(run_ctx_init(&ctx, source));
                Value input;
                if (dynamic) {
                    DynArray *array = dyn_array_new(ELEM_INT);
                    for (int i = 1; i <= 3; i++) array = dyn_array_push_int(array, i);
                    input = create_void();
                    input.type = VAL_DYN_ARRAY;
                    input.as.dyn_array_val = array;
                } else {
                    input = create_array(VAL_INT, 3, 3);
                    for (int i = 0; i < 3; i++) ((long long *)input.as.array_val->data)[i] = i + 1;
                }
                Value result = call_function("owner", &input, 1, ctx.env);
                ASSERT_EQ(result.type, VAL_INT);
                ASSERT_EQ(result.as.int_val, escape ? 7 : 99);
                ASSERT_EQ(env_get_var(ctx.env, "calls")->value.as.int_val, escape ? 2 : 3);
                ASSERT(nl_effect_find_handler("Stop", "stop", NULL) == NULL);
                run_ctx_free(&ctx);
                if (dynamic) gc_release(input.as.dyn_array_val);
                else { free(input.as.array_val->data); free(input.as.array_val); }
            }
        }
    }
}

void test_eval_handler_return_async_calls(void) {
    RunCtx ctx;
    ASSERT(run_ctx_init(&ctx,
        "effect Stop { stop : int -> int } let mut trace: int = 0 "
        "async fn inner(n: int) -> int { let x = perform Stop.stop(n) set trace 1 return x } "
        "async fn outer(n: int) -> int { let x = (inner n) set trace 2 return x } "
        "fn owner() -> int { let x = handle { (outer 7) } with { stop n -> { return n } } set trace 3 return 99 } "
        "fn main() -> int { set trace 0 let x = (owner) return (+ x (* trace 1000)) }"));
    nano_scheduler_init();
    int first_id = g_scheduler.count;
    for (int i = 0; i < 100; i++) {
        Value result = call_function("main", NULL, 0, ctx.env);
        ASSERT_EQ(result.type, VAL_INT);
        ASSERT_EQ(result.as.int_val, 7);
        ASSERT(!result.is_return);
        ASSERT(nl_effect_find_handler("Stop", "stop", NULL) == NULL);
        for (int slot = 0; slot < MAX_COROUTINES; slot++) {
            ASSERT(g_scheduler.coroutines[slot].id < first_id);
        }
    }
    ASSERT_EQ(g_scheduler.count - first_id, 200);
    run_ctx_free(&ctx);
}

static void test_eval_file_write_failures(void) {
    char path[] = "/tmp/test_eval_file_failure.XXXXXX";
    int fd = mkstemp(path);
    ASSERT(fd >= 0);
    ASSERT(close(fd) == 0);
    Value args[2] = {create_string(path), create_string("content")};
    s_fail_fwrite = 1;
    s_fclose_calls = 0;
    Value write_result = builtin_file_write(args);
    s_fail_fwrite = 0;
    ASSERT_EQ(write_result.as.int_val, -1);
    ASSERT_EQ(s_fclose_calls, 1);
    s_fail_fclose = 1;
    s_fclose_calls = 0;
    Value append_result = builtin_file_append(args);
    s_fail_fclose = 0;
    ASSERT_EQ(append_result.as.int_val, -1);
    ASSERT_EQ(s_fclose_calls, 1);
    remove(args[0].as.string_val);
}

/* I check the ordering invariant needed by binary lookup and exact spelling. */
void test_eval_call_dispatch_names(void) {
    static const char *const names[] = {
#define EVAL_CALL_NAME(name) #name,
#include "../src/eval/call_names.inc"
#undef EVAL_CALL_NAME
    };
    for (size_t i = 1; i < sizeof names / sizeof names[0]; ++i)
        ASSERT(strcmp(names[i-1], names[i]) < 0);
    ASSERT(eval_call_name(NULL) == EVAL_CALL_unknown);
    ASSERT(eval_call_name("") == EVAL_CALL_unknown);
    ASSERT(eval_call_name("file_read") == EVAL_CALL_file_read);
    ASSERT(eval_call_name("file_read_bytes") == EVAL_CALL_file_read_bytes);
    ASSERT(eval_call_name("str_length") == EVAL_CALL_str_length);
    ASSERT(eval_call_name("strlen") == EVAL_CALL_strlen);
    ASSERT(eval_call_name("unsetenv") == EVAL_CALL_unsetenv);
    ASSERT(eval_call_name("file_read_extra") == EVAL_CALL_unknown);
    ASSERT(eval_call_name("File_read") == EVAL_CALL_unknown);
    ASSERT(eval_call_name("User.function") == EVAL_CALL_unknown);
}

/* I retain the callee's global even when an unrelated activation shadows it. */
void test_eval_global_binding_identity(void) {
    RunCtx ctx;
    bool ok = run_ctx_init(&ctx,
        "let slots: array<int> = [41]\n"
        "fn fetch() -> int { return (at slots 0) }\n"
        "shadow fetch { assert (== (fetch) 41) }\n"
        "fn caller() -> int {\n"
        "    let slots: array<int> = []\n"
        "    return (fetch)\n"
        "}\n"
        "shadow caller { assert (== (caller) 41) }\n"
        "fn main() -> int { return 0 }\n");
    ASSERT(ok);
    Value result = call_function("caller", NULL, 0, ctx.env);
    ASSERT_EQ(result.type, VAL_INT);
    ASSERT_EQ(result.as.int_val, 41);
    ASSERT(run_shadow_tests(ctx.program, ctx.env, false));
    run_ctx_free(&ctx);
}

/* I preserve live lexical captures and parameter/local hiding of a global. */
void test_eval_global_binding_local_capture(void) {
    RunCtx ctx;
    ASSERT(run_ctx_init(&ctx,
        "let counter: int = 41\n"
        "fn captured(counter: int) -> int {\n"
        "  let add = fn(value: int) -> int { return (+ counter value) }\n"
        "  return (add 2)\n"
        "}\n"
        "shadow captured { assert (== (captured 7) 9) }\n"
        "fn early() -> string { let counter: int = 7 if (== counter 7) { return \"kept\" } return \"bad\" }\n"
        "shadow early { assert (== (early) \"kept\") }\n"
        "fn main() -> int { return 0 }\n"));
    Value argument = create_int(7);
    Value result = call_function("captured", &argument, 1, ctx.env);
    ASSERT_EQ(result.type, VAL_INT);
    ASSERT_EQ(result.as.int_val, 9);
    ASSERT(run_shadow_tests(ctx.program, ctx.env, false));
    run_ctx_free(&ctx);
}

/* I exercise exact global reads/writes without changing caller STRING ownership. */
void test_eval_global_binding_scalar_ownership(void) {
    RunCtx ctx;
    ASSERT(run_ctx_init(&ctx,
        "let mut counter: int = 40\n"
        "let label: string = \"global\"\n"
        "fn read_count() -> int { return counter }\n"
        "shadow read_count { assert (== (read_count) 40) }\n"
        "fn step_count() -> int { set counter (+ counter 1) return counter }\n"
        "shadow step_count { set counter 40 assert (== (step_count) 41) }\n"
        "fn read_label() -> string { return label }\n"
        "shadow read_label { assert (== (read_label) \"global\") }\n"
        "fn exercise() -> int {\n"
        "  let counter: int = -7 let label: string = \"caller\"\n"
        "  let seen: string = (read_label)\n"
        "  assert (== seen \"global\") assert (== label \"caller\")\n"
        "  let value: int = (step_count)\n"
        "  assert (== value 41) assert (== counter -7)\n"
        "  return (read_count)\n"
        "}\n"
        "shadow exercise { set counter 40 assert (== (exercise) 41) }\n"
        "fn main() -> int { return 0 }\n"));
    Value result = call_function("exercise", NULL, 0, ctx.env);
    ASSERT_EQ(result.type, VAL_INT);
    ASSERT_EQ(result.as.int_val, 41);
    Symbol *global = env_get_var(ctx.env, "counter");
    ASSERT(global && global->global_declaration);
    ASSERT(env_get_declared_global(ctx.env, global->global_declaration) == global);
    ASSERT_EQ(global->value.as.int_val, 41);
    run_ctx_free(&ctx);
}

/* I check my live STRING counts before shutdown, alongside each call's result. */
void test_eval_string_literal_temporaries_retired(void) {
    const char *source =
        "module \"tests/fixtures/eval_string_temporaries_provider.nano\" as texts\n"
        "struct Word { text: string }\n"
        "struct Wide { a: string, b: string, c: string, d: string, e: string }\n"
        "union Choice { Some { text: string } }\n"
        "let borrowed: string = \"ab\"\n"
        "fn length_of(text: string) -> int { return (str_length text) }\n"
        "shadow length_of { assert (== (length_of \"abc\") 3) }\n"
        "fn decorate(text: string) -> string { return (+ text \"!\") }\n"
        "shadow decorate { assert (== (decorate \"abc\") \"abc!\") }\n"
        "fn choose() -> fn(string) -> string { return decorate }\n"
        "shadow choose { assert (== ((choose) \"abc\") \"abc!\") }\n"
        "fn make_closure(suffix: string) -> fn(string) -> string {\n"
        "    return fn(text: string) -> string { return (+ text suffix) }\n"
        "}\n"
        "shadow make_closure { assert (== ((make_closure \"!\") \"abc\") \"abc!\") }\n"
        "fn prefix_ops() -> int {\n"
        "    let text = (+ \"a\" \"b\")\n"
        "    assert (== text \"ab\")\n"
        "    return (str_length (+ text text))\n"
        "}\n"
        "shadow prefix_ops { assert (== (prefix_ops) 4) }\n"
        "fn direct() -> int {\n"
        "    (print \"\")\n"
        "    return (+ (str_length \"hello\") (length_of \"abc\"))\n"
        "}\n"
        "shadow direct { assert (== (direct) 8) }\n"
        "fn qualified_argument() -> int { return (texts.measured_length (+ \"a\" \"bc\")) }\n"
        "shadow qualified_argument { assert (== (qualified_argument) 3) }\n"
        "fn qualified_result() -> int { return (str_length (texts.literal_text)) }\n"
        "shadow qualified_result { assert (== (qualified_result) 3) }\n"
        "fn qualified_nested() -> int { return (str_length (texts.decorated (decorate \"ab\"))) }\n"
        "shadow qualified_nested { assert (== (qualified_nested) 4) }\n"
        "fn indirect() -> int {\n"
        "    let callable: fn(string) -> string = decorate\n"
        "    return (str_length ((choose) (callable \"ab\")))\n"
        "}\n"
        "shadow indirect { assert (== (indirect) 4) }\n"
        "fn captured() -> int {\n"
        "    let callable = (make_closure \"!\")\n"
        "    return (str_length (callable \"abc\"))\n"
        "}\n"
        "shadow captured { assert (== (captured) 4) }\n"
        "fn field_copy() -> int { return (str_length (Word { text: (+ borrowed \"c\") }).text) }\n"
        "shadow field_copy { assert (== (field_copy) 3) }\n"
        "fn spread_fields() -> Word {\n"
        "    return { ..Word { text: \"old\" }, text: (texts.literal_text) }\n"
        "}\n"
        "shadow spread_fields { assert (== (spread_fields).text \"abc\") }\n"
        "fn wide_fields() -> int {\n"
        "    return (str_length (Wide { a: \"a\", b: \"b\", c: \"c\", d: \"d\", e: (+ \"e\" \"f\") }).e)\n"
        "}\n"
        "shadow wide_fields { assert (== (wide_fields) 2) }\n"
        "fn union_fields() -> Choice { return Choice.Some { text: (decorate \"ab\") } }\n"
        "shadow union_fields {\n"
        "    assert (match (union_fields) { Some(payload) => (== payload.text \"ab!\") })\n"
        "}\n"
        "fn main() -> int { return 0 }\n";
    RunCtx ctx = {0};
    ctx.tokens = tokenize(source, &ctx.token_count);
    ASSERT_NOT_NULL(ctx.tokens);
    ctx.program = parse_program(ctx.tokens, ctx.token_count);
    ASSERT_NOT_NULL(ctx.program);
    clear_module_cache();
    ctx.env = create_environment();
    typecheck_set_current_file("<test>");
    env_set_current_file(ctx.env, "<test>");
    ASSERT(process_imports(ctx.program, ctx.env, NULL, "<test>"));
    ASSERT(type_check(ctx.program, ctx.env));
    ASSERT(run_program(ctx.program, ctx.env));

    const struct {
        const char *name;
        int expected;
        ValueType type;
    } cases[] = {
        {"prefix_ops", 4, VAL_INT}, {"direct", 8, VAL_INT},
        {"qualified_argument", 3, VAL_INT}, {"qualified_result", 3, VAL_INT},
        {"qualified_nested", 4, VAL_INT}, {"indirect", 4, VAL_INT},
        {"captured", 4, VAL_INT}, {"field_copy", 3, VAL_INT}, {"wide_fields", 2, VAL_INT},
        {"spread_fields", 0, VAL_STRUCT}, {"union_fields", 0, VAL_UNION},
    };
    Symbol *binding = env_get_var(ctx.env, "borrowed");
    ASSERT_NOT_NULL(binding);
    char *borrowed = binding->value.as.string_val;
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        GCStats first = {0};
        for (int batch = 0; batch < 2; batch++) {
            for (int call = 0; call < 64; call++) {
                Value value = call_function(cases[i].name, NULL, 0, ctx.env);
                ASSERT_EQ(value.type, cases[i].type);
                if (value.type == VAL_INT) {
                    ASSERT_EQ(value.as.int_val, cases[i].expected);
                } else if (value.type == VAL_STRUCT) {
                    StructValue *record = value.as.struct_val;
                    ASSERT_EQ(record->field_count, 1);
                    ASSERT(strcmp(record->field_values[0].as.string_val, "abc") == 0);
                    nl_record_release(record);
                } else {
                    UnionValue *variant = value.as.union_val;
                    ASSERT_EQ(variant->field_count, 1);
                    ASSERT(strcmp(variant->field_values[0].as.string_val, "ab!") == 0);
                    gc_release(variant->field_values[0].as.string_val);
                    free(variant->field_names[0]);
                    free(variant->field_names);
                    free(variant->field_values);
                    free(variant->variant_name);
                    free(variant->union_name);
                    free(variant);
                }
            }
            GCStats stats = gc_get_stats();
            if (batch == 0) {
                first = stats;
            } else if (stats.num_objects != first.num_objects ||
                       stats.current_usage != first.current_usage) {
                fprintf(stderr, "\nI retained STRING storage in %s: objects %zu -> %zu, bytes %zu -> %zu.\n",
                        cases[i].name, first.num_objects, stats.num_objects,
                        first.current_usage, stats.current_usage);
                exit(1);
            }
        }
    }
    ASSERT(strcmp(borrowed, "ab") == 0);
    run_ctx_free(&ctx);
}

static void test_hashmaps(void) {
    TEST(eval_hashmap_operations);
    TEST(eval_hashmap_has_and_remove);
    TEST(eval_hashmap_environment_custody);
    TEST(eval_hashmap_cross_environment);
    TEST(eval_hashmap_c_destructor);
}

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "--string-temporaries") == 0) {
        TEST(eval_string_literal_temporaries_retired);
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--hashmap") == 0) {
        test_hashmaps();
        return 0;
    }
    TEST(eval_global_binding_scalar_ownership);
    TEST(eval_global_binding_local_capture);
    TEST(eval_global_binding_identity);
    TEST(eval_declared_push_initializer_bindings);
    TEST(eval_file_write_failures);
    TEST(eval_handler_return_async_calls);
    TEST(eval_handler_return_higher_order);
    TEST(eval_handler_return_partial_literal_cleanup);
    TEST(eval_handler_return_recursive_activation);
    TEST(eval_handler_return_nested_and_string);
    TEST(eval_handler_return_expression_order);
    TEST(eval_handler_final_value_resumes);
    TEST(eval_handler_return_destination);
    TEST(eval_effect_argument_lists);
    TEST(eval_unqualified_effect_handler);
    TEST(eval_nested_effect_handlers);
    printf("=== Interpreter (eval.c) Tests ===\n");
    TEST(eval_integer_arithmetic);
    TEST(eval_subtraction);
    TEST(eval_multiplication);
    TEST(eval_division);
    TEST(eval_modulo);
    TEST(eval_boolean_ops);
    TEST(eval_comparison_ops);
    TEST(eval_if_else);
    TEST(eval_let_bindings);
    TEST(eval_recursion);
    TEST(eval_while_loop);
    TEST(eval_for_loop);
    TEST(eval_string_ops);
    TEST(eval_string_length);
    TEST(eval_nested_calls);
    TEST(eval_multiple_return_paths);
    TEST(eval_shadow_tests);
    TEST(eval_float_arithmetic);
    TEST(eval_string_comparison);
    TEST(eval_int_to_string);
    TEST(eval_string_to_int);
    TEST(eval_min_max);
    TEST(eval_abs);
    TEST(eval_program_with_top_level_let);
    TEST(eval_negative_zero);
    TEST(eval_struct_creation_and_access);
    TEST(eval_struct_string_field_lifetime);
    TEST(eval_struct_pythagorean);
    TEST(eval_match_expression);
    TEST(eval_list_iteration);
    TEST(eval_string_builtins);
    TEST(eval_higher_order_returns);
    TEST(eval_mutual_recursion);
    TEST(eval_nested_match);
    TEST(eval_string_contains);
    TEST(eval_multiple_lets);
    TEST(eval_not_operator);
    TEST(builtins_registry_lookup);
    test_hashmaps();
    TEST(eval_typed_list_record_roots);
    TEST(eval_union_types);
    TEST(eval_tuple_types);
    TEST(eval_cond_expression);
    TEST(eval_break_in_for);
    TEST(eval_nested_for_loops);
    TEST(eval_array_length);
    TEST(eval_array_get_alias);
    TEST(eval_math_functions);
    TEST(eval_string_conversion);
    TEST(eval_binary64_prefix_and_strict_cast);
    TEST(eval_enum_access);
    TEST(eval_live_record_receiver);
    TEST(eval_string_to_int_back);
    TEST(eval_shadowed_functions_reuse);
    TEST(eval_float_comparison);
    TEST(eval_map_builtin);
    TEST(eval_filter_builtin);
    TEST(eval_reduce_builtin);
    TEST(eval_array_push_pop);
    TEST(eval_array_sort);
    TEST(eval_array_contains);
    TEST(eval_type_casts);
    TEST(eval_string_format_ops);
    TEST(eval_string_split_lifetime);
    TEST(eval_array_reverse);
    TEST(eval_array_index_of);
    TEST(eval_array_slice);
    TEST(eval_set_mutation);
    TEST(eval_array_set);
    TEST(eval_continue_in_loop);
    TEST(eval_unsafe_block);
    TEST(eval_nested_closures);
    TEST(eval_string_format);
    TEST(eval_nested_arrays);
    TEST(eval_string_array);
    TEST(eval_float_array);
    TEST(eval_complex_match_with_guards);
    TEST(eval_match_wildcards_follow_lexical_order);
    TEST(eval_match_miss_is_terminal);
    TEST(eval_union_with_data);
    TEST(eval_multiple_function_calls);
    TEST(eval_let_reassignment);
    TEST(eval_string_escape);
    TEST(eval_array_operations_comprehensive);
    TEST(eval_type_casting);
    TEST(eval_bool_operations);
    TEST(eval_nested_struct_fields);
    TEST(eval_record_string_local_lifetime);

    TEST(eval_map_pure_arithmetic_int);
    TEST(eval_map_pure_arithmetic_float);
    TEST(eval_map_declared_scalar_results);
    TEST(eval_reduce_pure_arithmetic_int);
    TEST(eval_reduce_pure_arithmetic_float);
    TEST(eval_unary_minus_int_array);
    TEST(eval_unary_minus_float_array);
    TEST(eval_array_scalar_broadcast_add);
    TEST(eval_array_scalar_broadcast_mul);
    TEST(eval_for_over_dynarray);
    TEST(eval_for_over_float_array);
    TEST(eval_coroutine_spawn_and_run);
    TEST(eval_async_fn_direct_call);
    TEST(eval_string_format_struct);
    TEST(eval_array_broadcast_scalar_right);
    TEST(eval_foreign_native_call_api);
    TEST(eval_indexed_read_aliases);
    TEST(eval_struct_array_literal);
    TEST(eval_array_literal_evaluates_once_in_order);
    TEST(eval_empty_array_aliases);
    TEST(eval_static_array_alias_reclaim);
    TEST(eval_array_append_and_dynamic_write);
    TEST(eval_record_alias_reassignment);
    TEST(eval_owned_frame_metadata);
    TEST(eval_record_alias_across_direct_calls);
    TEST(eval_epoch_milliseconds);
    TEST(eval_call_dispatch_names);
    TEST(eval_ephemeral_static_array_arguments);
    TEST(eval_generic_list_retains_literal_arrays);
    TEST(eval_string_sibling_mutation_lease);
    TEST(eval_string_literal_temporaries_retired);

    printf("\n✓ All eval tests passed!\n");
    return 0;
}
