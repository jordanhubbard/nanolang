/* #1140: I measure live allocator bytes across scalar first-class call batches. */
#define main nano_original_eval_main
#include "test_eval.c"
#undef main
#if defined(__SANITIZE_ADDRESS__)
size_t __sanitizer_get_current_allocated_bytes(void);
#define LIVE_SOURCE "ASan __sanitizer_get_current_allocated_bytes"
static size_t live_bytes(void) { return __sanitizer_get_current_allocated_bytes(); }
#else
#include <malloc.h>
#define LIVE_SOURCE "glibc mallinfo2 uordblks+hblkhd"
static size_t live_bytes(void) { struct mallinfo2 m = mallinfo2(); return m.uordblks + m.hblkhd; }
#endif

static const char *CALLABLE_SRC =
    "fn add_one(x: int) -> int { return (+ x 1) }\n"
    "shadow add_one { assert (== (add_one 1) 2) }\n"
    "fn direct(x: int) -> int { return (add_one x) }\n"
    "shadow direct { assert (== (direct 4) 5) }\n"
    "fn bound(x: int) -> int {\n"
    "  let f: fn(int) -> int = add_one\n"
    "  return (f x)\n"
    "}\n"
    "shadow bound { assert (== (bound 4) 5) }\n"
    "fn pick() -> fn(int) -> int { return add_one }\n"
    "shadow pick { let g: fn(int) -> int = (pick) assert (== (g 2) 3) }\n"
    "fn returned(x: int) -> int {\n"
    "  let g: fn(int) -> int = (pick)\n"
    "  return (g x)\n"
    "}\n"
    "shadow returned { assert (== (returned 4) 5) }\n"
    "fn apply(f: fn(int) -> int, x: int) -> int { return (f x) }\n"
    "shadow apply { assert (== (apply add_one 1) 2) }\n"
    "fn passed(x: int) -> int { return (apply add_one x) }\n"
    "shadow passed { assert (== (passed 4) 5) }\n"
    "fn rec(n: int) -> int {\n"
    "  let f: fn(int) -> int = add_one\n"
    "  if (<= n 0) { return 0 } else { return (f (rec (- n 1))) }\n"
    "}\n"
    "shadow rec { assert (== (rec 3) 3) }\n"
    "fn choose(flag: bool) -> fn(int) -> int {\n"
    "  if flag { let h: fn(int) -> int = add_one\n return h } else { return add_one }\n"
    "}\n"
    "shadow choose { let a: fn(int) -> int = (choose true) let b: fn(int) -> int = (choose false)\n"
    "  assert (== (a 1) 2) assert (== (b 1) 2) }\n"
    "fn escaped(x: int) -> int {\n"
    "  let g: fn(int) -> int = (choose (== (% x 2) 0))\n"
    "  return (g x)\n"
    "}\n"
    "shadow escaped { assert (== (escaped 4) 5) assert (== (escaped 5) 6) }\n"
    "fn blockret(x: int) -> int {\n"
    "  if (>= x 0) { let h: fn(int) -> int = add_one\n return (h x) } else { return 0 }\n"
    "}\n"
    "shadow blockret { assert (== (blockret 4) 5) }\n"
    "fn fwd(f: fn(int) -> int) -> fn(int) -> int { return f }\n"
    "shadow fwd { let g: fn(int) -> int = (fwd add_one) assert (== (g 1) 2) }\n"
    "fn forwarded(x: int) -> int {\n"
    "  let keep: fn(int) -> int = add_one\n"
    "  let g: fn(int) -> int = (fwd keep)\n"
    "  let first: int = (g x)\n"
    "  return (keep (- first 1))\n"
    "}\n"
    "shadow forwarded { assert (== (forwarded 4) 5) }\n"
    "fn pick_maker() -> fn() -> fn(int) -> int { return pick }\n"
    "shadow pick_maker { let m: fn() -> fn(int) -> int = (pick_maker) let g: fn(int) -> int = (m) assert (== (g 1) 2) }\n"
    "fn nested(x: int) -> int {\n"
    "  let m: fn() -> fn(int) -> int = (pick_maker)\n"
    "  let g: fn(int) -> int = (m)\n"
    "  return (g x)\n"
    "}\n"
    "shadow nested { assert (== (nested 4) 5) }\n"
    "fn main() -> int { return 0 }\n";

#define CALLS 5000

static long long batch(RunCtx *ctx, const char *fn, long long *last) {
    int before_syms = ctx->env->symbol_count;
    size_t before = live_bytes();
    for (int i = 0; i < CALLS; i++) {
        Value arg = {.type = VAL_INT, .as.int_val = i};
        if (strcmp(fn, "rec") == 0) arg.as.int_val = i % 4;
        Value r = call_function(fn, &arg, 1, ctx->env);
        if (r.type != VAL_INT || r.as.int_val != (strcmp(fn, "rec") == 0 ? i % 4 : i + 1)) {
            fprintf(stderr, "FAIL %s(%d) returned type %d value %lld\n", fn, i, r.type, r.as.int_val);
            exit(2);
        }
        *last = r.as.int_val;
    }
    if (ctx->env->symbol_count != before_syms) {
        fprintf(stderr, "FAIL %s symbol count %d -> %d\n", fn, before_syms, ctx->env->symbol_count);
        exit(3);
    }
    return (long long)live_bytes() - (long long)before;
}

int main(int argc, char **argv) {
    long long limit = argc > 1 ? atoll(argv[1]) : -1;
    printf("allocator: %s, %d calls per batch\n", LIVE_SOURCE, CALLS);
    size_t base = live_bytes();
    void *volatile probe = malloc(2u << 20);
    memset(probe, 1, 2u << 20); __asm__ volatile("" ::: "memory");
    size_t with = live_bytes();
    free(probe);
    size_t after = live_bytes();
    printf("probe: +%zu then %+lld\n", with - base, (long long)after - (long long)base);
    if (with - base < (2u << 20) || after != base) { fprintf(stderr, "FAIL allocator probe\n"); return 4; }

    static const char *routes[] = {"direct", "bound", "returned", "passed", "rec",
                                   "escaped", "blockret", "forwarded", "nested"};
    int failures = 0;
    for (size_t k = 0; k < sizeof routes / sizeof *routes; k++) {
        RunCtx ctx;
        if (!run_ctx_init(&ctx, CALLABLE_SRC)) { fprintf(stderr, "FAIL source\n"); return 5; }
        long long last = 0;
        long long warm = batch(&ctx, routes[k], &last);
        long long first = batch(&ctx, routes[k], &last);
        long long second = batch(&ctx, routes[k], &last);
        printf("%-9s warm %+lld first %+lld second %+lld bytes\n", routes[k], warm, first, second);
        /* A returned callable is independent of the callee frame and of the
         * named function's own declaration; it keeps identity and signature. */
        Value g = call_function("pick", NULL, 0, ctx.env);
        Value h = call_function("pick", NULL, 0, ctx.env);
        if (g.type != VAL_FUNCTION || h.type != VAL_FUNCTION ||
            strcmp(g.as.function_val.function_name, "add_one") != 0 ||
            g.as.function_val.function_name == h.as.function_val.function_name ||
            !g.as.function_val.signature || g.as.function_val.signature == h.as.function_val.signature ||
            g.as.function_val.signature->param_count != 1 ||
            g.as.function_val.signature->param_types[0] != TYPE_INT ||
            g.as.function_val.signature->return_type != TYPE_INT) {
            fprintf(stderr, "FAIL returned callable identity\n"); return 6;
        }
        Value m = call_function("pick_maker", NULL, 0, ctx.env);
        if (m.type != VAL_FUNCTION || strcmp(m.as.function_val.function_name, "pick") != 0 ||
            !m.as.function_val.signature || m.as.function_val.signature->param_count != 0 ||
            m.as.function_val.signature->return_type != TYPE_FUNCTION ||
            !m.as.function_val.signature->return_fn_sig ||
            m.as.function_val.signature->return_fn_sig->param_count != 1) {
            fprintf(stderr, "FAIL nested returned signature\n"); return 7;
        }
        Value arg = {.type = VAL_INT, .as.int_val = 9};
        Value caller = call_function("add_one", &arg, 1, ctx.env);
        Value through = call_function("apply", (Value[]){g, arg}, 2, ctx.env);
        if (caller.as.int_val != 10 || through.as.int_val != 10 ||
            strcmp(g.as.function_val.function_name, "add_one") != 0) {
            fprintf(stderr, "FAIL caller-owned callable after apply\n"); return 8;
        }
        free(g.as.function_val.function_name); free_function_signature(g.as.function_val.signature);
        free(h.as.function_val.function_name); free_function_signature(h.as.function_val.signature);
        free(m.as.function_val.function_name); free_function_signature(m.as.function_val.signature);
        if (limit >= 0 && (first > limit || second > limit)) failures++;
        run_ctx_free(&ctx);
    }
    if (failures) { fprintf(stderr, "FAIL %d routes exceeded %lld bytes\n", failures, limit); return 1; }
    return 0;
}
