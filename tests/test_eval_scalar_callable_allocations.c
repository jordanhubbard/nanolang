/* #1140: I measure live allocator bytes across scalar first-class call batches. */
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE
#endif
#define main nano_original_eval_main
#include "test_eval.c"
#undef main
#ifndef __has_feature
#define __has_feature(feature) 0
#endif
#if defined(__SANITIZE_ADDRESS__) || __has_feature(address_sanitizer)
size_t __sanitizer_get_current_allocated_bytes(void);
#define LIVE_SOURCE "ASan __sanitizer_get_current_allocated_bytes"
static size_t live_bytes(void) { return __sanitizer_get_current_allocated_bytes(); }
#elif defined(__APPLE__)
#include <malloc/malloc.h>
#define LIVE_SOURCE "Darwin default malloc zone size_in_use"
static size_t live_bytes(void) {
    malloc_statistics_t stats;
    malloc_zone_statistics(malloc_default_zone(), &stats);
    return stats.size_in_use;
}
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
    "fn pick_apply() -> fn(fn(int) -> int, int) -> int { return apply }\n"
    "shadow pick_apply { assert (== ((pick_apply) add_one 4) 5) }\n"
    "fn computed(x: int) -> int { return ((pick_apply) add_one x) }\n"
    "shadow computed { assert (== (computed 4) 5) }\n"
    "fn computed_returned(x: int) -> int { return ((pick_apply) (pick) x) }\n"
    "shadow computed_returned { assert (== (computed_returned 4) 5) }\n"
    "fn computed_borrowed(x: int) -> int {\n"
    "  let keep: fn(int) -> int = add_one\n"
    "  let first: int = ((pick_apply) keep x)\n"
    "  return (keep (- first 1))\n"
    "}\n"
    "shadow computed_borrowed { assert (== (computed_borrowed 4) 5) }\n"
    "fn passed_returned(x: int) -> int { return (apply (pick) x) }\n"
    "shadow passed_returned { assert (== (passed_returned 4) 5) }\n"
    "fn relay() -> fn(int) -> int { return (pick) }\n"
    "shadow relay { let g: fn(int) -> int = (relay) assert (== (g 2) 3) }\n"
    "fn returned_call(x: int) -> int {\n"
    "  let g: fn(int) -> int = (relay)\n"
    "  return (g x)\n"
    "}\n"
    "shadow returned_call { assert (== (returned_call 4) 5) }\n"
    "fn main() -> int { return 0 }\n";

static const char *BUILTIN_SRC =
    "fn increment(x: int) -> int { return (+ x 1) }\n"
    "shadow increment { assert (== (increment 3) 4) }\n"
    "fn even(x: int) -> bool { return (== (% x 2) 0) }\n"
    "shadow even { assert (even 2) assert (not (even 3)) }\n"
    "fn combine(total: int, x: int) -> int { return (+ total x) }\n"
    "shadow combine { assert (== (combine 2 3) 5) }\n"
    "fn mapped(xs: array<int>) -> array<int> { return (map xs increment) }\n"
    "shadow mapped { assert (== (at (mapped [2, 3]) 1) 4) }\n"
    "fn filtered(xs: array<int>) -> array<int> { return (filter xs even) }\n"
    "shadow filtered { assert (== (at (filtered [2, 3]) 0) 2) }\n"
    "fn reduced(xs: array<int>) -> int { return (reduce xs 0 combine) }\n"
    "shadow reduced { assert (== (reduced [2, 3]) 5) }\n"
    "fn borrowed(xs: array<int>, f: fn(int, int) -> int) -> int {\n"
    "  let total: int = (reduce xs 0 f)\n"
    "  return (f total 1)\n"
    "}\n"
    "shadow borrowed { assert (== (borrowed [2, 3] combine) 6) }\n"
    "fn reducer() -> fn(int, int) -> int { return combine }\n"
    "shadow reducer { let f: fn(int, int) -> int = (reducer) assert (== (f 2 3) 5) }\n"
    "fn main() -> int { return 0 }\n";

/* I replay the original routes with a source or host-owned setup record. */
#define FRAME_FUNCTIONS \
    "fn named(shared: int) -> int { return shared }\n" \
    "shadow named { assert (== (named 7) 7) }\n" \
    "fn clean(plain: int) -> int { return plain }\n" \
    "shadow clean { assert (== (clean 7) 7) }\n" \
    "fn indirect() -> int { let action: fn(int) -> int = named return (action 7) }\n" \
    "shadow indirect { assert (== (indirect) 7) }\n" \
    "fn clean_indirect() -> int { let action: fn(int) -> int = clean return (action 7) }\n" \
    "shadow clean_indirect { assert (== (clean_indirect) 7) }\n" \
    "fn main() -> int { return 0 }\n"

static const char *ORIGINAL_FRAME_SRC =
    "struct Item { value: int }\n"
    "let shared: Item = Item { value: 1 }\n"
    FRAME_FUNCTIONS;

#define CALLS 5000

static long long batch(RunCtx *ctx, const char *fn) {
    int before_syms = ctx->env->symbol_count;
    size_t before = live_bytes();
    bool recursive = strcmp(fn, "rec") == 0;
    for (int i = 0; i < CALLS; i++) {
        Value arg = create_int(recursive ? i % 4 : i);
        Value r = call_function(fn, &arg, 1, ctx->env);
        if (r.type != VAL_INT || r.as.int_val != (recursive ? i % 4 : i + 1)) {
            fprintf(stderr, "FAIL %s(%d) returned type %d value %lld\n", fn, i, r.type, r.as.int_val);
            exit(2);
        }
        ASSERT_EQ(ctx->env->symbol_count, before_syms);
    }
    return (long long)live_bytes() - (long long)before;
}

static long long builtin_batch(RunCtx *ctx, const char *name, Value callback) {
    /* I reuse one scalar input. The host owns each returned array. */
    long long numbers[] = {2, 3};
    Array input = {.element_type = VAL_INT, .length = 2, .capacity = 2, .data = numbers};
    Value args[] = {{.type = VAL_ARRAY, .as.array_val = &input}, callback};
    bool mapped = strcmp(name, "mapped") == 0;
    bool filtered = strcmp(name, "filtered") == 0;
    bool borrowed = strcmp(name, "borrowed") == 0;
    int before_syms = ctx->env->symbol_count;
    size_t before = live_bytes();
    for (int i = 0; i < CALLS; i++) {
        Value result = call_function(name, args, borrowed ? 2 : 1, ctx->env);
        ASSERT(!result.is_return);
        if (mapped || filtered) {
            ASSERT_EQ(result.type, VAL_ARRAY);
            Array *output = result.as.array_val;
            ASSERT(output != &input && output->data != numbers);
            ASSERT_EQ(output->element_type, VAL_INT);
            ASSERT_EQ(output->length, mapped ? 2 : 1);
            long long *values = output->data;
            ASSERT_EQ(values[0], mapped ? 3 : 2);
            if (mapped) { ASSERT_EQ(values[1], 4); }
            free(output->data);
            free(output);
        } else {
            ASSERT_EQ(result.type, VAL_INT);
            ASSERT_EQ(result.as.int_val, borrowed ? 6 : 5);
        }
        ASSERT(numbers[0] == 2 && numbers[1] == 3);
        ASSERT_EQ(ctx->env->symbol_count, before_syms);
    }
    return (long long)live_bytes() - (long long)before;
}

static int check_builtin_routes(long long limit) {
    static const char *routes[] = {"mapped", "filtered", "reduced", "borrowed"};
    int failures = 0;
    for (size_t k = 0; k < sizeof routes / sizeof *routes; k++) {
        RunCtx ctx;
        ASSERT(run_ctx_init(&ctx, BUILTIN_SRC));
        Value callback = call_function("reducer", NULL, 0, ctx.env);
        ASSERT_EQ(callback.type, VAL_FUNCTION);
        long long warm = builtin_batch(&ctx, routes[k], callback);
        long long first = builtin_batch(&ctx, routes[k], callback);
        long long second = builtin_batch(&ctx, routes[k], callback);
        printf("%-9s warm %+lld first %+lld second %+lld bytes\n", routes[k], warm, first, second);
        ASSERT(strcmp(callback.as.function_val.function_name, "combine") == 0);
        ASSERT_EQ(callback.as.function_val.signature->param_count, 2);
        free(callback.as.function_val.function_name);
        free_function_signature(callback.as.function_val.signature);
        run_ctx_free(&ctx);
        if (limit >= 0 && (first > limit || second > limit)) failures++;
    }
    return failures;
}

static long long frame_batch(RunCtx *ctx, const char *name, int arity) {
    Value arg = create_int(7);
    int before_syms = ctx->env->symbol_count;
    size_t before = live_bytes();
    for (int i = 0; i < CALLS; i++) {
        Value result = call_function(name, &arg, arity, ctx->env);
        ASSERT_EQ(result.type, VAL_INT);
        ASSERT_EQ(result.as.int_val, 7);
        ASSERT_EQ(ctx->env->symbol_count, before_syms);
    }
    return (long long)live_bytes() - (long long)before;
}

static void seed_frame_record(Environment *env) {
    char *fields[] = {"value"};
    Value value[] = {create_int(1)};
    Value record = create_struct("Item", fields, value, 1);
    env_define_var(env, "shared", TYPE_STRUCT, false, record);
    nl_record_release(record.as.struct_val);
    Symbol *shared = env_get_var(env, "shared");
    shared->struct_type_name = strdup("Item");
}

static const struct {
    const char *name;
    int arity;
} frame_routes[] = {{"clean", 1}, {"named", 1}, {"clean_indirect", 0}, {"indirect", 0}};

static void check_frame_record(Environment *env) {
    Symbol *shared = env_get_var(env, "shared");
    ASSERT_NOT_NULL(shared);
    ASSERT_EQ(shared->value.type, VAL_STRUCT);
    ASSERT_NOT_NULL(shared->struct_type_name);
    ASSERT(strcmp(shared->struct_type_name, "Item") == 0);
}

static int check_frame_routes(long long limit) {
    int failures = 0;
    puts("frame setup: host-owned record");
    for (size_t k = 0; k < sizeof frame_routes / sizeof *frame_routes; k++) {
        RunCtx ctx;
        ASSERT(run_ctx_init(&ctx, FRAME_FUNCTIONS));
        seed_frame_record(ctx.env);
        check_frame_record(ctx.env);
        const char *name = frame_routes[k].name;
        int arity = frame_routes[k].arity;
        long long warm = frame_batch(&ctx, name, arity);
        long long first = frame_batch(&ctx, name, arity);
        long long second = frame_batch(&ctx, name, arity);
        printf("%-14s warm %+lld first %+lld second %+lld bytes\n", name, warm, first, second);
        run_ctx_free(&ctx);
        if (limit >= 0 && (first > limit || second > limit)) failures++;
    }
    return failures;
}

static int replay_original_frame_routes(long long limit) {
    RunCtx ctx;
    ASSERT(run_ctx_init(&ctx, ORIGINAL_FRAME_SRC));
    check_frame_record(ctx.env);
    puts("frame setup: original source record");
    Value arg = create_int(7);
    for (int i = 0; i < 100; i++) {
        Value clean = call_function("clean", &arg, 1, ctx.env);
        Value named = call_function("named", &arg, 1, ctx.env);
        ASSERT_EQ(clean.type, VAL_INT);
        ASSERT_EQ(named.type, VAL_INT);
        ASSERT_EQ(clean.as.int_val, 7);
        ASSERT_EQ(named.as.int_val, 7);
    }
    int failed = 0;
    for (int batch_number = 1; batch_number <= 2; batch_number++) {
        for (size_t k = 0; k < sizeof frame_routes / sizeof *frame_routes; k++) {
            long long delta = frame_batch(&ctx, frame_routes[k].name, frame_routes[k].arity);
            printf("%-14s batch %d %+lld bytes\n", frame_routes[k].name, batch_number, delta);
            if (limit >= 0 && delta > limit) failed = 1;
        }
    }
    run_ctx_free(&ctx);
    fflush(stdout);
    return failed;
}

static int check_record_temporaries(long long limit) {
    RunCtx ctx;
    ASSERT(run_ctx_init(&ctx,
        "struct Item { value: int, label: string }\n"
        "struct Box { item: Item }\n"
        "let shared: Item = Item { value: 7, label: \"café\" }\n"
        "let copied: Item = (cond (false Item { value: 0, label: \"\" }) (else shared))\n"
        "let fresh: Item = (cond (true Item { value: 7, label: \"café\" }) (else shared))\n"
        "fn projected() -> int { return (Box { item: Item { value: 7, label: \"\" } }).item.value }\n"
        "shadow projected { assert (== (projected) 7) }\n"
        "fn selected(flag: bool) -> int {\n"
        "  return (cond (flag (Item { value: 7, label: \"\" }).value) (else shared.value))\n"
        "}\n"
        "shadow selected { assert (== (selected true) 7) assert (== (selected false) 7) }\n"
        "fn returned_record() -> Box { return Box { item: Item { value: 7, label: \"café\" } } }\n"
        "shadow returned_record { assert (== (returned_record).item.value 7) }\n"
        "fn spread_record() -> Item { return {..Item { value: 0, label: \"café\" }, value: 7} }\n"
        "shadow spread_record { assert (== (spread_record).value 7) }\n"
        "fn main() -> int { return 0 }\n"));
    Value shared = env_get_var(ctx.env, "shared")->value;
    Value copied = env_get_var(ctx.env, "copied")->value;
    ASSERT(shared.as.struct_val != copied.as.struct_val);
    Value shared_label = eval_test_record_field(shared, "label");
    Value copied_label = eval_test_record_field(copied, "label");
    ASSERT(shared_label.as.string_val != copied_label.as.string_val);
    ASSERT(strcmp(shared_label.as.string_val, "café") == 0);
    ASSERT(strcmp(copied_label.as.string_val, "café") == 0);
    Value fresh = env_get_var(ctx.env, "fresh")->value;
    ASSERT_EQ(eval_test_record_field(fresh, "value").as.int_val, 7);
    ASSERT(strcmp(eval_test_record_field(fresh, "label").as.string_val, "café") == 0);
    Value spread = call_function("spread_record", NULL, 0, ctx.env);
    ASSERT_EQ(eval_test_record_field(spread, "value").as.int_val, 7);
    ASSERT(strcmp(eval_test_record_field(spread, "label").as.string_val, "café") == 0);
    nl_record_release(spread.as.struct_val);

    Value first = call_function("returned_record", NULL, 0, ctx.env);
    Value second = call_function("returned_record", NULL, 0, ctx.env);
    ASSERT(first.as.struct_val != second.as.struct_val);
    ASSERT(eval_test_record_field(first, "item").as.struct_val !=
           eval_test_record_field(second, "item").as.struct_val);
    nl_record_release(first.as.struct_val);
    nl_record_release(second.as.struct_val);

    int failed = 0;
    const struct { const char *name; int arity; bool returns_record; } routes[] = {
        {"projected", 0, false}, {"selected", 1, false}, {"returned_record", 0, true}
    };
    for (int batch_number = 1; batch_number <= 2; batch_number++) {
        for (size_t route = 0; route < sizeof routes / sizeof *routes; route++) {
            int symbols = ctx.env->symbol_count;
            size_t before = live_bytes();
            for (int i = 0; i < CALLS; i++) {
                Value flag = create_bool(i % 2 == 0);
                Value result = call_function(routes[route].name, &flag, routes[route].arity, ctx.env);
                ASSERT_EQ(ctx.env->symbol_count, symbols);
                if (routes[route].returns_record) {
                    Value item = eval_test_record_field(result, "item");
                    Value value = eval_test_record_field(item, "value");
                    Value label = eval_test_record_field(item, "label");
                    ASSERT_EQ(value.type, VAL_INT);
                    ASSERT_EQ(value.as.int_val, 7);
                    ASSERT_EQ(label.type, VAL_STRING);
                    ASSERT(strcmp(label.as.string_val, "café") == 0);
                    nl_record_release(result.as.struct_val);
                } else {
                    ASSERT_EQ(result.type, VAL_INT);
                    ASSERT_EQ(result.as.int_val, 7);
                }
            }
            long long delta = (long long)live_bytes() - (long long)before;
            printf("%-15s batch %d %+lld bytes\n", routes[route].name, batch_number, delta);
            if (limit >= 0 && delta > limit) failed = 1;
        }
    }
    ASSERT(env_get_var(ctx.env, "shared")->value.as.struct_val == shared.as.struct_val);
    ASSERT(strcmp(shared_label.as.string_val, "café") == 0);
    run_ctx_free(&ctx);
    fflush(stdout);
    return failed;
}

static int check_record_for_in(long long limit) {
    RunCtx ctx;
    ASSERT(run_ctx_init(&ctx,
        "struct Point { x: int }\n"
        "struct Item { value: int, label: string }\n"
        "struct Box { item: Item }\n"
        "let points: array<Point> = [Point { x: 42 }, Point { x: 7 }]\n"
        "let boxes: array<Box> = [\n"
        "  Box { item: Item { value: 10, label: \"alpha\" } },\n"
        "  Box { item: Item { value: 32, label: \"beta\" } }\n"
        "]\n"
        "fn sum_points(xs: array<Point>) -> int {\n"
        "  let mut total: int = 0\n"
        "  for p in xs { set total (+ total p.x) }\n"
        "  return total\n"
        "}\n"
        "shadow sum_points { assert (== (sum_points points) 49) }\n"
        "fn sum_boxes(xs: array<Box>) -> int {\n"
        "  let mut total: int = 0\n"
        "  for b in xs {\n"
        "    if (== b.item.value 0) { continue }\n"
        "    set total (+ total b.item.value)\n"
        "    if (> total 100) { break }\n"
        "  }\n"
        "  return total\n"
        "}\n"
        "shadow sum_boxes { assert (== (sum_boxes boxes) 42) }\n"
        "fn find_box(xs: array<Box>) -> Box {\n"
        "  for b in xs {\n"
        "    if (== b.item.value 32) { return b }\n"
        "  }\n"
        "  return Box { item: Item { value: 0, label: \"\" } }\n"
        "}\n"
        "shadow find_box { assert (== (find_box boxes).item.value 32) }\n"
        "fn find_item(xs: array<Box>) -> Item {\n"
        "  for b in xs {\n"
        "    if (== b.item.value 32) { return b.item }\n"
        "  }\n"
        "  return Item { value: 0, label: \"\" }\n"
        "}\n"
        "shadow find_item { assert (== (find_item boxes).value 32) }\n"
        "let orig_box: Box = Box { item: Item { value: 10, label: \"alpha\" } }\n"
        "let alt_box: Box = Box { item: Item { value: 99, label: \"mut\" } }\n"
        "fn mutate_slot(xs: array<Box>) -> int {\n"
        "  let mut total: int = 0\n"
        "  for b in xs {\n"
        "    (array_set xs 0 alt_box)\n"
        "    set total (+ total b.item.value)\n"
        "  }\n"
        "  (array_set xs 0 orig_box)\n"
        "  return total\n"
        "}\n"
        "shadow mutate_slot { assert (== (mutate_slot boxes) 42) }\n"
        "fn main() -> int { return 0 }\n"));

    Value points_val = env_get_var(ctx.env, "points")->value;
    Value boxes_val = env_get_var(ctx.env, "boxes")->value;

    /* Build a dynamic array of Box records to exercise ELEM_STRUCT iteration too. */
    DynArray *dyn_boxes = dyn_array_new(ELEM_STRUCT);
    ASSERT_NOT_NULL(dyn_boxes);
    Array *static_boxes = boxes_val.as.array_val;
    for (int i = 0; i < static_boxes->length; i++) {
        StructValue *sv = ((StructValue **)static_boxes->data)[i];
        Value copy = nl_record_copy(sv);
        StructValue *copy_ptr = copy.as.struct_val;
        dyn_array_push_struct(dyn_boxes, &copy_ptr, sizeof(StructValue *));
    }
    Value dyn_boxes_val;
    memset(&dyn_boxes_val, 0, sizeof dyn_boxes_val);
    dyn_boxes_val.type = VAL_DYN_ARRAY;
    dyn_boxes_val.as.dyn_array_val = dyn_boxes;

    enum { RET_INT, RET_BOX, RET_ITEM };
    const struct {
        const char *label;
        const char *fn;
        Value arg;
        int ret_kind;
        long long expected;
    } routes[] = {
        {"for_points",      "sum_points",      points_val,    RET_INT,  49},
        {"for_boxes",       "sum_boxes",       boxes_val,     RET_INT,  42},
        {"for_find_box",    "find_box",        boxes_val,     RET_BOX,  32},
        {"for_find_item",   "find_item",       boxes_val,     RET_ITEM, 32},
        {"for_mut_slot",    "mutate_slot",     boxes_val,     RET_INT,  42},
        {"dyn_for_boxes",   "sum_boxes",       dyn_boxes_val, RET_INT,  42},
        {"dyn_find_box",    "find_box",        dyn_boxes_val, RET_BOX,  32},
        {"dyn_find_item",   "find_item",       dyn_boxes_val, RET_ITEM, 32},
    };

    int failed = 0;
    for (int batch_number = 1; batch_number <= 2; batch_number++) {
        for (size_t r = 0; r < sizeof routes / sizeof *routes; r++) {
            int symbols = ctx.env->symbol_count;
            size_t before = live_bytes();
            for (int i = 0; i < CALLS; i++) {
                Value arg = routes[r].arg;
                Value result = call_function(routes[r].fn, &arg, 1, ctx.env);
                ASSERT_EQ(ctx.env->symbol_count, symbols);
                if (routes[r].ret_kind == RET_INT) {
                    ASSERT_EQ(result.type, VAL_INT);
                    ASSERT_EQ(result.as.int_val, routes[r].expected);
                } else if (routes[r].ret_kind == RET_BOX) {
                    ASSERT_EQ(result.type, VAL_STRUCT);
                    Value item = eval_test_record_field(result, "item");
                    ASSERT_EQ(eval_test_record_field(item, "value").as.int_val, routes[r].expected);
                    ASSERT(strcmp(eval_test_record_field(item, "label").as.string_val, "beta") == 0);
                    nl_record_release(result.as.struct_val);
                } else {
                    ASSERT_EQ(result.type, VAL_STRUCT);
                    ASSERT_EQ(eval_test_record_field(result, "value").as.int_val, routes[r].expected);
                    ASSERT(strcmp(eval_test_record_field(result, "label").as.string_val, "beta") == 0);
                    nl_record_release(result.as.struct_val);
                }
            }
            long long delta = (long long)live_bytes() - (long long)before;
            printf("%-15s batch %d %+lld bytes\n", routes[r].label, batch_number, delta);
            if (limit >= 0 && delta > limit) failed = 1;
        }
    }

    for (int64_t i = 0; i < dyn_array_length(dyn_boxes); i++) {
        void *raw = dyn_array_get_struct(dyn_boxes, i);
        if (raw) nl_record_release(*(StructValue **)raw);
    }
    gc_release(dyn_boxes);
    run_ctx_free(&ctx);
    fflush(stdout);
    return failed;
}

int main(int argc, char **argv) {
    long long limit = argc > 1 ? atoll(argv[1]) : -1;
    bool original_frame = argc > 2 && strcmp(argv[2], "--original-frame") == 0;
    printf("allocator: %s, %d calls per batch\n", LIVE_SOURCE, CALLS);
    size_t base = live_bytes();
    const size_t probe_size = 2u << 20;
    volatile unsigned char *probe = malloc(probe_size);
    ASSERT_NOT_NULL(probe);
    probe[0] = 1;
    probe[probe_size - 1] = 2;
    size_t with = live_bytes();
    free((void *)probe);
    size_t after = live_bytes();
    printf("probe: %+lld then %+lld\n",
           (long long)with - (long long)base, (long long)after - (long long)base);
    if (with < base || with - base < probe_size || after != base) {
        fprintf(stderr, "FAIL allocator probe\n");
        return 4;
    }
    if (original_frame) return replay_original_frame_routes(limit);
    if (argc > 2 && strcmp(argv[2], "--record-temporaries") == 0)
        return check_record_temporaries(limit);
    if (argc > 2 && strcmp(argv[2], "--record-for-in") == 0)
        return check_record_for_in(limit);

    static const char *routes[] = {"direct", "bound", "returned", "passed", "rec",
                                   "escaped", "blockret", "forwarded", "nested",
                                   "computed", "computed_returned", "computed_borrowed",
                                   "passed_returned", "returned_call"};
    int failures = 0;
    for (size_t k = 0; k < sizeof routes / sizeof *routes; k++) {
        RunCtx ctx;
        if (!run_ctx_init(&ctx, CALLABLE_SRC)) { fprintf(stderr, "FAIL source\n"); return 5; }
        long long warm = batch(&ctx, routes[k]);
        long long first = batch(&ctx, routes[k]);
        long long second = batch(&ctx, routes[k]);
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
    failures += check_builtin_routes(limit);
    failures += check_frame_routes(limit);
    fflush(stdout);
    if (failures) { fprintf(stderr, "FAIL %d routes exceeded %lld bytes\n", failures, limit); return 1; }
    return 0;
}
