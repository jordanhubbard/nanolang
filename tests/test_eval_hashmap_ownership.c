/* I observe map destruction at the environment boundary, before process exit. */
#define main original_eval_suite_main
#include "test_eval.c"
#undef main
#include "../src/eval/eval_hashmap.h"
#include "../src/eval/call_context.h"
#include "../src/eval/carrier_runtime.h"
#include <stddef.h>

static const char *map_source =
    "struct Box { item: HashMap<string, int> } "
    "union Packet { Data { item: HashMap<string, int> } } "
    "fn make_map() -> HashMap<string, int> { let m: HashMap<string, int> = (map_new) (map_put m \"key\" 7) return m } "
    "shadow make_map { let m = (make_map) assert (== (map_get m \"key\") 7) } "
    "fn read_map(m: HashMap<string, int>) -> int { return (map_get m \"key\") } "
    "shadow read_map { assert (== (read_map (make_map)) 7) } "
    "fn identity_map(m: HashMap<string, int>) -> HashMap<string, int> { return m } "
    "shadow identity_map { assert (== (read_map (identity_map (make_map))) 7) } "
    "fn keep_map(m: HashMap<string, int>) -> bool { return (> (read_map m) 0) } "
    "shadow keep_map { assert (keep_map (make_map)) } "
    "fn sum_map(n: int, m: HashMap<string, int>) -> int { return (+ n (read_map m)) } "
    "shadow sum_map { assert (== (sum_map 1 (make_map)) 8) } "
    "fn box_map() -> Box { return Box { item: (make_map) } } "
    "shadow box_map { assert (== (read_map (box_map).item) 7) } "
    "fn array_maps() -> array<HashMap<string, int>> { let m = (make_map) return [m, m] } "
    "shadow array_maps { assert (== (read_map (at (array_maps) 1)) 7) } "
    "fn tuple_maps() -> (HashMap<string, int>, HashMap<string, int>) { let m = (make_map) return (m, m) } "
    "shadow tuple_maps { assert (== (read_map (tuple_maps).0) 7) } "
    "fn union_map() -> Packet { return Packet.Data { item: (make_map) } } "
    "shadow union_map { let p = (union_map) let n: int = match p { Data(v) => (read_map v.item) } assert (== n 7) } "
    "fn local_maps() -> int { let m = (make_map) let alias = m "
    "let xs: array<HashMap<string, int>> = (array_new 2 alias) (array_push xs m) (array_set xs 0 m) "
    "let cut = (array_slice xs 0 2) let mapped = (map cut identity_map) let kept = (filter mapped keep_map) "
    "let b = Box { item: alias } let t = (m, alias) "
    "assert (== (read_map b.item) 7) assert (== (read_map t.1) 7) "
    "let mut total: int = 0 for item in kept { set total (+ total (read_map item)) } "
    "assert (array_contains kept m) assert (== (array_index_of kept m) 0) "
    "let rev = (array_reverse kept) let sorted = (array_sort kept) "
    "assert (== (array_length rev) 2) assert (== (array_length sorted) 2) "
    "assert (== total 14) return (reduce kept 0 sum_map) } "
    "shadow local_maps { assert (== (local_maps) 14) } "
    "fn number_map(n: int) -> HashMap<string, int> { return (make_map) } "
    "shadow number_map { assert (== (read_map (number_map 1)) 7) } "
    "fn dynamic_maps() -> array<HashMap<string, int>> { let numbers = (array_reverse [1, 2]) return (map numbers number_map) } "
    "shadow dynamic_maps { assert (== (read_map (at (dynamic_maps) 1)) 7) } "
    "fn mixed_maps(xs: array<HashMap<string, int>>) -> array<HashMap<string, int>> { return [(at xs 0), (make_map)] } "
    "shadow mixed_maps { let m = (make_map) assert (== (read_map (at (mixed_maps [m]) 1)) 7) } "
    "fn push_maps(target: array<HashMap<string, int>>, borrowed: array<HashMap<string, int>>, fresh_first: bool) -> int { "
    "if fresh_first { (array_push target (make_map)) (array_push target (at borrowed 0)) } "
    "else { (array_push target (at borrowed 0)) (array_push target (make_map)) } return (array_length target) } "
    "shadow push_maps { let m = (make_map) let target: array<HashMap<string, int>> = [] assert (== (push_maps target [m] true) 2) } "
    "fn owned_push(borrowed: array<HashMap<string, int>>, fresh_first: bool) -> int { let target: array<HashMap<string, int>> = [] return (push_maps target borrowed fresh_first) } "
    "shadow owned_push { let m = (make_map) assert (== (owned_push [m] false) 2) } "
    "fn map_callback(n: int) -> HashMap<string, int> { return (make_map) } "
    "shadow map_callback { assert (== (read_map (map_callback 7)) 7) } "
    "fn nested_callback(n: int) -> Packet { return (union_map) } "
    "shadow nested_callback { let p = (nested_callback 7) let n: int = match p { Data(v) => (read_map v.item) } assert (== n 7) } "
    "fn integer_bits(n: int) -> int { return n } shadow integer_bits { assert (== (integer_bits 3) 3) } "
    "fn main() -> int { return 0 } shadow main { assert (== (main) 0) }";

static bool map_ctx_init(RunCtx *ctx, const char *source) {
    memset(ctx, 0, sizeof *ctx); ctx->tokens = tokenize(source, &ctx->token_count);
    if (!ctx->tokens) return false;
    ctx->program = parse_program(ctx->tokens, ctx->token_count); if (!ctx->program) return false;
    clear_module_cache(); ctx->env = create_environment(); typecheck_set_current_file("<map-owner>");
    return type_check(ctx->program, ctx->env) && run_program(ctx->program, ctx->env);
}

static void assert_map(NLHashMapCore *map) {
    ASSERT_NOT_NULL(map);
    Value key = create_void(); key.type = VAL_STRING; key.as.string_val = "key";
    bool found = false; int64_t slot = eval_hm_find_slot(map, &key, &found);
    ASSERT(found); ASSERT(slot >= 0); ASSERT_EQ(map->entries[slot].value.i, 7);
}

static void original_maps(void) {
    size_t before = eval_hm_freed_count();
    test_eval_hashmap_operations(); test_eval_hashmap_has_and_remove();
    ASSERT_EQ(eval_hm_freed_count() - before, 2);
}

static void managed_maps(void) {
    RunCtx ctx; ASSERT(map_ctx_init(&ctx, map_source));
    size_t before = eval_hm_freed_count();
    Value result = call_function("local_maps", NULL, 0, ctx.env);
    ASSERT_EQ(result.type, VAL_INT); ASSERT_EQ(result.as.int_val, 14);
    ASSERT_EQ(eval_hm_freed_count() - before, 0);
    run_ctx_free(&ctx); ASSERT_EQ(eval_hm_freed_count() - before, 1);
}

static void returned_maps(void) {
    RunCtx ctx; ASSERT(map_ctx_init(&ctx, map_source));
    const char *names[] = {"make_map", "box_map", "array_maps", "tuple_maps", "union_map"};
    Value roots[5]; NLHashMapCore *maps[5]; size_t before = eval_hm_freed_count();
    for (int i = 0; i < 5; ++i) {
        roots[i] = call_function(names[i], NULL, 0, ctx.env); Value leaf = roots[i];
        if (i == 1) leaf = roots[i].as.struct_val->field_values[0];
        if (i == 2) {
            ASSERT_EQ(roots[i].as.array_val->element_type, VAL_INT);
            ASSERT_EQ(roots[i].as.array_val->length, 2);
            ASSERT_EQ(((long long *)roots[i].as.array_val->data)[0], ((long long *)roots[i].as.array_val->data)[1]);
            leaf = create_int(((long long *)roots[i].as.array_val->data)[0]);
        }
        if (i == 3) leaf = roots[i].as.tuple_val->elements[0];
        if (i == 4) leaf = roots[i].as.union_val->field_values[0];
        ASSERT_EQ(leaf.type, VAL_INT); maps[i] = (NLHashMapCore *)(intptr_t)leaf.as.int_val;
        assert_map(maps[i]);
        if (i == 0) { Value r = call_function("read_map", &leaf, 1, ctx.env); ASSERT_EQ(r.as.int_val, 7); }
    }
    run_ctx_free(&ctx); ASSERT_EQ(eval_hm_freed_count() - before, 0);
    for (int i = 0; i < 5; ++i) { assert_map(maps[i]); eval_hm_free(maps[i]); }
    ASSERT_EQ(eval_hm_freed_count() - before, 5);
    StructValue *b = roots[1].as.struct_val; release_struct_carrier_names(b); free(b->field_values); free(b);
    free(roots[2].as.array_val->data); free(roots[2].as.array_val);
    free(roots[3].as.tuple_val->elements); free(roots[3].as.tuple_val);
    UnionValue *u = roots[4].as.union_val;
    for (int i = 0; i < u->field_count; ++i) free(u->field_names[i]);
    free(u->field_names); free(u->field_values); free(u->union_name); free(u->variant_name); free(u);
}

static void dynamic_map_outputs(void) {
    RunCtx ctx; ASSERT(map_ctx_init(&ctx, map_source)); size_t before = eval_hm_freed_count();
    Value result = call_function("dynamic_maps", NULL, 0, ctx.env);
    ASSERT_EQ(result.type, VAL_ARRAY); ASSERT_EQ(result.as.array_val->element_type, VAL_INT);
    ASSERT_EQ(result.as.array_val->length, 2); run_ctx_free(&ctx);
    ASSERT_EQ(eval_hm_freed_count() - before, 0);
    for (int i = 0; i < 2; ++i) {
        NLHashMapCore *map = (NLHashMapCore *)(intptr_t)((long long *)result.as.array_val->data)[i];
        assert_map(map); eval_hm_free(map);
    }
    ASSERT_EQ(eval_hm_freed_count() - before, 2); free(result.as.array_val->data); free(result.as.array_val);
}

static void mixed_map_output(void) {
    RunCtx ctx; ASSERT(map_ctx_init(&ctx, map_source));
    Value borrowed = call_function("make_map", NULL, 0, ctx.env);
    Value input = create_array(VAL_INT, 1, 1); ((long long *)input.as.array_val->data)[0] = borrowed.as.int_val;
    Value result = call_function("mixed_maps", &input, 1, ctx.env);
    ASSERT_EQ(result.type, VAL_ARRAY); ASSERT_EQ(result.as.array_val->element_type, VAL_INT);
    size_t before = eval_hm_freed_count(); run_ctx_free(&ctx);
    ASSERT_EQ(eval_hm_freed_count() - before, 0);
    for (int i = 0; i < 2; ++i) {
        NLHashMapCore *map = (NLHashMapCore *)(intptr_t)((long long *)result.as.array_val->data)[i];
        assert_map(map); eval_hm_free(map);
    }
    ASSERT_EQ(eval_hm_freed_count() - before, 2);
    free(result.as.array_val->data); free(result.as.array_val); free(input.as.array_val->data); free(input.as.array_val);
}

static void pushed_maps(bool owned, bool fresh_first) {
    RunCtx ctx; ASSERT(map_ctx_init(&ctx, map_source));
    Value borrowed = call_function("make_map", NULL, 0, ctx.env);
    Value input = create_array(VAL_INT, 1, 1); ((long long *)input.as.array_val->data)[0] = borrowed.as.int_val;
    Value target = create_array(VAL_INT, 0, 0);
    Value args[] = {target, input, create_bool(fresh_first)};
    Value owned_args[] = {input, create_bool(fresh_first)};
    Value result = call_function(owned ? "owned_push" : "push_maps", owned ? owned_args : args, owned ? 2 : 3, ctx.env);
    ASSERT_EQ(result.type, VAL_INT); ASSERT_EQ(result.as.int_val, 2);
    size_t before = eval_hm_freed_count(); run_ctx_free(&ctx);
    ASSERT_EQ(eval_hm_freed_count() - before, owned ? 1 : 0);
    if (!owned) {
        ASSERT_EQ(target.as.array_val->element_type, VAL_INT);
        NLHashMapCore *fresh = (NLHashMapCore *)(intptr_t)((long long *)target.as.array_val->data)[fresh_first ? 0 : 1];
        assert_map(fresh); eval_hm_free(fresh);
    }
    assert_map((NLHashMapCore *)(intptr_t)borrowed.as.int_val); eval_hm_free((NLHashMapCore *)(intptr_t)borrowed.as.int_val);
    free(input.as.array_val->data); free(input.as.array_val); free(target.as.array_val->data); free(target.as.array_val);
}

static void c_result_map(bool chained) {
    RunCtx ctx; ASSERT(map_ctx_init(&ctx, map_source));
    char *fields[] = {"value"}; Value seven = create_int(7);
    Value input = create_union("Boundary", 0, "Ok", fields, &seven, 1);
    Value callback = create_void(); callback.type = VAL_FUNCTION;
    callback.as.function_val.function_name = chained ? "nested_callback" : "map_callback";
    Value args[] = {input, callback};
    Value result = chained ? builtin_result_and_then(args, ctx.env) : builtin_result_map(args, ctx.env);
    ASSERT_EQ(result.type, VAL_UNION); Value map = result.as.union_val->field_values[0]; ASSERT_EQ(map.type, VAL_INT);
    size_t before = eval_hm_freed_count(); run_ctx_free(&ctx); ASSERT_EQ(eval_hm_freed_count() - before, 0);
    assert_map((NLHashMapCore *)(intptr_t)map.as.int_val); eval_hm_free((NLHashMapCore *)(intptr_t)map.as.int_val);
    Value roots[] = {input, result};
    for (int i = 0; i < 2; ++i) {
        UnionValue *u = roots[i].as.union_val;
        for (int j = 0; j < u->field_count; ++j) free(u->field_names[j]);
        free(u->field_names); free(u->field_values); free(u->union_name); free(u->variant_name); free(u);
    }
}

static void borrowed_and_opaque(void) {
    RunCtx ctx; ASSERT(map_ctx_init(&ctx, map_source));
    Value owned = eval_call_function_internal("make_map", NULL, 0, ctx.env);
    ASSERT_EQ(owned.type, VAL_HASHMAP); ASSERT(env_journal_owns(ctx.env, owned));
    Value bits = create_int(owned.as.int_val), r = call_function("integer_bits", &bits, 1, ctx.env);
    ASSERT_EQ(r.type, VAL_INT); ASSERT_EQ(r.as.int_val, bits.as.int_val);
    env_export_shadow_value(ctx.env, bits); ASSERT(env_journal_owns(ctx.env, owned));
    Value integers = create_array(VAL_INT, 1, 1); ((long long *)integers.as.array_val->data)[0] = bits.as.int_val;
    env_register_shadow_array(ctx.env, integers.as.array_val); env_export_c_value(ctx.env, &integers);
    ASSERT(env_journal_owns(ctx.env, owned)); free(integers.as.array_val->data); free(integers.as.array_val);
    Environment *other = create_environment(); env_share_value_graph(ctx.env, other, bits);
    ASSERT(!env_journal_owns(other, owned)); free_environment(other);
    size_t before = eval_hm_freed_count(); run_ctx_free(&ctx); ASSERT_EQ(eval_hm_freed_count() - before, 1);

    ASSERT(map_ctx_init(&ctx, map_source));
    NLHashMapCore *map = eval_hm_alloc(NL_HM_KEY_STRING, NL_HM_VAL_INT, 16);
    Value key = create_void(); key.type = VAL_STRING; key.as.string_val = "key";
    bool found; int64_t slot = eval_hm_find_slot(map, &key, &found);
    map->entries[slot].state = 1; map->entries[slot].key.s = strdup("key"); map->entries[slot].value.i = 7; map->size = 1;
    bits = create_int((long long)(intptr_t)map); before = eval_hm_freed_count();
    r = call_function("read_map", &bits, 1, ctx.env); ASSERT_EQ(r.as.int_val, 7);
    run_ctx_free(&ctx); ASSERT_EQ(eval_hm_freed_count() - before, 0); assert_map(map); eval_hm_free(map);
}

static void shared_map(bool reverse) {
    RunCtx ctx; ASSERT(map_ctx_init(&ctx, map_source)); Environment *b = create_environment();
    Value map = eval_call_function_internal("make_map", NULL, 0, ctx.env);
    env_share_value_graph(ctx.env, b, map); ASSERT(env_journal_owns(b, map));
    size_t before = eval_hm_freed_count();
    if (reverse) free_environment(b); else run_ctx_free(&ctx);
    ASSERT_EQ(eval_hm_freed_count() - before, 0); assert_map((NLHashMapCore *)(intptr_t)map.as.int_val);
    if (reverse) run_ctx_free(&ctx); else free_environment(b);
    ASSERT_EQ(eval_hm_freed_count() - before, 1);
}

static void explicit_free_and_outputs(void) {
    const char *source =
        "fn exercise() -> int { let m: HashMap<int, string> = (map_new) let alias = m "
        "let mut i: int = 0 while (< i 100) { (map_put alias i \"item\") set i (+ i 1) } "
        "(map_put m 4 \"replacement\") (map_remove m 7) "
        "let keys = (map_keys m) let vals = (map_values m) let text = (map_get m 4) "
        "(map_clear alias) (map_clear m) (map_put alias 4 \"later\") (map_free m) "
        "assert (== text \"replacement\") assert (== (array_length keys) 99) "
        "assert (== (array_length vals) 99) assert (> (str_length (at vals 0)) 0) return 99 } "
        "shadow exercise { assert (== (exercise) 99) } fn main() -> int { return 0 } shadow main { assert (== (main) 0) }";
    for (int private = 0; private < 2; ++private) {
        RunCtx ctx; ASSERT(map_ctx_init(&ctx, source)); if (private) ASSERT(env_carrier_enable(ctx.env));
        size_t before = eval_hm_freed_count(); Value r = call_function("exercise", NULL, 0, ctx.env);
        ASSERT_EQ(r.as.int_val, 99); ASSERT_EQ(eval_hm_freed_count() - before, 1);
        run_ctx_free(&ctx); ASSERT_EQ(eval_hm_freed_count() - before, 1);
    }
}

static void global_maps(bool exported) {
    RunCtx ctx; ASSERT(map_ctx_init(&ctx,
        "let shared: HashMap<string, int> = (map_new) "
        "fn touch() -> int { (map_put shared \"key\" 7) return (map_get shared \"key\") } "
        "shadow touch { assert (== (touch) 7) } "
        "fn get_shared() -> HashMap<string, int> { return shared } "
        "shadow get_shared { assert (== (map_get (get_shared) \"key\") 7) } "
        "fn main() -> int { return 0 } shadow main { assert (== (main) 0) }"));
    Value r = call_function("touch", NULL, 0, ctx.env); ASSERT_EQ(r.as.int_val, 7);
    Value map = exported ? call_function("get_shared", NULL, 0, ctx.env) : create_void();
    size_t before = eval_hm_freed_count(); run_ctx_free(&ctx);
    ASSERT_EQ(eval_hm_freed_count() - before, exported ? 0 : 1);
    if (exported) { ASSERT_EQ(map.type, VAL_INT); assert_map((NLHashMapCore *)(intptr_t)map.as.int_val); eval_hm_free((NLHashMapCore *)(intptr_t)map.as.int_val); }
}

static void foreign_null_map(bool argument) {
    RunCtx owner, caller; ASSERT(map_ctx_init(&owner, map_source)); ASSERT(map_ctx_init(&caller, map_source));
    ASTNode call = {.type = AST_CALL}; call.as.call.name = "make_map";
    ASTNode input = {.type = AST_IDENTIFIER}; input.as.identifier = "held";
    ASTNode param = {.type = AST_IDENTIFIER}; param.as.identifier = "arg";
    ASTNode set = {.type = AST_SET}; set.as.set.name = "saved_map"; set.as.set.value = &param;
    ASTNode seven = {.type = AST_NUMBER}; seven.as.number = 7;
    ASTNode *statements[] = {&set, &seven}; ASTNode block = {.type = AST_BLOCK};
    block.as.block.statements = statements; block.as.block.count = 2;
    Value map = create_void();
    if (argument) {
        map = eval_call_function_internal("make_map", NULL, 0, caller.env);
        env_define_var(caller.env, "held", TYPE_HASHMAP, false, map);
        env_define_var(owner.env, "saved_map", TYPE_HASHMAP, true, create_void());
    }
    ASTNode *bodies[] = {argument ? &block : &call}; char *names[] = {"ask"}, *params[] = {"arg"}; int counts[] = {argument ? 1 : 0};
    EffectHandlerFrame frame = {.effect_name = "Transfer", .handler_bodies = bodies,
        .handler_op_names = names, .handler_param_names = params, .handler_param_counts = counts, .handler_count = 1, .env = owner.env};
    ASTNode perform = {.type = AST_EFFECT_OP}; perform.as.effect_op.effect_name = "Transfer"; perform.as.effect_op.op_name = "ask";
    ASTNode *args[] = {&input}; perform.as.effect_op.args = args; perform.as.effect_op.arg_count = counts[0];
    nl_effect_frame_push(&frame); Value result = repl_eval_node(&perform, caller.env); nl_effect_frame_pop();
    ASSERT_EQ(result.type, VAL_INT);
    size_t before = eval_hm_freed_count();
    if (argument) {
        ASSERT(env_journal_owns(owner.env, map));
        run_ctx_free(&caller); ASSERT_EQ(eval_hm_freed_count() - before, 0);
        Value saved = env_get_var(owner.env, "saved_map")->value;
        assert_map((NLHashMapCore *)(intptr_t)saved.as.int_val);
        run_ctx_free(&owner); ASSERT_EQ(eval_hm_freed_count() - before, 1);
    } else {
        map = result; map.type = VAL_HASHMAP;
        ASSERT(!env_journal_owns(owner.env, map));
        run_ctx_free(&owner); run_ctx_free(&caller); ASSERT_EQ(eval_hm_freed_count() - before, 0);
        assert_map((NLHashMapCore *)(intptr_t)result.as.int_val); eval_hm_free((NLHashMapCore *)(intptr_t)result.as.int_val);
    }
}

int main(int argc, char **argv) {
    ASSERT_EQ(setvbuf(stdout, NULL, _IONBF, 0), 0);
    ASSERT_EQ(VAL_INT, 0); ASSERT_EQ(VAL_VOID, 12); ASSERT_EQ(VAL_BSTRING, 13);
    if (argc > 1) {
        if (strcmp(argv[1], "push-owned") == 0) pushed_maps(true, true);
        else if (strcmp(argv[1], "push-c") == 0) pushed_maps(false, false);
        else if (strcmp(argv[1], "result-map") == 0) c_result_map(false);
        else if (strcmp(argv[1], "result-chain") == 0) c_result_map(true);
        else if (strcmp(argv[1], "mixed") == 0) mixed_map_output();
        else foreign_null_map(strcmp(argv[1], "argument") == 0);
        return 0;
    }
    pushed_maps(false, false); pushed_maps(false, true); pushed_maps(true, false); pushed_maps(true, true);
    c_result_map(false); c_result_map(true);
    foreign_null_map(false); foreign_null_map(true);
    original_maps(); puts("I retire both unchanged original local maps.");
    managed_maps(); returned_maps(); dynamic_map_outputs(); mixed_map_output(); borrowed_and_opaque();
    shared_map(false); shared_map(true); explicit_free_and_outputs(); global_maps(false); global_maps(true);
    RunCtx ctx; ASSERT(map_ctx_init(&ctx, map_source)); ASSERT(run_shadow_tests(ctx.program, ctx.env, false)); run_ctx_free(&ctx);
    puts("I reclaim constructor-owned maps and preserve C custody, aliases, graphs and copied outputs.");
    return 0;
}
