/* I distinguish copied binding literals from caller and raw-carrier inputs. */
#include "../src/eval/carrier_runtime.h"
#define main original_eval_suite_main
#include "test_eval.c"
#undef main

static void release_caller_record(Value record) {
    for (int i = 0; i < record.as.struct_val->field_count; ++i) {
        Value value = record.as.struct_val->field_values[i];
        if (value.type == VAL_FUNCTION) {
            nano_test_metadata_free(value.as.function_val.function_name);
            free_function_signature(value.as.function_val.signature);
        } else if (value.type == VAL_STRUCT) release_caller_record(value);
        else if (value.type == VAL_STRING) gc_release(value.as.string_val);
    }
    release_struct_carrier_names(record.as.struct_val);
    free(record.as.struct_val->field_values);
    free(record.as.struct_val);
}

static void source_globals(void) {
    const char *source =
        "struct Holder { action: fn(int) -> int, text: string, items: array<int> }\n"
        "fn lifetime_target(x: int) -> int { return x }\n"
        "shadow lifetime_target { assert (== (lifetime_target 7) 7) }\n"
        "let shared: array<int> = [71]\n"
        "let mut holder: Holder = Holder { action: lifetime_target, text: \"first\", items: shared }\n"
        "let snapshot: Holder = holder\n"
        "fn replace() -> int { set holder Holder { action: lifetime_target, text: \"second\", items: shared } set holder holder let action: fn(int) -> int = holder.action return (+ (action 7) (at holder.items 0)) }\n"
        "shadow replace { assert (== (replace) 78) assert (== snapshot.text \"first\") }\n"
        "fn main() -> int { return 0 }\n"
        "shadow main { assert (== (main) 0) }\n";
    s_metadata_allocated = s_metadata_released = 0;
    s_metadata_target = "lifetime_target";
    s_metadata_tracking = true;
    RunCtx ctx;
    ASSERT(run_ctx_init(&ctx, source));
    for (int round = 0; round < 3; ++round) {
        ASSERT(run_shadow_tests(ctx.program, ctx.env, false));
        for (int i = 0; i < 64; ++i) {
            Value result = call_function("replace", NULL, 0, ctx.env);
            ASSERT_EQ(result.type, VAL_INT);
            ASSERT_EQ(result.as.int_val, 78);
        }
        Symbol *snapshot = env_get_var(ctx.env, "snapshot");
        Symbol *holder = env_get_var(ctx.env, "holder");
        ASSERT(snapshot && holder);
        ASSERT(snapshot->value.as.struct_val != holder->value.as.struct_val);
        ASSERT(strcmp(eval_test_record_field(snapshot->value, "text").as.string_val, "first") == 0);
        ASSERT(strcmp(eval_test_record_field(holder->value, "text").as.string_val, "second") == 0);
        ASSERT(eval_test_record_field(snapshot->value, "items").as.array_val == eval_test_record_field(holder->value, "items").as.array_val);
    }
    run_ctx_free(&ctx);
    s_metadata_tracking = false;
    ASSERT(s_metadata_allocated > 0);
    printf("I balance global literal/replacement copies: %zu allocations, %zu releases.\n", s_metadata_allocated, s_metadata_released);
    ASSERT_EQ(s_metadata_allocated, s_metadata_released);
}

static void caller_and_legacy_inputs(void) {
    Type argument = TYPE_INT;
    Value callback = create_function("caller_callback", create_function_signature(&argument, 1, TYPE_INT));
    StructValue *legacy = calloc(1, sizeof *legacy);
    legacy->struct_name = strdup("Legacy");
    legacy->field_count = 1;
    legacy->field_names = malloc(sizeof(char *));
    legacy->field_names[0] = strdup("action");
    legacy->field_values = malloc(sizeof(Value));
    legacy->field_values[0] = callback; /* I deliberately borrow this field. */
    Value raw = create_void(); raw.type = VAL_STRUCT; raw.as.struct_val = legacy;
    Environment *env = create_environment();
    env_define_var(env, "owned", TYPE_STRUCT, true, raw);
    Symbol *owned = env_get_var(env, "owned");
    ASSERT(owned->value.as.struct_val != legacy);
    ASSERT(owned->value.as.struct_val->field_values[0].as.function_val.function_name != callback.as.function_val.function_name);
    env_set_var(env, "owned", owned->value);
    env_set_var(env, "owned", raw);
    env_define_var(env, "borrowed", TYPE_BORROW_SHARED, false, raw);
    free_environment(env);
    ASSERT(strcmp(callback.as.function_val.function_name, "caller_callback") == 0);
    ASSERT_EQ(callback.as.function_val.signature->param_types[0], TYPE_INT);
    /* I preserve the raw-array cleanup policy: the carrier owns no callback. */
    Value array = create_array(VAL_STRUCT, 1, 1);
    ((StructValue **)array.as.array_val->data)[0] = legacy;
    env = create_environment();
    env_define_var(env, "raw_array", TYPE_ARRAY, false, array);
    free_environment(env);
    ASSERT(strcmp(callback.as.function_val.function_name, "caller_callback") == 0);
    nano_test_metadata_free(callback.as.function_val.function_name);
    free_function_signature(callback.as.function_val.signature);
    puts("I preserve caller-owned callable metadata through legacy and raw-array cleanup.");
}

static void nested_copy_aliases(void) {
    Type argument = TYPE_INT;
    Value callback = create_function("nested_callback", create_function_signature(&argument, 1, TYPE_INT));
    Value shared = create_array(VAL_INT, 1, 1);
    ((long long *)shared.as.array_val->data)[0] = 71;
    char *inner_names[] = {"action", "items"}; Value inner_values[] = {callback, shared};
    Value inner = create_struct("Inner", inner_names, inner_values, 2);
    char *outer_names[] = {"child"};
    Value outer = create_struct("Outer", outer_names, &inner, 1);
    Environment *env = create_environment();
    env_define_var(env, "outer", TYPE_STRUCT, false, outer);
    Value binding = env_get_var(env, "outer")->value;
    Value child = binding.as.struct_val->field_values[0];
    ASSERT(child.as.struct_val != outer.as.struct_val->field_values[0].as.struct_val);
    ASSERT(child.as.struct_val->field_values[1].as.array_val == shared.as.array_val);
    /* I keep the existing nested carrier lifetime; teardown reclaims shared arrays. */
    free_environment(env);
    ASSERT(strcmp(child.as.struct_val->field_values[0].as.function_val.function_name, "nested_callback") == 0);
    ASSERT(strcmp(inner.as.struct_val->field_values[0].as.function_val.function_name, "nested_callback") == 0);
    release_caller_record(child);
    release_caller_record(outer);
    release_caller_record(inner);
    nano_test_metadata_free(callback.as.function_val.function_name);
    free_function_signature(callback.as.function_val.signature);
    puts("I preserve nested record lifetime and shared array identity without broad reclamation.");
}

static void nested_literal_inputs(void) {
    const char *prefix =
        "struct Leaf { action: fn(int) -> int, text: string }\n"
        "struct Holder { child: Leaf }\n"
        "fn literal_target(x: int) -> int { return x }\n"
        "shadow literal_target { assert (== (literal_target 7) 7) }\n";
    const char *inputs[] = {
        "let holder: Holder = Holder { child: Leaf { action: literal_target, text: \"kept\" } }\n",
        "let leaf: Leaf = Leaf { action: literal_target, text: \"kept\" }\n"
        "let holder: Holder = Holder { child: leaf }\n"
    };
    const char *suffix =
        "fn main() -> int { let action: fn(int) -> int = holder.child.action return (action 7) }\n"
        "shadow main { assert (== (main) 7) assert (== holder.child.text \"kept\") }\n";
    s_metadata_allocated = s_metadata_released = 0;
    s_metadata_target = "literal_target";
    s_metadata_tracking = true;
    for (size_t i = 0; i < sizeof inputs / sizeof inputs[0]; ++i) {
        char source[2048];
        int length = snprintf(source, sizeof source, "%s%s%s", prefix, inputs[i], suffix);
        ASSERT(length > 0 && (size_t)length < sizeof source);
        RunCtx ctx;
        ASSERT(run_ctx_init(&ctx, source));
        Value first_child = eval_test_record_field(env_get_var(ctx.env, "holder")->value, "child");
        ASSERT(run_shadow_tests(ctx.program, ctx.env, false));
        Value child = eval_test_record_field(env_get_var(ctx.env, "holder")->value, "child");
        ASSERT(strcmp(eval_test_record_field(child, "text").as.string_val, "kept") == 0);
        if (i == 1) {
            Value leaf = env_get_var(ctx.env, "leaf")->value;
            ASSERT(leaf.as.struct_val != child.as.struct_val);
            ASSERT(strcmp(eval_test_record_field(leaf, "text").as.string_val, "kept") == 0);
            ASSERT(strcmp(eval_test_record_field(leaf, "action").as.function_val.function_name, "literal_target") == 0);
        }
        run_ctx_free(&ctx);
        /* I preserve the existing C-caller lifetime of the copied nested child. */
        ASSERT(strcmp(eval_test_record_field(child, "action").as.function_val.function_name, "literal_target") == 0);
        ASSERT(strcmp(eval_test_record_field(child, "text").as.string_val, "kept") == 0);
        ASSERT(first_child.as.struct_val != child.as.struct_val);
        ASSERT(strcmp(eval_test_record_field(first_child, "text").as.string_val, "kept") == 0);
        release_caller_record(first_child);
        release_caller_record(child);
    }
    s_metadata_tracking = false;
    ASSERT(s_metadata_allocated > 0);
    printf("I balance literal-input callbacks: %zu allocations, %zu releases.\n", s_metadata_allocated, s_metadata_released);
    ASSERT_EQ(s_metadata_allocated, s_metadata_released);
    puts("I retire copied literal inputs and preserve identifier inputs and exposed children.");
}

static void nested_literal_unwind(void) {
    const char *source =
        "struct Leaf { action: fn(int) -> int, text: string }\n"
        "struct Holder { child: Leaf, stamp: int }\n"
        "effect Stop { stop : void -> int }\n"
        "fn unwind_target(x: int) -> int { return x }\n"
        "shadow unwind_target { assert (== (unwind_target 7) 7) }\n"
        "fn main() -> int { let result = handle { let holder = Holder { child: Leaf { action: unwind_target, text: \"temporary\" }, stamp: perform Stop.stop() } 99 } with { stop -> { return 7 } } return 99 }\n"
        "shadow main { assert (== (main) 7) }\n";
    s_metadata_allocated = s_metadata_released = 0;
    s_metadata_target = "unwind_target";
    s_metadata_tracking = true;
    RunCtx ctx;
    ASSERT(run_ctx_init(&ctx, source));
    ASSERT(run_shadow_tests(ctx.program, ctx.env, false));
    Value result = call_function("main", NULL, 0, ctx.env);
    ASSERT_EQ(result.type, VAL_INT);
    ASSERT_EQ(result.as.int_val, 7);
    run_ctx_free(&ctx);
    s_metadata_tracking = false;
    ASSERT(s_metadata_allocated > 0);
    ASSERT_EQ(s_metadata_allocated, s_metadata_released);
    puts("I retire initialized nested literal inputs when a later field returns to its handler.");
}

/* I preserve both generations of nested C views while retiring only inputs. */
static void spread_literal_inputs(void) {
    const char *prefix =
        "struct Leaf { action: fn(int) -> int, text: string, items: array<int> }\n"
        "struct Holder { child: Leaf, extra: Leaf }\n"
        "fn spread_target(x: int) -> int { return x }\n"
        "shadow spread_target { assert (== (spread_target 7) 7) }\n"
        "let shared: array<int> = [71]\n"
        "let leaf: Leaf = Leaf { action: spread_target, text: \"kept\", items: shared }\n"
        "let base: Holder = Holder { child: Leaf { action: spread_target, text: \"base\", items: shared }, extra: leaf }\n";
    const char *inputs[] = {
        "fn give() -> Holder { let holder: Holder = {..base, child: Leaf { action: spread_target, text: \"kept\", items: shared }} return holder }\n",
        "fn give() -> Holder { let holder: Holder = {..base, child: leaf} return holder }\n"
    };
    const char *suffix =
        "shadow give { assert (== (give).child.text \"kept\") }\n"
        "fn main() -> int { return 0 }\n"
        "shadow main { assert (== (main) 0) }\n";
    s_metadata_allocated = s_metadata_released = 0;
    s_metadata_target = "spread_target";
    s_metadata_tracking = true;
    for (size_t i = 0; i < sizeof inputs / sizeof inputs[0]; ++i) {
        char source[3072];
        int length = snprintf(source, sizeof source, "%s%s%s", prefix, inputs[i], suffix);
        ASSERT(length > 0 && (size_t)length < sizeof source);
        RunCtx ctx;
        ASSERT(run_ctx_init(&ctx, source));
        Value base = eval_test_record_field(env_get_var(ctx.env, "base")->value, "child");
        Value extra = eval_test_record_field(env_get_var(ctx.env, "base")->value, "extra");
        Value leaf = env_get_var(ctx.env, "leaf")->value;
        /* I exercise the public C return boundary, with each result still live. */
        Value retained[] = {
            call_function("give", NULL, 0, ctx.env),
            call_function("give", NULL, 0, ctx.env)
        };
        ASSERT(retained[0].as.struct_val != retained[1].as.struct_val);
        for (size_t j = 0; j < sizeof retained / sizeof retained[0]; ++j) {
            ASSERT_EQ(retained[j].type, VAL_STRUCT);
            Value child = eval_test_record_field(retained[j], "child");
            ASSERT(child.as.struct_val != leaf.as.struct_val);
            ASSERT(base.as.struct_val != child.as.struct_val);
            ASSERT(strcmp(eval_test_record_field(leaf, "text").as.string_val, "kept") == 0);
            Array *items = eval_test_record_field(child, "items").as.array_val;
            ASSERT(items == eval_test_record_field(base, "items").as.array_val);
            ASSERT_EQ(((long long *)items->data)[0], 71);
            ASSERT(strcmp(eval_test_record_field(extra, "text").as.string_val, "kept") == 0);
            Value kept = eval_test_record_field(retained[j], "extra");
            ASSERT(kept.as.struct_val != extra.as.struct_val);
            ASSERT(strcmp(eval_test_record_field(kept, "text").as.string_val, "kept") == 0);
        }
        run_ctx_free(&ctx);
        for (size_t j = 0; j < sizeof retained / sizeof retained[0]; ++j) {
            Value child = eval_test_record_field(retained[j], "child");
            ASSERT(strcmp(eval_test_record_field(child, "action").as.function_val.function_name, "spread_target") == 0);
            ASSERT(strcmp(eval_test_record_field(child, "text").as.string_val, "kept") == 0);
            release_caller_record(retained[j]);
        }
        ASSERT(strcmp(eval_test_record_field(base, "text").as.string_val, "base") == 0);
        release_caller_record(base);
        ASSERT(strcmp(eval_test_record_field(extra, "action").as.function_val.function_name, "spread_target") == 0);
        release_caller_record(extra);
    }
    s_metadata_tracking = false;
    ASSERT(s_metadata_allocated > 0);
    printf("I balance spread literal callbacks: %zu allocations, %zu releases.\n", s_metadata_allocated, s_metadata_released);
    ASSERT_EQ(s_metadata_allocated, s_metadata_released);
}

static void spread_literal_unwind(void) {
    const char *source =
        "struct Leaf { action: fn(int) -> int, text: string }\n"
        "struct Holder { child: Leaf, stamp: int, extra: Leaf }\n"
        "effect Stop { stop : void -> int }\n"
        "fn spread_unwind_target(x: int) -> int { return x }\n"
        "shadow spread_unwind_target { assert (== (spread_unwind_target 7) 7) }\n"
        "let base: Holder = Holder { child: Leaf { action: spread_unwind_target, text: \"base\" }, stamp: 0, extra: Leaf { action: spread_unwind_target, text: \"extra\" } }\n"
        "fn main() -> int { let result = handle { let holder: Holder = {..base, "
        "child: Leaf { action: spread_unwind_target, text: \"temporary\" }, stamp: perform Stop.stop() } "
        "99 } with { stop -> { return 7 } } return 99 }\n"
        "shadow main { assert (== (main) 7) assert (== base.child.text \"base\") }\n";
    s_metadata_allocated = s_metadata_released = 0;
    s_metadata_target = "spread_unwind_target";
    s_metadata_tracking = true;
    RunCtx ctx;
    ASSERT(run_ctx_init(&ctx, source));
    Value first_base = eval_test_record_field(env_get_var(ctx.env, "base")->value, "child");
    Value first_extra = eval_test_record_field(env_get_var(ctx.env, "base")->value, "extra");
    ASSERT(run_shadow_tests(ctx.program, ctx.env, false));
    Value result = call_function("main", NULL, 0, ctx.env);
    ASSERT_EQ(result.type, VAL_INT);
    ASSERT_EQ(result.as.int_val, 7);
    Value base = eval_test_record_field(env_get_var(ctx.env, "base")->value, "child");
    Value extra = eval_test_record_field(env_get_var(ctx.env, "base")->value, "extra");
    ASSERT(strcmp(eval_test_record_field(extra, "text").as.string_val, "extra") == 0);
    ASSERT(strcmp(eval_test_record_field(base, "text").as.string_val, "base") == 0);
    run_ctx_free(&ctx);
    ASSERT(first_base.as.struct_val != base.as.struct_val);
    ASSERT(strcmp(eval_test_record_field(first_base, "text").as.string_val, "base") == 0);
    ASSERT(strcmp(eval_test_record_field(base, "action").as.function_val.function_name, "spread_unwind_target") == 0);
    release_caller_record(first_base);
    release_caller_record(base);
    ASSERT(first_extra.as.struct_val != extra.as.struct_val);
    ASSERT(strcmp(eval_test_record_field(first_extra, "text").as.string_val, "extra") == 0);
    ASSERT(strcmp(eval_test_record_field(extra, "action").as.function_val.function_name, "spread_unwind_target") == 0);
    release_caller_record(first_extra);
    release_caller_record(extra);
    s_metadata_tracking = false;
    ASSERT(s_metadata_allocated > 0);
    printf("I balance spread unwind callbacks: %zu allocations, %zu releases.\n", s_metadata_allocated, s_metadata_released);
    ASSERT_EQ(s_metadata_allocated, s_metadata_released);
}

/* I inject a runtime context refusal after checking a valid source program. */
static void spread_literal_refusal(void) {
    const char *source =
        "struct Leaf { action: fn(int) -> int, text: string }\n"
        "struct Holder { child: Leaf, extra: Leaf }\n"
        "fn spread_refusal_target(x: int) -> int { return x }\n"
        "shadow spread_refusal_target { assert (== (spread_refusal_target 7) 7) }\n"
        "let base: Holder = Holder { child: Leaf { action: spread_refusal_target, text: \"base\" }, extra: Leaf { action: spread_refusal_target, text: \"extra\" } }\n"
        "fn main() -> int { let holder: Holder = {..base, "
        "child: Leaf { action: spread_refusal_target, text: \"temporary\" }} return 7 }\n"
        "shadow main { assert (== (main) 7) }\n";
    s_metadata_allocated = s_metadata_released = 0;
    s_metadata_target = "spread_refusal_target";
    s_metadata_tracking = true;
    RunCtx ctx;
    ASSERT(run_ctx_init(&ctx, source));
    Value base = eval_test_record_field(env_get_var(ctx.env, "base")->value, "child");
    Value extra = eval_test_record_field(env_get_var(ctx.env, "base")->value, "extra");
    StructDef *definition = env_get_struct(ctx.env, "Holder");
    ASSERT(definition && definition->field_count == 2);
    ASSERT(strcmp(definition->field_names[0], "child") == 0);
    definition->field_types[0] = TYPE_U8;
    for (int i = 0; i < 2; ++i) {
        Value result = call_function("main", NULL, 0, ctx.env);
        ASSERT_EQ(result.type, VAL_INT);
        ASSERT_EQ(result.as.int_val, 7);
        ASSERT(strcmp(eval_test_record_field(extra, "text").as.string_val, "extra") == 0);
        ASSERT(strcmp(eval_test_record_field(base, "text").as.string_val, "base") == 0);
    }
    run_ctx_free(&ctx);
    ASSERT(strcmp(eval_test_record_field(base, "action").as.function_val.function_name, "spread_refusal_target") == 0);
    release_caller_record(base);
    ASSERT(strcmp(eval_test_record_field(extra, "action").as.function_val.function_name, "spread_refusal_target") == 0);
    release_caller_record(extra);
    s_metadata_tracking = false;
    ASSERT(s_metadata_allocated > 0);
    printf("I balance spread refusal callbacks: %zu allocations, %zu releases.\n", s_metadata_allocated, s_metadata_released);
    ASSERT_EQ(s_metadata_allocated, s_metadata_released);
}

/* I exercise parser route 1 and synthetic dotted-literal route 0 from the
 * same checked tree. I restore the checked owner before teardown. */
static ASTNode *union_input_route(RunCtx *ctx, bool explicit_union, ASTNode *saved) {
    Function *give = env_get_function(ctx->env, "give");
    ASSERT(give && give->body && give->body->type == AST_BLOCK);
    ASSERT_EQ(give->body->as.block.count, 1);
    ASTNode *ret = give->body->as.block.statements[0];
    ASSERT_EQ(ret->type, AST_RETURN);
    ASTNode *node = ret->as.return_stmt.value;
    if (node->type == AST_HANDLE_EXPR || node->type == AST_EFFECT_HANDLER) {
        ASTNode *body = node->type == AST_HANDLE_EXPR ? node->as.handle_expr.body : node->as.effect_handler.body;
        ASSERT(body && body->type == AST_BLOCK && body->as.block.count > 0);
        ASTNode *binding = body->as.block.statements[0];
        ASSERT_EQ(binding->type, AST_LET);
        node = binding->as.let.value;
    }
    ASSERT(node && (node->type == AST_STRUCT_LITERAL || node->type == AST_UNION_CONSTRUCT));
    *saved = *node;
    char **names = node->type == AST_STRUCT_LITERAL ? node->as.struct_literal.field_names : node->as.union_construct.field_names;
    ASTNode **values = node->type == AST_STRUCT_LITERAL ? node->as.struct_literal.field_values : node->as.union_construct.field_values;
    int count = node->type == AST_STRUCT_LITERAL ? node->as.struct_literal.field_count : node->as.union_construct.field_count;
    ASSERT_EQ(count, 2);
    memset(&node->as, 0, sizeof node->as);
    if (explicit_union) {
        node->type = AST_UNION_CONSTRUCT;
        node->as.union_construct.union_name = "Packet";
        node->as.union_construct.variant_name = "Data";
        node->as.union_construct.field_names = names;
        node->as.union_construct.field_values = values;
        node->as.union_construct.field_count = count;
    } else {
        node->type = AST_STRUCT_LITERAL;
        node->as.struct_literal.struct_name = "Packet.Data";
        node->as.struct_literal.field_names = names;
        node->as.struct_literal.field_values = values;
        node->as.struct_literal.field_count = count;
    }
    return node;
}

static void release_caller_union(Value value) {
    ASSERT_EQ(value.type, VAL_UNION);
    UnionValue *packet = value.as.union_val;
    for (int i = 0; i < packet->field_count; ++i) {
        if (packet->field_values[i].type == VAL_STRUCT)
            release_caller_record(packet->field_values[i]);
        free(packet->field_names[i]);
    }
    free(packet->field_names);
    free(packet->field_values);
    free(packet->union_name);
    free(packet->variant_name);
    free(packet);
}

static void union_literal_inputs(void) {
    const char *prefix =
        "struct Leaf { action: fn(int) -> int, text: string, items: array<int> }\n"
        "union Packet { Data { child: Leaf, stamp: int } }\n"
        "fn union_target(x: int) -> int { return x }\n"
        "shadow union_target { assert (== (union_target 7) 7) }\n"
        "let shared: array<int> = [71]\n"
        "let leaf: Leaf = Leaf { action: union_target, text: \"kept\", items: shared }\n";
    const char *inputs[] = {
        "fn give() -> Packet { return Packet.Data { child: Leaf { action: union_target, text: \"kept\", items: shared }, stamp: 7 } }\n",
        "fn give() -> Packet { return Packet.Data { child: leaf, stamp: 7 } }\n"
    };
    const char *suffix =
        "shadow give { assert (== match (give) { Data(p) => p.stamp } 7) }\n"
        "fn main() -> int { return 0 }\n"
        "shadow main { assert (== (main) 0) }\n";
    for (int route = 0; route < 2; ++route) {
        s_metadata_allocated = s_metadata_released = 0;
        s_metadata_target = "union_target";
        s_metadata_tracking = true;
        for (size_t input = 0; input < sizeof inputs / sizeof inputs[0]; ++input) {
            char source[2048];
            int length = snprintf(source, sizeof source, "%s%s%s", prefix, inputs[input], suffix);
            ASSERT(length > 0 && (size_t)length < sizeof source);
            RunCtx ctx;
            ASSERT(run_ctx_init(&ctx, source));
            ASTNode saved;
            ASTNode *node = union_input_route(&ctx, route != 0, &saved);
            Value leaf = env_get_var(ctx.env, "leaf")->value;
            Array *shared = env_get_var(ctx.env, "shared")->value.as.array_val;
            Value packets[2];
            for (int i = 0; i < 2; ++i) {
                packets[i] = call_function("give", NULL, 0, ctx.env);
                ASSERT_EQ(packets[i].type, VAL_UNION);
                ASSERT_EQ(packets[i].as.union_val->field_count, 2);
                ASSERT_EQ(packets[i].as.union_val->field_values[1].as.int_val, 7);
                Value child = packets[i].as.union_val->field_values[0];
                ASSERT_EQ(child.type, VAL_STRUCT);
                ASSERT(child.as.struct_val != leaf.as.struct_val);
                ASSERT(strcmp(eval_test_record_field(child, "text").as.string_val, "kept") == 0);
                ASSERT(eval_test_record_field(child, "items").as.array_val == shared);
                ASSERT_EQ(((long long *)shared->data)[0], 71);
                ASSERT(strcmp(eval_test_record_field(leaf, "action").as.function_val.function_name, "union_target") == 0);
                ASSERT(strcmp(eval_test_record_field(leaf, "text").as.string_val, "kept") == 0);
            }
            ASSERT(packets[0].as.union_val->field_values[0].as.struct_val != packets[1].as.union_val->field_values[0].as.struct_val);
            *node = saved;
            run_ctx_free(&ctx);
            for (int i = 0; i < 2; ++i) {
                Value child = packets[i].as.union_val->field_values[0];
                ASSERT(strcmp(eval_test_record_field(child, "text").as.string_val, "kept") == 0);
                ASSERT(strcmp(eval_test_record_field(child, "action").as.function_val.function_name, "union_target") == 0);
                release_caller_union(packets[i]);
            }
        }
        s_metadata_tracking = false;
        printf("I balance union input callable metadata on route %d: %zu allocations, %zu releases.\n", route, s_metadata_allocated, s_metadata_released);
        ASSERT(s_metadata_allocated > 0);
        ASSERT_EQ(s_metadata_allocated, s_metadata_released);
    }
}

static void union_literal_unwind(void) {
    const char *source =
        "struct Leaf { action: fn(int) -> int, text: string }\n"
        "union Packet { Data { child: Leaf, stamp: int } }\n"
        "effect Stop { stop : void -> int }\n"
        "fn union_unwind_target(x: int) -> int { return x }\n"
        "shadow union_unwind_target { assert (== (union_unwind_target 7) 7) }\n"
        "fn give() -> Packet { return Packet.Data { child: Leaf { action: union_unwind_target, text: \"temporary\" }, stamp: perform Stop.stop() } }\n"
        "shadow give { assert (== (main) 7) }\n"
        "fn main() -> int { let result = handle { let packet: Packet = (give) 99 } with { stop -> { return 7 } } return 99 }\n"
        "shadow main { assert (== (main) 7) }\n";
    for (int route = 0; route < 2; ++route) {
        s_metadata_allocated = s_metadata_released = 0;
        s_metadata_target = "union_unwind_target";
        s_metadata_tracking = true;
        RunCtx ctx;
        ASSERT(run_ctx_init(&ctx, source));
        ASTNode saved;
        ASTNode *node = union_input_route(&ctx, route != 0, &saved);
        ASSERT(run_shadow_tests(ctx.program, ctx.env, false));
        for (int i = 0; i < 2; ++i) {
            Value result = call_function("main", NULL, 0, ctx.env);
            ASSERT_EQ(result.type, VAL_INT);
            ASSERT_EQ(result.as.int_val, 7);
        }
        *node = saved;
        run_ctx_free(&ctx);
        s_metadata_tracking = false;
        printf("I balance union unwind callable metadata on route %d: %zu allocations, %zu releases.\n", route, s_metadata_allocated, s_metadata_released);
        ASSERT(s_metadata_allocated > 0);
        ASSERT_EQ(s_metadata_allocated, s_metadata_released);
    }
}

/* I keep this optional ownership engine opt-in while probing both union routes. */
static void union_literal_private(void) {
    const char *source =
        "struct Leaf { text: string }\n"
        "union Packet { Data { child: Leaf, stamp: int } }\n"
        "fn give() -> Packet { return Packet.Data { child: Leaf { text: \"private\" }, stamp: 7 } }\n"
        "shadow give { assert (== (main) 7) }\n"
        "fn main() -> int { return match (give) { Data(packet) => packet.stamp } }\n"
        "shadow main { assert (== (main) 7) }\n";
    for (int route = 0; route < 2; ++route) {
        GCStats before = gc_get_stats();
        RunCtx ctx = {0};
        ctx.tokens = tokenize(source, &ctx.token_count);
        ASSERT(ctx.tokens);
        ctx.program = parse_program(ctx.tokens, ctx.token_count);
        ASSERT(ctx.program);
        clear_module_cache();
        ctx.env = create_environment();
        typecheck_set_current_file("<test>");
        ASSERT(type_check(ctx.program, ctx.env));
        ASSERT(env_carrier_enable(ctx.env));
        ASSERT(env_carrier_enable_collection(ctx.env, NULL, 0));
        ASSERT(run_program(ctx.program, ctx.env));
        ASTNode saved;
        ASTNode *node = union_input_route(&ctx, route != 0, &saved);
        ASSERT(run_shadow_tests(ctx.program, ctx.env, false));
        for (int i = 0; i < 2; ++i) {
            Value result = call_function("main", NULL, 0, ctx.env);
            ASSERT_EQ(result.type, VAL_INT);
            ASSERT_EQ(result.as.int_val, 7);
        }
        *node = saved;
        run_ctx_free(&ctx);
        ASSERT_EQ(gc_get_stats().num_objects, before.num_objects);
        ASSERT_EQ(gc_get_stats().current_usage, before.current_usage);
        printf("I preserve optional carrier ownership on union route %d.\n", route);
    }
}

/* I preserve a record returned through the current literal field, including
 * an empty initialized prefix and an identifier prefix I do not own. */
static void union_literal_returned_record(void) {
    const char *prefix =
        "struct Leaf { action: fn(int) -> int, text: string }\n"
        "union Packet { Data { child: Leaf, stamp: Leaf } }\n"
        "effect Stop { stop : void -> string }\n"
        "fn union_return_target(x: int) -> int { return x }\n"
        "shadow union_return_target { assert (== (union_return_target 7) 7) }\n"
        "let leaf: Leaf = Leaf { action: union_return_target, text: \"kept\" }\n";
    const char *fields[] = {
        "child: Leaf { action: union_return_target, text: perform Stop.stop() }, stamp: leaf",
        "child: Leaf { action: union_return_target, text: \"temporary\" }, stamp: Leaf { action: union_return_target, text: perform Stop.stop() }",
        "child: leaf, stamp: Leaf { action: union_return_target, text: perform Stop.stop() }"
    };
    const char *suffix =
        "shadow give { assert (== (give).text \"returned\") }\n"
        "fn main() -> int { return 0 }\n"
        "shadow main { assert (== (main) 0) }\n";
    for (int route = 0; route < 2; ++route) {
        s_metadata_allocated = s_metadata_released = 0;
        s_metadata_target = "union_return_target";
        s_metadata_tracking = true;
        for (size_t input = 0; input < sizeof fields / sizeof fields[0]; ++input) {
            char source[2048];
            int length = snprintf(source, sizeof source,
                "%sfn give() -> Leaf { return handle { let packet: Packet = Packet.Data { %s } "
                "Leaf { action: union_return_target, text: \"unreachable\" } } "
                "with { stop -> { return Leaf { action: union_return_target, text: \"returned\" } } } }\n%s",
                prefix, fields[input], suffix);
            ASSERT(length > 0 && (size_t)length < sizeof source);
            RunCtx ctx;
            ASSERT(run_ctx_init(&ctx, source));
            ASTNode saved;
            ASTNode *node = union_input_route(&ctx, route != 0, &saved);
            Value retained[2];
            for (int i = 0; i < 2; ++i) {
                retained[i] = call_function("give", NULL, 0, ctx.env);
                ASSERT_EQ(retained[i].type, VAL_STRUCT);
                ASSERT(strcmp(eval_test_record_field(retained[i], "text").as.string_val, "returned") == 0);
                Value leaf = env_get_var(ctx.env, "leaf")->value;
                ASSERT(strcmp(eval_test_record_field(leaf, "text").as.string_val, "kept") == 0);
            }
            *node = saved;
            run_ctx_free(&ctx);
            for (int i = 0; i < 2; ++i) {
                ASSERT(strcmp(eval_test_record_field(retained[i], "text").as.string_val, "returned") == 0);
                ASSERT(strcmp(eval_test_record_field(retained[i], "action").as.function_val.function_name, "union_return_target") == 0);
                release_caller_record(retained[i]);
            }
        }
        s_metadata_tracking = false;
        printf("I balance returned-record union callable metadata on route %d: %zu allocations, %zu releases.\n", route, s_metadata_allocated, s_metadata_released);
        ASSERT(s_metadata_allocated > 0);
        ASSERT_EQ(s_metadata_allocated, s_metadata_released);
    }
}

static void copied_literal_arguments(void) {
    const char *source =
        "struct Leaf { action: fn(int) -> int, text: string }\n"
        "fn argument_target(x: int) -> int { return x }\n"
        "shadow argument_target { assert (== (argument_target 7) 7) }\n"
        "fn expose(value: Leaf) -> (Leaf, int) { return (value, 7) }\n"
        "shadow expose { let pair = (expose Leaf { action: argument_target, text: \"argument\" }) assert (== pair.1 7) assert (== pair.0.text \"argument\") }\n"
        "fn give() -> (Leaf, int) { return (expose Leaf { action: argument_target, text: \"argument\" }) }\n"
        "shadow give { let pair = (give) assert (== pair.1 7) assert (== pair.0.text \"argument\") }\n"
        "fn main() -> int { return 0 }\n"
        "shadow main { assert (== (main) 0) }\n";
    for (int borrowed = 0; borrowed < 2; ++borrowed) {
        s_metadata_allocated = s_metadata_released = 0;
        s_metadata_target = "argument_target";
        s_metadata_tracking = true;
        RunCtx ctx;
        ASSERT(run_ctx_init(&ctx, source));
        if (borrowed) {
            /* I test a runtime C descriptor, separately from source borrow admission. */
            Function *expose = env_get_function(ctx.env, "expose");
            ASSERT(expose && expose->param_count == 1);
            expose->params[0].type = TYPE_BORROW_SHARED;
        }
        /* I exercise public C results directly so my caller can retire each
         * returned tuple and record; I do not discard them in a shadow body. */
        Value pair = call_function("give", NULL, 0, ctx.env);
        ASSERT_EQ(pair.type, VAL_TUPLE); ASSERT_EQ(pair.as.tuple_val->element_count, 2);
        ASSERT_EQ(pair.as.tuple_val->elements[1].as.int_val, 7);
        Type argument = TYPE_INT;
        Value callback = create_function("argument_target", create_function_signature(&argument, 1, TYPE_INT));
        Value text = create_void(); text.type = VAL_STRING; text.as.string_val = "argument";
        char *names[] = {"action", "text"}; Value fields[] = {callback, text};
        Value input = create_struct("Leaf", names, fields, 2);
        nano_test_metadata_free(callback.as.function_val.function_name);
        free_function_signature(callback.as.function_val.signature);
        Value direct = call_function("expose", &input, 1, ctx.env);
        ASSERT_EQ(direct.type, VAL_TUPLE); ASSERT_EQ(direct.as.tuple_val->element_count, 2);
        Value saved = direct.as.tuple_val->elements[0];
        ASSERT_EQ(saved.type, VAL_STRUCT);
        ASSERT((saved.as.struct_val == input.as.struct_val) == (borrowed != 0));
        Value seven = create_int(7);
        ASSERT_EQ(call_function("argument_target", &seven, 1, ctx.env).as.int_val, 7);
        ASSERT_EQ(call_function("main", NULL, 0, ctx.env).as.int_val, 0);
        run_ctx_free(&ctx);
        Value record = pair.as.tuple_val->elements[0];
        ASSERT_EQ(record.type, VAL_STRUCT);
        ASSERT(strcmp(eval_test_record_field(record, "text").as.string_val, "argument") == 0);
        ASSERT(strcmp(eval_test_record_field(record, "action").as.function_val.function_name, "argument_target") == 0);
        ASSERT(strcmp(eval_test_record_field(saved, "text").as.string_val, "argument") == 0);
        ASSERT(strcmp(eval_test_record_field(input, "text").as.string_val, "argument") == 0);
        release_caller_record(record);
        if (saved.as.struct_val != input.as.struct_val) release_caller_record(saved);
        release_caller_record(input);
        free(pair.as.tuple_val->elements); free(pair.as.tuple_val);
        free(direct.as.tuple_val->elements); free(direct.as.tuple_val);
        s_metadata_tracking = false;
        ASSERT(s_metadata_allocated > 0);
        printf("I balance %s record arguments: %zu allocations, %zu releases.\n", borrowed ? "borrowed" : "copied", s_metadata_allocated, s_metadata_released);
        ASSERT_EQ(s_metadata_allocated, s_metadata_released);
    }
}

/* I keep awaited records in my active journal and cached task results alive
 * for their explicit C owner after the creating environment clears. */
static void coroutine_record_custody(void) {
    const char *source =
        "struct Item { value: int }\n"
        "extern fn coro_spawn(worker: fn() -> Item) -> int\n"
        "async fn echo(item: Item) -> Item { return item }\n"
        "shadow echo { assert (== (echo Item { value: 7 }).value 7) }\n"
        "async fn make_array() -> array<int> { return [13] }\n"
        "shadow make_array { assert (== (at (make_array) 0) 13) }\n"
        "fn consume_array() -> int { let values: array<int> = (make_array) return (at values 0) }\n"
        "shadow consume_array { assert (== (consume_array) 13) }\n"
        "fn expose_array() -> array<int> { return (make_array) }\n"
        "shadow expose_array { assert (== (at (expose_array) 0) 13) }\n"
        "async fn make() -> Item { return Item { value: 9 } }\n"
        "shadow make { assert (== (make).value 9) }\n"
        "fn consume() -> int { let result: Item = (echo Item { value: 7 }) return result.value }\n"
        "shadow consume { assert (== (consume) 7) }\n"
        "fn expose() -> Item { return (echo Item { value: 11 }) }\n"
        "shadow expose { assert (== (expose).value 11) }\n"
        "fn start() -> int { unsafe { (coro_spawn make) } return 0 }\n"
        "shadow start { assert (== (start) 0) }\n"
        "fn main() -> int { return 0 }\n"
        "shadow main { assert (== (main) 0) }\n";
    RunCtx ctx;
    ASSERT(run_ctx_init(&ctx, source));
    nano_scheduler_init();
    Value scalar = call_function("consume", NULL, 0, ctx.env);
    ASSERT_EQ(scalar.type, VAL_INT); ASSERT_EQ(scalar.as.int_val, 7);
    ASSERT_EQ(call_function("consume_array", NULL, 0, ctx.env).as.int_val, 13);
    Value array = call_function("expose_array", NULL, 0, ctx.env);
    ASSERT_EQ(array.type, VAL_ARRAY);
    Value exposed = call_function("expose", NULL, 0, ctx.env);
    ASSERT_EQ(exposed.type, VAL_STRUCT);
    ASSERT_EQ(call_function("start", NULL, 0, ctx.env).as.int_val, 0);
    ASSERT_EQ(nano_scheduler_pending_count(), 1);
    int id = -1;
    for (int i = 0; i < MAX_COROUTINES; ++i) {
        if (g_scheduler.coroutines[i].id < 0) continue;
        ASSERT_EQ(id, -1); id = g_scheduler.coroutines[i].id;
    }
    ASSERT(id >= 0);
    env_clear_variables(ctx.env);
    nano_scheduler_run_until_done();
    ASSERT(nano_coro_is_done(id));
    Value cached = nano_coro_result(id);
    ASSERT_EQ(cached.type, VAL_STRUCT);
    ASSERT(nano_coro_release(id));
    run_ctx_free(&ctx);
    ASSERT_EQ(eval_test_record_field(exposed, "value").as.int_val, 11);
    ASSERT_EQ(eval_test_record_field(cached, "value").as.int_val, 9);
    ASSERT(exposed.as.struct_val != cached.as.struct_val);
    release_caller_record(exposed);
    release_caller_record(cached);
    ASSERT_EQ(array.as.array_val->length, 1);
    ASSERT_EQ(((int64_t *)array.as.array_val->data)[0], 13);
    free(array.as.array_val->data); free(array.as.array_val);
    puts("I retire awaited internal records and preserve pending-task/C-return record custody.");
}

int main(void) {
    ASSERT_EQ(setvbuf(stdout, NULL, _IONBF, 0), 0);
    source_globals();
    caller_and_legacy_inputs();
    nested_copy_aliases();
    nested_literal_inputs();
    nested_literal_unwind();
    copied_literal_arguments();
    spread_literal_inputs();
    spread_literal_unwind();
    spread_literal_refusal();
    union_literal_inputs();
    union_literal_unwind();
    union_literal_private();
    union_literal_returned_record();
    coroutine_record_custody();
    return 0;
}
