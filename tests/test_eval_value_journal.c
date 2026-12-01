/* I retire constructor-owned runtime graphs without adopting C/global roots. */
#define main original_eval_suite_main
#include "test_eval.c"
#undef main

const char *journal_ffi_text(void) { return "extern"; }

static void journal_release_record(Value value) {
    StructValue *record = value.as.struct_val;
    for (int i = 0; i < record->field_count; ++i) {
        Value field = record->field_values[i];
        if (field.type == VAL_STRUCT) journal_release_record(field);
        else if (field.type == VAL_STRING) {
            if (gc_is_managed(field.as.string_val)) gc_release(field.as.string_val);
            else free(field.as.string_val);
        } else if (field.type == VAL_FUNCTION) {
            nano_test_metadata_free(field.as.function_val.function_name);
            free_function_signature(field.as.function_val.signature);
        }
    }
    release_struct_carrier_names(record);
    free(record->field_values); free(record);
}

static void runtime_locals(void) {
    const char *source =
        "struct Leaf { action: fn(int) -> int, text: string }\n"
        "union Packet { Data { child: Leaf } }\n"
        "fn journal_target(x: int) -> int { return x }\n"
        "shadow journal_target { assert (== (journal_target 7) 7) }\n"
        "fn copy(value: Leaf) -> int { let duplicate: Leaf = value let action: fn(int) -> int = duplicate.action return (action 7) }\n"
        "shadow copy { assert (== (copy Leaf { action: journal_target, text: \"argument\" }) 7) }\n"
        "fn exercise() -> int { let mut local: Leaf = Leaf { action: journal_target, text: \"local\" } "
        "let pair: (Leaf, int) = (local, 7) let packet: Packet = Packet.Data { child: local } "
        "let answer: int = match packet { Data(payload) => (copy payload.child) } "
        "set local Leaf { action: journal_target, text: \"replacement\" } "

        "return (+ answer pair.1) }\n"
        "shadow exercise { assert (== (exercise) 14) }\n"
        "fn main() -> int { return 0 }\n"
        "shadow main { assert (== (main) 0) }\n";
    s_metadata_allocated = s_metadata_released = 0;
    s_metadata_target = "journal_target";
    s_metadata_tracking = true;
    RunCtx ctx;
    ASSERT(run_ctx_init(&ctx, source));
    ASSERT(run_shadow_tests(ctx.program, ctx.env, false));
    for (int i = 0; i < 3; ++i) {
        Value value = call_function("exercise", NULL, 0, ctx.env);
        ASSERT_EQ(value.type, VAL_INT); ASSERT_EQ(value.as.int_val, 14);
    }
    run_ctx_free(&ctx);
    s_metadata_tracking = false;
    printf("I balance default local/parameter/match/union/tuple callable metadata: %zu / %zu.\n", s_metadata_allocated, s_metadata_released);
    ASSERT(s_metadata_allocated > 0);
    ASSERT_EQ(s_metadata_allocated, s_metadata_released);
}

static void returned_replacement(void) {
    const char *source =
        "struct Leaf { action: fn(int) -> int, text: string }\n"
        "fn journal_return_target(x: int) -> int { return x }\n"
        "shadow journal_return_target { assert (== (journal_return_target 7) 7) }\n"
        "fn give() -> Leaf { let mut result: Leaf = Leaf { action: journal_return_target, text: \"old\" } "
        "let text: string = \"borrowed\" return result }\n"
        "shadow give { assert (== (give).text \"old\") }\n"
        "fn main() -> int { return 0 }\n"
        "shadow main { assert (== (main) 0) }\n";
    s_metadata_allocated = s_metadata_released = 0;
    s_metadata_target = "journal_return_target";
    s_metadata_tracking = true;
    RunCtx ctx;
    ASSERT(run_ctx_init(&ctx, source));
    /* I preserve the source refusal for heap-bearing exclusive borrows. These
     * interior writes are an explicit synthetic runtime descriptor probe. */
    Function *give = env_get_function(ctx.env, "give");
    ASSERT(give && give->body && give->body->type == AST_BLOCK);
    ASTNode **saved_statements = give->body->as.block.statements;
    int saved_count = give->body->as.block.count;
    ASSERT_EQ(saved_count, 3);
    ASTNode text = {.type = AST_IDENTIFIER}; text.as.identifier = "text";
    ASTNode action = {.type = AST_IDENTIFIER}; action.as.identifier = "journal_return_target";
    ASTNode set_text = {.type = AST_SET}, set_action = {.type = AST_SET};
    set_text.as.set.name = "result"; set_text.as.set.field_name = "text"; set_text.as.set.value = &text;
    set_action.as.set.name = "result"; set_action.as.set.field_name = "action"; set_action.as.set.value = &action;
    ASTNode *statements[] = {saved_statements[0], saved_statements[1], &set_text, &set_text, &set_action, saved_statements[2]};
    give->body->as.block.statements = statements;
    give->body->as.block.count = 6;
    Value value = call_function("give", NULL, 0, ctx.env);
    give->body->as.block.statements = saved_statements;
    give->body->as.block.count = saved_count;
    ASSERT_EQ(value.type, VAL_STRUCT);
    ASSERT(strcmp(eval_test_record_field(value, "text").as.string_val, "borrowed") == 0);
    run_ctx_free(&ctx);
    char *returned_text = eval_test_record_field(value, "text").as.string_val;
    ASSERT(gc_is_managed(returned_text));
    ASSERT_EQ(gc_get_header(returned_text)->ref_count, 1);
    ASSERT(strcmp(eval_test_record_field(value, "text").as.string_val, "borrowed") == 0);
    ASSERT(strcmp(eval_test_record_field(value, "action").as.function_val.function_name, "journal_return_target") == 0);
    journal_release_record(value);
    s_metadata_tracking = false;
    ASSERT(s_metadata_allocated > 0); ASSERT_EQ(s_metadata_allocated, s_metadata_released);
}

/* I probe a borrowed qualified-global read through the existing runtime
 * descriptor route; I do not widen source interior-mutation admission. */
static void qualified_global_store(void) {
    const char *source =
        "struct Leaf { action: fn(int) -> int, text: string }\n"
        "let shared_text: string = \"global\"\n"
        "fn journal_qualified_target(x: int) -> int { return x }\n"
        "shadow journal_qualified_target { assert (== (journal_qualified_target 7) 7) }\n"
        "fn give() -> Leaf { let result: Leaf = Leaf { action: journal_qualified_target, text: \"old\" } return result }\n"
        "shadow give { assert (== (give).text \"old\") }\n"
        "fn main() -> int { return 0 }\n"
        "shadow main { assert (== (main) 0) }\n";
    s_metadata_allocated = s_metadata_released = 0;
    s_metadata_target = "journal_qualified_target";
    s_metadata_tracking = true;
    RunCtx ctx;
    ASSERT(run_ctx_init(&ctx, source));
    Symbol *shared = env_get_var(ctx.env, "shared_text");
    ASSERT(shared && shared->global_declaration);
    char *pointer = shared->value.as.string_val;
    ASSERT(gc_is_managed(pointer));
    ASSERT_EQ(gc_get_header(pointer)->ref_count, 1);
    Function *give = env_get_function(ctx.env, "give");
    ASSERT(give && give->body && give->body->as.block.count == 2);
    ASTNode **saved = give->body->as.block.statements;
    ASTNode object = {.type = AST_IDENTIFIER}; object.as.identifier = "module";
    ASTNode read = {.type = AST_FIELD_ACCESS};
    read.checked_global = shared->global_declaration;
    read.as.field_access.object = &object; read.as.field_access.field_name = "shared_text";
    ASTNode write = {.type = AST_SET};
    write.as.set.name = "result"; write.as.set.field_name = "text"; write.as.set.value = &read;
    ASTNode *body[] = {saved[0], &write, saved[1]};
    give->body->as.block.statements = body; give->body->as.block.count = 3;
    Value value = call_function("give", NULL, 0, ctx.env);
    give->body->as.block.statements = saved; give->body->as.block.count = 2;
    ASSERT_EQ(value.type, VAL_STRUCT);
    ASSERT(eval_test_record_field(value, "text").as.string_val == pointer);
    ASSERT_EQ(gc_get_header(pointer)->ref_count, 2);
    run_ctx_free(&ctx);
    ASSERT(gc_is_managed(pointer)); ASSERT_EQ(gc_get_header(pointer)->ref_count, 1);
    ASSERT(strcmp(pointer, "global") == 0);
    journal_release_record(value);
    ASSERT(!gc_is_managed(pointer));
    s_metadata_tracking = false;
    ASSERT(s_metadata_allocated > 0); ASSERT_EQ(s_metadata_allocated, s_metadata_released);
    puts("I retain one qualified-global STRING reference for the caller.");
}

/* Calls can return a fresh string or borrow an argument. I observe the
 * actual reference, including propagation through a selected branch. */
static void string_store_origins(void) {
    const char *source =
        "struct Leaf { action: fn(int) -> int, text: string }\n"
        "let shared_text: string = \"global\"\n"
        "fn journal_origin_target(x: int) -> int { return x }\n"
        "shadow journal_origin_target { assert (== (journal_origin_target 7) 7) }\n"
        "fn many(a: string, b: string, c: string, d: string, e: string, f: string, g: string, h: string, i: string, j: string, k: string, l: string, m: string, n: string, o: string, p: string, q: string) -> string { return q }\n"
        "shadow many { assert (== (many \"x\" \"x\" \"x\" \"x\" \"x\" \"x\" \"x\" \"x\" \"x\" \"x\" \"x\" \"x\" \"x\" \"x\" \"x\" \"x\" \"last\") \"last\") }\n"
        "fn global_result() -> string { return shared_text }\n"
        "shadow global_result { assert (== (global_result) shared_text) }\n"
        "async fn async_text() -> string { return shared_text }\n"
        "shadow async_text { assert (== (async_text) shared_text) }\n"
        "extern fn journal_ffi_text() -> string\n"
        "fn give() -> Leaf { let result: Leaf = Leaf { action: journal_origin_target, text: \"old\" } return result }\n"
        "shadow give { assert (== (give).text \"old\") }\n"
        "fn main() -> int { return 0 }\n"
        "shadow main { assert (== (main) 0) }\n";
    for (int mode = 0; mode < 9; ++mode) {
        s_metadata_allocated = s_metadata_released = 0;
        s_metadata_target = "journal_origin_target"; s_metadata_tracking = true;
        RunCtx ctx; ASSERT(run_ctx_init(&ctx, source));
        Function *give = env_get_function(ctx.env, "give");
        ASSERT(give && give->body && give->body->as.block.count == 2);
        ASTNode **saved = give->body->as.block.statements;
        ASTNode left = {.type = AST_STRING}; left.as.string_val = "fresh";
        ASTNode right = {.type = AST_STRING}; right.as.string_val = "value";
        ASTNode global = {.type = AST_IDENTIFIER}; global.as.identifier = "shared_text";
        ASTNode call = {.type = AST_CALL};
        ASTNode *args[17];
        for (int i = 0; i < 17; ++i) args[i] = i % 2 ? &global : &left;
        args[0] = mode == 1 ? &global : &left; args[1] = &right;
        call.as.call.name = mode == 0 ? "str_concat" : "to_string";
        call.as.call.args = args; call.as.call.arg_count = mode == 0 ? 2 : 1;
        ASTNode function = {.type = AST_IDENTIFIER}; function.as.identifier = "global_result";
        if (mode == 5) { call.as.call.name = "many"; call.as.call.arg_count = 17; }
        if (mode == 6) { call.as.call.name = NULL; call.as.call.func_expr = &function; call.as.call.arg_count = 0; }
        if (mode == 7) { call.as.call.name = "async_text"; call.as.call.arg_count = 0; }
        if (mode == 8) { call.as.call.name = "journal_ffi_text"; call.as.call.arg_count = 0; }
        ASTNode condition = {.type = AST_BOOL}; condition.as.bool_val = true;
        ASTNode branch = {.type = AST_IF}; branch.as.if_stmt.condition = &condition;
        branch.as.if_stmt.then_branch = mode == 3 ? &global : &left;
        branch.as.if_stmt.else_branch = &right;
        ASTNode write = {.type = AST_SET}; write.as.set.name = "result"; write.as.set.field_name = "text";
        write.as.set.value = mode == 3 || mode == 4 ? &branch : &call;
        ASTNode *body[] = {saved[0], &write, saved[1]};
        give->body->as.block.statements = body; give->body->as.block.count = 3;
        bool started_ffi = mode == 8 && !ffi_loader_is_initialized();
        if (started_ffi) ASSERT(ffi_loader_init(false));
        Value value = call_function("give", NULL, 0, ctx.env);
        give->body->as.block.statements = saved; give->body->as.block.count = 2;
        ASSERT_EQ(value.type, VAL_STRUCT);
        Value field = eval_test_record_field(value, "text"); ASSERT_EQ(field.type, VAL_STRING);
        char *pointer = field.as.string_val;
        ASSERT(gc_is_managed(pointer));
        bool borrowed = mode == 1 || mode == 3;
        ASSERT_EQ(gc_get_header(pointer)->ref_count, borrowed ? 2 : 1);
        const char *expected = borrowed || mode == 6 || mode == 7 ? "global" : mode == 0 ? "freshvalue" : mode == 8 ? "extern" : "fresh";
        ASSERT(strcmp(pointer, expected) == 0);
        run_ctx_free(&ctx);
        ASSERT(gc_is_managed(pointer)); ASSERT_EQ(gc_get_header(pointer)->ref_count, 1);
        journal_release_record(value); ASSERT(!gc_is_managed(pointer));
        s_metadata_tracking = false;
        ASSERT(s_metadata_allocated > 0); ASSERT_EQ(s_metadata_allocated, s_metadata_released);
        if (started_ffi) ffi_loader_shutdown();
        printf("I preserve actual STRING call/branch origin mode %d.\n", mode);
    }
}

#ifndef NANO_VALUE_JOURNAL_BASELINE
/* I observe retirement before clear, so an exit-only collector cannot pass. */
static void immediate_literal_retirement(void) {
    const char *source =
        "struct Leaf { action: fn(int) -> int, text: string }\n"
        "struct Holder { child: Leaf }\n"
        "fn journal_immediate_target(x: int) -> int { return x }\n"
        "shadow journal_immediate_target { assert (== (journal_immediate_target 7) 7) }\n"
        "fn consume(value: Holder) -> int { return 7 }\n"
        "shadow consume { assert (== (consume Holder { child: Leaf { action: journal_immediate_target, text: \"argument\" } }) 7) }\n"
        "fn exercise() -> int { return (consume Holder { child: Leaf { action: journal_immediate_target, text: \"argument\" } }) }\n"
        "shadow exercise { assert (== (exercise) 7) }\n"
        "fn arrays() -> int { let values: array<Leaf> = [Leaf { action: journal_immediate_target, text: \"first\" }, Leaf { action: journal_immediate_target, text: \"second\" }] return (array_length values) }\n"
        "shadow arrays { assert (== (arrays) 2) }\n"
        "fn main() -> int { return 0 }\n"
        "shadow main { assert (== (main) 0) }\n";
    for (int array = 0; array < 2; ++array) {
        s_metadata_allocated = s_metadata_released = 0;
        s_metadata_target = "journal_immediate_target"; s_metadata_tracking = true;
        RunCtx ctx;
        ASSERT(run_ctx_init(&ctx, source));
        size_t before = env_journal_reclaimed_values();
        Value value = call_function(array ? "arrays" : "exercise", NULL, 0, ctx.env);
        ASSERT_EQ(value.type, VAL_INT); ASSERT_EQ(value.as.int_val, array ? 2 : 7);
        size_t immediate = env_journal_reclaimed_values() - before;
        printf("I observe immediate literal retirement: array=%d count=%zu.\n", array, immediate);
        ASSERT_EQ(immediate, array ? 2 : 3);
        run_ctx_free(&ctx);
        ASSERT_EQ(env_journal_reclaimed_values() - before, array ? 4 : 5);
        s_metadata_tracking = false;
        ASSERT(s_metadata_allocated > 0); ASSERT_EQ(s_metadata_allocated, s_metadata_released);
    }
}
#endif

#ifndef NANO_VALUE_JOURNAL_BASELINE
static void constructor_generations(void) {
    GCStats baseline = gc_get_stats();
    for (int tracked = 0; tracked < 2; ++tracked) {
        Environment *env = create_environment();
        char *names[] = {"text"}; Value text = create_string("old");
        Value value = env_create_owned_struct(env, "Leaf", names, &text, 1);
        gc_release(text.as.string_val);
        ASSERT(env_journal_owns(env, value));
        /* I replace the owned field, then export only its current body. The
         * old string remains in immutable history, independent of that body. */
        value.as.struct_val->field_values[0] = create_int(7);
        env_export_shadow_value(env, value);
        ASSERT(!env_journal_owns(env, value));
        StructValue *address = value.as.struct_val;
        release_struct_carrier_names(address); free(address->field_values);
        text = create_string("new");
        Value replacement = create_struct("Leaf", names, &text, 1);
        gc_release(text.as.string_val);
        *address = *replacement.as.struct_val;
        free(replacement.as.struct_val);
        replacement.as.struct_val = address;
        /* I deliberately reuse the same caller-owned body address. A raw C
         * replacement grants no ownership; explicit constructor registration does. */
        ASSERT(!env_journal_owns(env, replacement));
        size_t before = env_journal_reclaimed_values();
        if (tracked) env_journal_record(env, replacement, true);
        env_clear_variables(env);
        ASSERT_EQ(env_journal_reclaimed_values() - before, (size_t)tracked);
        if (!tracked) {
            ASSERT(strcmp(replacement.as.struct_val->field_values[0].as.string_val, "new") == 0);
            journal_release_record(replacement);
        }
        env_clear_variables(env);
        free_environment(env);
        ASSERT_EQ(gc_get_stats().num_objects, baseline.num_objects);
        ASSERT_EQ(gc_get_stats().current_usage, baseline.current_usage);
    }
}

/* I reuse the same still-allocated caller body for a new generation. The
 * parent's immutable old edge must not acquire or retire that new value. */
static void stale_constructor_child(void) {
    Environment *env = create_environment();
    char *leaf_fields[] = {"number"}, *parent_fields[] = {"child"};
    Value number = create_int(7);
    Value source = env_create_owned_struct(env, "Leaf", leaf_fields, &number, 1);
    Value parent = env_create_owned_struct(env, "Holder", parent_fields, &source, 1);
    Value old_child = parent.as.struct_val->field_values[0];
    env_export_shadow_value(env, old_child);
    ASSERT(!env_journal_owns(env, old_child));
    StructValue *address = old_child.as.struct_val;
    release_struct_carrier_names(address); free(address->field_values);
    number = create_int(8);
    Value replacement = create_struct("Leaf", leaf_fields, &number, 1);
    *address = *replacement.as.struct_val; free(replacement.as.struct_val);
    replacement.as.struct_val = address;
    env_journal_record(env, replacement, true);
    ASSERT(env_journal_owns(env, replacement));
    size_t before = env_journal_reclaimed_values();
    ASSERT(env_journal_discard_fresh(env, parent));
    ASSERT_EQ(env_journal_reclaimed_values() - before, 1);
    ASSERT(env_journal_owns(env, replacement));
    ASSERT_EQ(replacement.as.struct_val->field_values[0].as.int_val, 8);
    free_environment(env);
    ASSERT_EQ(env_journal_reclaimed_values() - before, 3);
    puts("I preserve a new child generation across retirement of its old parent edge.");
}

static void nonrecursive_retirement(void) {
    for (int exported = 0; exported < 2; ++exported) {
        Environment *env = create_environment();
        Value value = create_void();
        const int count = 50001;
        for (int i = 0; i < count; ++i) value = env_create_owned_tuple(env, &value, 1);
        if (exported) env_export_shadow_value(env, value);
        size_t before = env_journal_reclaimed_values();
        env_clear_variables(env);
        ASSERT_EQ(env_journal_reclaimed_values() - before, exported ? 0 : (size_t)count);
        if (exported) {
            int retired = 0;
            while (value.type == VAL_TUPLE) {
                TupleValue *tuple = value.as.tuple_val;
                value = tuple->elements[0]; free_tuple(tuple); ++retired;
            }
            ASSERT_EQ(retired, count);
        }
        env_clear_variables(env); free_environment(env);
    }
}
#endif

int main(void) {
    ASSERT_EQ(setvbuf(stdout, NULL, _IONBF, 0), 0);
    runtime_locals();
    returned_replacement();
    qualified_global_store();
    string_store_origins();
#ifndef NANO_VALUE_JOURNAL_BASELINE
    immediate_literal_retirement();
    constructor_generations();
    stale_constructor_child();
    nonrecursive_retirement();
#endif
    return 0;
}
