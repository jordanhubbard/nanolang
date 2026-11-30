/* I retire constructor-owned runtime graphs without adopting C/global roots. */
#define main original_eval_suite_main
#include "test_eval.c"
#undef main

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
#ifndef NANO_VALUE_JOURNAL_BASELINE
    constructor_generations();
    nonrecursive_retirement();
#endif
    return 0;
}
