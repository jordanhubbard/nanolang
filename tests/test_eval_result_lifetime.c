/* I separate a C helper return from an internal Result construction. */
#define main original_eval_suite_main
#include "test_eval.c"
#undef main
#include "../src/eval/carrier_runtime.h"

const char *result_ffi_text(int64_t value) { (void)value; return "mapped"; }

static const char *result_source =
    "struct CallbackRecord { action: fn(int) -> int, text: string }\n"
    "union ResultBoundary { Ok { value: int }, Err { value: int } }\n"
    "fn nested(value: int) -> ResultBoundary { return ResultBoundary.Ok { value: value } }\n"
    "shadow nested { assert (result_is_ok (nested 7)) }\n"
    "fn pair(value: int) -> (int, int) { return (value, 9) }\n"
    "shadow pair { assert (== (pair 7).0 7) }\n"
    "fn numbers(value: int) -> array<int> { return [value, 9] }\n"
    "shadow numbers { assert (== (array_length (numbers 7)) 2) }\n"
    "fn same(value: ResultBoundary) -> ResultBoundary { return value }\n"
    "shadow same { assert (result_is_ok (same ResultBoundary.Ok { value: 7 })) }\n"
    "extern fn result_ffi_text(value: int) -> string\n"
    "fn text(value: int) -> string { return \"mapped\" }\n"
    "shadow text { assert (== (text 7) \"mapped\") }\n"
    "fn identity(value: int) -> int { return value }\n"
    "shadow identity { assert (== (identity 7) 7) }\n"
    "fn callable(value: int) -> fn(int) -> int { return identity }\n"
    "shadow callable { let action: fn(int) -> int = (callable 7) assert (== (action 7) 7) }\n"
    "fn record(value: int) -> CallbackRecord { return CallbackRecord { action: identity, text: \"record\" } }\n"
    "shadow record { assert (== (record 7).text \"record\") }\n"
    "fn internal() -> int { let result: ResultBoundary = (result_map ResultBoundary.Ok { value: 7 } nested) return 7 }\n"
    "shadow internal { assert (== (internal) 7) }\n"
    "fn main() -> int { return 0 }\n"
    "shadow main { assert (== (main) 0) }\n";

static void release_result(Value value) {
    if (value.type == VAL_UNION) {
        UnionValue *u = value.as.union_val;
        for (int i = 0; i < u->field_count; ++i) {
            release_result(u->field_values[i]);
            free(u->field_names[i]);
        }
        free(u->field_names); free(u->field_values);
        free(u->union_name); free(u->variant_name); free(u);
    } else if (value.type == VAL_TUPLE) {
        TupleValue *t = value.as.tuple_val;
        for (int i = 0; i < t->element_count; ++i) release_result(t->elements[i]);
        free(t->elements); free(t);
    } else if (value.type == VAL_ARRAY) {
        free(value.as.array_val->data); free(value.as.array_val);
    } else if (value.type == VAL_STRING) {
        if (gc_is_managed(value.as.string_val)) gc_release(value.as.string_val);
        else free(value.as.string_val);
    } else if (value.type == VAL_FUNCTION) {
        free((char *)value.as.function_val.function_name);
        free_function_signature(value.as.function_val.signature);
    } else if (value.type == VAL_STRUCT) {
        StructValue *r = value.as.struct_val;
        for (int i = 0; i < r->field_count; ++i) release_result(r->field_values[i]);
        release_struct_carrier_names(r); free(r->field_values); free(r);
    }
}

static void c_helper_return(int mode) {
    RunCtx ctx; ASSERT(run_ctx_init(&ctx, result_source));
    char *fields[] = {"value"}; Value input = create_int(7);
    Value packet = create_union("ResultBoundary", 0, "Ok", fields, &input, 1);
    Value callback = create_void(); callback.type = VAL_FUNCTION;
    callback.as.function_val.function_name = mode == 2 ? "pair" : mode == 3 ? "numbers" : "nested";
    Value args[] = {packet, callback};
    Value result = mode == 0 ? builtin_result_and_then(args, ctx.env) : builtin_result_map(args, ctx.env);
    ASSERT_EQ(result.type, VAL_UNION);
    ASSERT(!env_journal_owns(ctx.env, result));
    Value child = mode == 0 ? result : result.as.union_val->field_values[0];
    ASSERT(!env_journal_owns(ctx.env, child));
    if (child.type == VAL_ARRAY) ASSERT(!env_owns_shadow_array(ctx.env, child.as.array_val));
    run_ctx_free(&ctx);
    if (child.type == VAL_UNION) { ASSERT_EQ(child.as.union_val->field_values[0].as.int_val, 7); }
    else if (child.type == VAL_TUPLE) { ASSERT_EQ(child.as.tuple_val->elements[0].as.int_val, 7); }
    else { ASSERT_EQ(child.type, VAL_ARRAY); ASSERT_EQ(((int64_t *)child.as.array_val->data)[0], 7); }
    release_result(result); release_result(packet);
    printf("I preserve my C Result helper graph in mode %d.\n", mode);
}

static void internal_retirement(void) {
    RunCtx ctx; ASSERT(run_ctx_init(&ctx, result_source));
    size_t before = env_journal_reclaimed_values();
    Value result = call_function("internal", NULL, 0, ctx.env);
    ASSERT_EQ(result.type, VAL_INT); ASSERT_EQ(result.as.int_val, 7);
    run_ctx_free(&ctx);
    size_t retired = env_journal_reclaimed_values() - before;
    printf("I retire internal Result constructors: %zu / 3.\n", retired);
    ASSERT_EQ(retired, 3);
}

#ifndef NANO_RESULT_LIFETIME_BASELINE
static void copied_payload(int mode) {
    bool started_ffi = mode == 5 && !ffi_loader_is_initialized();
    if (started_ffi) ASSERT(ffi_loader_init(false));
    RunCtx ctx; ASSERT(run_ctx_init(&ctx, result_source));
    GCStats before = gc_get_stats();
    char *fields[] = {"value"}; Value input = create_int(7);
    Value packet = create_union("ResultBoundary", 0, "Ok", fields, &input, 1);
    Value callback = create_void(); callback.type = VAL_FUNCTION;
    callback.as.function_val.function_name = mode == 5 ? "result_ffi_text" : mode == 6 ? "callable" : "record";
    Value args[] = {packet, callback};
    Value result = builtin_result_map(args, ctx.env);
    ASSERT_EQ(result.type, VAL_UNION);
    Value child = result.as.union_val->field_values[0];
    run_ctx_free(&ctx);
    if (mode == 5) {
        ASSERT_EQ(child.type, VAL_STRING);
        ASSERT(strcmp(child.as.string_val, "mapped") == 0);
        ASSERT_EQ(gc_get_header(child.as.string_val)->ref_count, 1);
    } else if (mode == 6) {
        ASSERT_EQ(child.type, VAL_FUNCTION);
        ASSERT(strcmp(child.as.function_val.function_name, "identity") == 0);
        ASSERT_NOT_NULL(child.as.function_val.signature);
    } else {
        ASSERT_EQ(child.type, VAL_STRUCT);
        Value text = eval_test_record_field(child, "text");
        Value action = eval_test_record_field(child, "action");
        ASSERT(strcmp(text.as.string_val, "record") == 0);
        ASSERT_EQ(gc_get_header(text.as.string_val)->ref_count, 1);
        ASSERT(strcmp(action.as.function_val.function_name, "identity") == 0);
        ASSERT_NOT_NULL(action.as.function_val.signature);
    }
    release_result(result); release_result(packet);
    if (mode == 5) {
        ASSERT_EQ(gc_get_stats().num_objects, before.num_objects);
        ASSERT_EQ(gc_get_stats().current_usage, before.current_usage);
    }
    if (started_ffi) ffi_loader_shutdown();
    printf("I preserve and release copied Result payload mode %d.\n", mode);
}

static void carrier_callback_string(void) {
    RunCtx ctx; ASSERT(run_ctx_init(&ctx, result_source));
    ASSERT(env_carrier_enable_strings(ctx.env));
    GCStats before = gc_get_stats();
    env_carrier_enter(ctx.env);
    char *fields[] = {"value"}; Value input = create_int(7);
    Value packet = create_union("ResultBoundary", 0, "Ok", fields, &input, 1);
    Value callback = create_void(); callback.type = VAL_FUNCTION;
    callback.as.function_val.function_name = "text";
    Value args[] = {packet, callback};
    Value result = builtin_result_map(args, ctx.env);
    ASSERT_EQ(gc_get_stats().num_objects, before.num_objects + 2);
    env_carrier_leave_value(ctx.env, create_void(), false);
    ASSERT_EQ(gc_get_stats().num_objects, before.num_objects + 1);
    run_ctx_free(&ctx);
    Value child = result.as.union_val->field_values[0];
    ASSERT_EQ(child.type, VAL_STRING);
    ASSERT(strcmp(child.as.string_val, "mapped") == 0);
    ASSERT_EQ(gc_get_header(child.as.string_val)->ref_count, 1);
    release_result(result); release_result(packet);
    ASSERT_EQ(gc_get_stats().num_objects, before.num_objects);
    ASSERT_EQ(gc_get_stats().current_usage, before.current_usage);
    puts("I preserve my active private STRING frame reference until its own retirement.");
}

static void retained_aliases(void) {
    RunCtx ctx; ASSERT(run_ctx_init(&ctx, result_source));
    char *fields[] = {"value"}; Value input = create_int(7);
    Value child = create_union("ResultBoundary", 0, "Ok", fields, &input, 1);
    Value packet = create_union("ResultBoundary", 0, "Ok", fields, &child, 1);
    Value callback = create_void(); callback.type = VAL_FUNCTION;
    callback.as.function_val.function_name = "same";
    Value args[] = {packet, callback};
    Value alias = builtin_result_and_then(args, ctx.env);
    ASSERT(alias.as.union_val == child.as.union_val);
    ASSERT(!env_journal_owns(ctx.env, alias));
    Value err = env_create_owned_union(ctx.env, "ResultBoundary", 1, "Err", fields, &input, 1);
    args[0] = err;
    ASSERT(builtin_result_map_internal(args, ctx.env).as.union_val == err.as.union_val);
    ASSERT(builtin_result_and_then_internal(args, ctx.env).as.union_val == err.as.union_val);
    ASSERT(env_journal_owns(ctx.env, err));
    ASSERT(builtin_result_map(args, ctx.env).as.union_val == err.as.union_val);
    ASSERT(!env_journal_owns(ctx.env, err));
    ASSERT(builtin_result_and_then(args, ctx.env).as.union_val == err.as.union_val);
    /* A C-owned Err retains its exact input identity too. */
    Value c_err = create_union("ResultBoundary", 1, "Err", fields, &input, 1);
    args[0] = c_err;
    ASSERT(builtin_result_map(args, ctx.env).as.union_val == c_err.as.union_val);
    ASSERT(builtin_result_and_then(args, ctx.env).as.union_val == c_err.as.union_val);
    run_ctx_free(&ctx);
    ASSERT_EQ(alias.as.union_val->field_values[0].as.int_val, 7);
    ASSERT_EQ(err.as.union_val->field_values[0].as.int_val, 7);
    release_result(packet); release_result(err); release_result(c_err);
    puts("I preserve C-owned and Err aliases without adopting their input graphs.");
}

static void source_shadows(void) {
    RunCtx ctx; ASSERT(run_ctx_init(&ctx, result_source));
    ASSERT(run_shadow_tests(ctx.program, ctx.env, false));
    run_ctx_free(&ctx);
}
#endif

int main(int argc, char **argv) {
    ASSERT_EQ(setvbuf(stdout, NULL, _IONBF, 0), 0);
    if (argc > 1) {
        int mode = atoi(argv[1]);
#ifndef NANO_RESULT_LIFETIME_BASELINE
        if (mode == 8) { carrier_callback_string(); return 0; }
        if (mode >= 5) { copied_payload(mode); return 0; }
#endif
        if (mode == 4) internal_retirement(); else c_helper_return(mode);
    } else {
        for (int mode = 0; mode < 4; ++mode) c_helper_return(mode);
        internal_retirement();
#ifndef NANO_RESULT_LIFETIME_BASELINE
        retained_aliases();
        source_shadows();
        for (int mode = 5; mode < 8; ++mode) copied_payload(mode);
        carrier_callback_string();
#endif
    }
    return 0;
}
