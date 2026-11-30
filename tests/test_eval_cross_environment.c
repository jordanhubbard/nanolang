/* I install captured handler frames through their C API. Both source programs
 * are checked normally; the borrowed body/frame wiring is explicit test setup. */
#define main original_eval_suite_main
#include "test_eval.c"
#undef main

static void release_cross_value(Value value) {
    if (value.type == VAL_STRUCT) {
        StructValue *r = value.as.struct_val;
        for (int i = 0; i < r->field_count; ++i) release_cross_value(r->field_values[i]);
        release_struct_carrier_names(r); free(r->field_values); free(r);
    } else if (value.type == VAL_UNION) {
        UnionValue *u = value.as.union_val;
        for (int i = 0; i < u->field_count; ++i) {
            release_cross_value(u->field_values[i]); free(u->field_names[i]);
        }
        free(u->field_names); free(u->field_values);
        free(u->union_name); free(u->variant_name); free(u);
    } else if (value.type == VAL_TUPLE) {
        TupleValue *t = value.as.tuple_val;
        for (int i = 0; i < t->element_count; ++i) release_cross_value(t->elements[i]);
        free(t->elements); free(t);
    } else if (value.type == VAL_ARRAY) {
        free(value.as.array_val->data); free(value.as.array_val);
    }
}

static void cross_environment(int mode) {
    bool unowned_entry = mode == 8;
    bool same_environment = mode == 9;
    if (unowned_entry) mode = 0;
    if (same_environment) mode = 4;
    const char *shape = mode == 1 ? "Packet" : mode == 2 ? "(int, int)" : mode == 3 || mode == 7 ? "array<int>" : "Item";
    const char *expression = mode == 1 ? "Packet.Data { value: 7 }" : mode == 2 ? "(7, 9)" : mode == 3 || mode == 7 ? "[7, 9]" : "Item { value: 7 }";
    const char *common = "struct Item { value: int } union Packet { Data { value: int } }\n";
    char owner_source[4096], caller_source[4096], owner_shadow[1024], caller_shadow[2048];
    if (mode == 1) snprintf(owner_shadow, sizeof owner_shadow, "let result: Packet = (body) let actual: int = match result { Data(payload) => payload.value } assert (== actual 7)");
    else if (mode == 2) snprintf(owner_shadow, sizeof owner_shadow, "assert (== (body).0 7)");
    else if (mode == 3 || mode == 7) snprintf(owner_shadow, sizeof owner_shadow, "assert (== (at (body) 0) 7)");
    else if (mode == 4) snprintf(owner_shadow, sizeof owner_shadow, "assert (== (body Item { value: 7 }) 7)");
    else if (mode == 5) snprintf(owner_shadow, sizeof owner_shadow, "let xs: List<Item> = (list_Item_new) assert (== (body xs) 7) assert (== (list_Item_length xs) 1) (list_Item_free xs)");
    else snprintf(owner_shadow, sizeof owner_shadow, "assert (== (body).value 7)");
    const char *local_body = mode == 4 ? "item.value" : mode == 5 ? "7" : expression;
    const char *assertion = mode >= 4 ? "assert (== actual 7)" : mode == 1 ? "let n: int = match actual { Data(payload) => payload.value } assert (== n 7)" : mode == 2 ? "assert (== actual.0 7)" : mode == 3 ? "assert (== (at actual 0) 7)" : "assert (== actual.value 7)";
    snprintf(caller_shadow, sizeof caller_shadow, "let actual = handle { (request) } with { ask %s -> { %s } } %s", mode == 4 ? "item" : "", local_body, assertion);
    const char *body = mode == 4 ? "return item.value" : mode == 5 ? "(list_Item_push rows Item { value: 7 }) return 7" : NULL;
    if (body) {
        snprintf(owner_source, sizeof owner_source,
            "%s fn body(%s) -> int { %s } shadow body { %s } "
            "fn main() -> int { return 0 } shadow main { assert (== (main) 0) }",
            common, mode == 4 ? "item: Item" : "rows: List<Item>", body, owner_shadow);
    } else {
        snprintf(owner_source, sizeof owner_source,
            "%s fn body() -> %s { return %s } shadow body { %s } "
            "fn main() -> int { return 0 } shadow main { assert (== (main) 0) }",
            common, shape, expression, owner_shadow);
    }
    snprintf(caller_source, sizeof caller_source,
        "%s effect Transfer { ask : %s -> %s } "
        "fn request() -> %s { %s perform Transfer.ask(%s) %s } "
        "shadow request { %s } "
        "fn main() -> int { return 0 } shadow main { assert (== (main) 0) }",
        common, mode == 4 ? "Item" : "void", mode == 4 || mode == 5 ? "int" : shape,
        mode >= 4 ? "int" : shape, mode == 6 ? "let ignored =" : "return",
        mode == 4 ? "Item { value: 7 }" : "", mode == 6 ? "return 7" : "", caller_shadow);
    if (mode == 7) {
        snprintf(caller_source, sizeof caller_source,
            "%s effect Transfer { ask : void -> array<int> } "
            "fn request(sink: array<array<int>>) -> int { (array_push sink (perform Transfer.ask())) return 7 } "
            "shadow request { let sink: array<array<int>> = [] let answer = handle { (request sink) } with { ask -> { [7, 9] } } assert (== answer 7) assert (== (at (at sink 0) 0) 7) } "
            "fn main() -> int { return 0 } shadow main { assert (== (main) 0) }", common);
    }
    RunCtx owner, caller;
    ASSERT(run_ctx_init(&owner, owner_source));
    ASSERT(run_ctx_init(&caller, caller_source));
    List_int *rows = NULL;
    if (mode == 5) {
        rows = list_int_new(); ASSERT_NOT_NULL(rows);
        env_define_var(owner.env, "rows", TYPE_LIST_GENERIC, false, create_int((int64_t)(intptr_t)rows));
    }
    Function *function = env_get_function(owner.env, "body"); ASSERT_NOT_NULL(function);
    /* I borrow the checked body's final expression as an ordinary handler
     * yield. A lexical return would intentionally leave the requesting call. */
    ASSERT_EQ(function->body->type, AST_BLOCK);
    ASTNode handler = *function->body;
    int statement_count = handler.as.block.count;
    ASSERT(statement_count > 0);
    ASTNode **statements = malloc((size_t)statement_count * sizeof *statements); ASSERT_NOT_NULL(statements);
    memcpy(statements, handler.as.block.statements, (size_t)statement_count * sizeof *statements);
    ASSERT_EQ(statements[statement_count - 1]->type, AST_RETURN);
    statements[statement_count - 1] = statements[statement_count - 1]->as.return_stmt.value;
    handler.as.block.statements = statements;
    ASTNode *bodies[] = {&handler}; char *names[] = {"ask"}; char *params[] = {"item"};
    int counts[] = {mode == 4 ? 1 : 0};
    EffectHandlerFrame frame = {.effect_name = "Transfer", .handler_bodies = bodies,
        .handler_op_names = names, .handler_param_names = params,
        .handler_param_counts = counts, .handler_count = 1, .env = same_environment ? caller.env : owner.env};
    size_t before = env_journal_reclaimed_values();
    nl_effect_frame_push(&frame);
    Value sink = mode == 7 ? create_array(VAL_ARRAY, 0, 0) : create_void();
    Value result;
    if (unowned_entry) {
        Function *request = env_get_function(caller.env, "request"); ASSERT_NOT_NULL(request);
        ASSERT_EQ(request->body->as.block.count, 1);
        ASTNode *statement = request->body->as.block.statements[0]; ASSERT_EQ(statement->type, AST_RETURN);
        result = repl_eval_node(statement->as.return_stmt.value, caller.env);
    } else result = call_function("request", mode == 7 ? &sink : NULL, mode == 7 ? 1 : 0, caller.env);
    nl_effect_frame_pop();
    free(statements);
    Value held = result;
    if (mode == 5) {
        ASSERT_EQ(list_int_length(rows), 1);
        held = create_void(); held.type = VAL_STRUCT;
        held.as.struct_val = (StructValue *)(intptr_t)list_int_get(rows, 0);
    }
    if (mode == 7) {
        ASSERT_EQ(sink.as.array_val->length, 1);
        held = ((Value *)sink.as.array_val->data)[0];
    }
    if (mode < 4 || mode == 5 || mode == 7) {
        ASSERT(!env_journal_owns(owner.env, held));
        if (held.type == VAL_ARRAY) ASSERT(!env_owns_shadow_array(owner.env, held.as.array_val));
    } else {
        ASSERT_EQ(result.type, VAL_INT); ASSERT_EQ(result.as.int_val, 7);
    }
    run_ctx_free(&owner);
    size_t owner_retired = env_journal_reclaimed_values() - before;
    run_ctx_free(&caller);
    if (mode == 4 || mode == 6) {
        size_t retired = env_journal_reclaimed_values() - before;
        printf("I retire cross-environment mode %d constructors: %zu.\n", mode, retired);
        ASSERT_EQ(retired, 2);
        if (mode == 4) ASSERT_EQ(owner_retired, same_environment ? 0 : 1);
    } else {
        if (held.type == VAL_STRUCT) { ASSERT_EQ(held.as.struct_val->field_values[0].as.int_val, 7); }
        else if (held.type == VAL_UNION) { ASSERT_EQ(held.as.union_val->field_values[0].as.int_val, 7); }
        else if (held.type == VAL_TUPLE) { ASSERT_EQ(held.as.tuple_val->elements[0].as.int_val, 7); }
        else { ASSERT_EQ(held.type, VAL_ARRAY); ASSERT_EQ(((int64_t *)held.as.array_val->data)[0], 7); }
        release_cross_value(held);
    }
    if (rows) list_int_free(rows);
    if (mode == 7) { free(sink.as.array_val->data); free(sink.as.array_val); }
    printf("I preserve cross-environment handler mode %d.\n", unowned_entry ? 8 : same_environment ? 9 : mode);
}

int main(int argc, char **argv) {
    ASSERT_EQ(setvbuf(stdout, NULL, _IONBF, 0), 0);
    if (argc > 1) cross_environment(atoi(argv[1]));
    else for (int mode = 0; mode < 10; ++mode) cross_environment(mode);
    return 0;
}
