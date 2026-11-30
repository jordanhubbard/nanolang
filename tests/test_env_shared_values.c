/* I keep constructor resources alive until the last environment handle clears. */
#define main original_eval_suite_main
#include "test_eval.c"
#undef main
#include "../src/eval/carrier_runtime.h"

static void shared_record(bool reverse) {
    Environment *a = create_environment(), *b = create_environment();
    char *names[] = {"value"}; Value seven = create_int(7);
    Value value = env_create_owned_struct(a, "Shared", names, &seven, 1);
    size_t before = env_journal_reclaimed_values();
    env_share_value_graph(a, b, value);
    ASSERT(env_journal_owns(a, value)); ASSERT(env_journal_owns(b, value));
    ASSERT(env_journal_discard_fresh(b, value));
    ASSERT_EQ(env_journal_reclaimed_values() - before, 0);
    free_environment(reverse ? b : a);
    ASSERT_EQ(env_journal_reclaimed_values() - before, 0);
    ASSERT_EQ(value.as.struct_val->field_values[0].as.int_val, 7);
    free_environment(reverse ? a : b);
    ASSERT_EQ(env_journal_reclaimed_values() - before, 1);
}

static void shared_array(bool reverse) {
    Environment *a = create_environment(), *b = create_environment();
    Value value = create_array(VAL_INT, 1, 1);
    ((int64_t *)value.as.array_val->data)[0] = 7;
    env_register_shadow_array(a, value.as.array_val);
    size_t before = env_static_array_reclaim_count();
    env_share_value_graph(a, b, value);
    ASSERT(env_owns_shadow_array(a, value.as.array_val)); ASSERT(env_owns_shadow_array(b, value.as.array_val));
    free_environment(reverse ? b : a);
    ASSERT_EQ(env_static_array_reclaim_count() - before, 0);
    ASSERT_EQ(((int64_t *)value.as.array_val->data)[0], 7);
    free_environment(reverse ? a : b);
    ASSERT_EQ(env_static_array_reclaim_count() - before, 1);
}

/* I drive a mutator through an actual foreign handler inside a shadow extent. */
static void run_shared_handler(Environment *owner, Environment *caller, ASTNode *body) {
    ASTNode *bodies[] = {body}; char *names[] = {"ask"}; int counts[] = {0};
    EffectHandlerFrame frame = {.effect_name = "Transfer", .handler_bodies = bodies,
        .handler_op_names = names, .handler_param_counts = counts, .handler_count = 1, .env = owner};
    ASTNode perform = {.type = AST_EFFECT_OP}; perform.as.effect_op.effect_name = "Transfer"; perform.as.effect_op.op_name = "ask";
    ASTNode shadow = {.type = AST_SHADOW}; shadow.as.shadow.function_name = "shared_store"; shadow.as.shadow.body = &perform;
    ASTNode *items[] = {&shadow}; ASTNode program = {.type = AST_PROGRAM}; program.as.program.items = items; program.as.program.count = 1;
    nl_effect_frame_push(&frame); ASSERT(run_shadow_tests(&program, caller, false)); nl_effect_frame_pop();
}

static void shared_mutation(bool record_parent) {
    Environment *a = create_environment(), *b = create_environment(), *c = create_environment();
    Value empty = create_void(), parent;
    char *names[] = {"child"};
    if (record_parent) parent = env_create_owned_struct(a, "Parent", names, &empty, 1);
    else {
        parent = create_array(VAL_ARRAY, 0, 1);
        env_register_shadow_array(a, parent.as.array_val);
    }
    env_share_value_graph(a, b, parent); env_share_value_graph(a, c, parent);
    Value seven = create_int(7);
    Value child = record_parent ? env_create_owned_tuple(a, &seven, 1) : create_array(VAL_INT, 1, 1);
    if (!record_parent) {
        ((int64_t *)child.as.array_val->data)[0] = 7;
        env_register_shadow_array(a, child.as.array_val);
    }
    if (record_parent) {
        env_define_var(a, "shared_parent", TYPE_BORROW_MUT, false, parent);
        env_define_var(a, "shared_child", TYPE_BORROW_SHARED, false, child);
        ASTNode value = {.type = AST_IDENTIFIER}; value.as.identifier = "shared_child";
        ASTNode set = {.type = AST_SET}; set.as.set.name = "shared_parent"; set.as.set.field_name = "child"; set.as.set.value = &value;
        run_shared_handler(a, b, &set);
    } else {
        env_define_var(a, "shared_rows", TYPE_BORROW_MUT, false, parent);
        env_define_var(a, "shared_child", TYPE_BORROW_SHARED, false, child);
        ASTNode rows = {.type = AST_IDENTIFIER}; rows.as.identifier = "shared_rows";
        ASTNode item = {.type = AST_IDENTIFIER}; item.as.identifier = "shared_child";
        ASTNode *args[] = {&rows, &item};
        ASTNode call = {.type = AST_CALL}; call.as.call.name = "array_push";
        call.as.call.args = args; call.as.call.arg_count = 2;
        ASTNode done = {.type = AST_NUMBER}; done.as.number = 7;
        ASTNode *statements[] = {&call, &done};
        ASTNode block = {.type = AST_BLOCK}; block.as.block.statements = statements; block.as.block.count = 2;
        run_shared_handler(a, b, &block);
        ASSERT_EQ(parent.as.array_val->length, 1);
    }
    if (record_parent) { ASSERT(env_journal_owns(b, child)); ASSERT(env_journal_owns(c, child)); }
    else { ASSERT(env_owns_shadow_array(b, child.as.array_val)); ASSERT(env_owns_shadow_array(c, child.as.array_val)); }
    size_t records = env_journal_reclaimed_values(), arrays = env_static_array_reclaim_count();
    free_environment(a); free_environment(b);
    ASSERT_EQ(env_journal_reclaimed_values() - records, 0);
    ASSERT_EQ(env_static_array_reclaim_count() - arrays, 0);
    ASSERT_EQ(record_parent ? child.as.tuple_val->elements[0].as.int_val : ((int64_t *)child.as.array_val->data)[0], 7);
    free_environment(c);
    ASSERT_EQ(env_journal_reclaimed_values() - records, record_parent ? 2 : 0);
    ASSERT_EQ(env_static_array_reclaim_count() - arrays, record_parent ? 0 : 2);
}

static void shared_struct_array(void) {
    Environment *a = create_environment(), *b = create_environment(), *c = create_environment();
    Value parent = create_array(VAL_STRUCT, 0, 1); env_register_shadow_array(a, parent.as.array_val);
    env_share_value_graph(a, b, parent); env_share_value_graph(a, c, parent);
    char *names[] = {"value"}; Value seven = create_int(7), input = create_struct("Item", names, &seven, 1);
    env_define_var(a, "shared_rows", TYPE_BORROW_MUT, false, parent);
    env_define_var(a, "shared_item", TYPE_BORROW_SHARED, false, input);
    ASTNode rows = {.type = AST_IDENTIFIER}; rows.as.identifier = "shared_rows";
    ASTNode item = {.type = AST_IDENTIFIER}; item.as.identifier = "shared_item";
    ASTNode *args[] = {&rows, &item}; ASTNode call = {.type = AST_CALL};
    call.as.call.name = "array_push"; call.as.call.args = args; call.as.call.arg_count = 2;
    run_shared_handler(a, b, &call);
    ASSERT_EQ(parent.as.array_val->length, 1);
    Value child = create_void(); child.type = VAL_STRUCT; child.as.struct_val = ((StructValue **)parent.as.array_val->data)[0];
    ASSERT(child.as.struct_val != input.as.struct_val);
    ASSERT(env_journal_owns(a, child)); ASSERT(env_journal_owns(b, child)); ASSERT(env_journal_owns(c, child));
    size_t records = env_journal_reclaimed_values(), arrays = env_static_array_reclaim_count();
    free_environment(a); free_environment(b);
    ASSERT_EQ(env_journal_reclaimed_values() - records, 0); ASSERT_EQ(env_static_array_reclaim_count() - arrays, 0);
    ASSERT_EQ(child.as.struct_val->field_values[0].as.int_val, 7);
    free_environment(c);
    ASSERT_EQ(env_journal_reclaimed_values() - records, 1); ASSERT_EQ(env_static_array_reclaim_count() - arrays, 1);
    release_struct_carrier_names(input.as.struct_val); free(input.as.struct_val->field_values); free(input.as.struct_val);
}

static void shared_cycle(void) {
    Environment *a = create_environment(), *b = create_environment();
    Value array = create_array(VAL_STRUCT, 1, 1);
    env_register_shadow_array(a, array.as.array_val);
    char *names[] = {"rows"};
    Value root = env_create_owned_struct(a, "Cycle", names, &array, 1);
    ((StructValue **)array.as.array_val->data)[0] = root.as.struct_val;
    env_share_value_graph(a, b, root);
    size_t records = env_journal_reclaimed_values(), arrays = env_static_array_reclaim_count();
    free_environment(a);
    ASSERT_EQ(env_journal_reclaimed_values() - records, 0);
    ASSERT_EQ(env_static_array_reclaim_count() - arrays, 0);
    ASSERT(((StructValue **)array.as.array_val->data)[0] == root.as.struct_val);
    free_environment(b);
    ASSERT_EQ(env_journal_reclaimed_values() - records, 1);
    ASSERT_EQ(env_static_array_reclaim_count() - arrays, 1);
}

static void shared_export_history(void) {
    Environment *a = create_environment(), *b = create_environment();
    GCStats before = gc_get_stats();
    Value original = create_string("old"); char *names[] = {"text"};
    Value root = env_create_owned_struct(a, "Text", names, &original, 1);
    gc_release(original.as.string_val);
    char *old = root.as.struct_val->field_values[0].as.string_val;
    env_share_value_graph(a, b, root);
    Value replacement = create_string("new");
    env_journal_store_field(b, root, 0, replacement, true);
    root.as.struct_val->field_values[0] = replacement;
    env_export_shadow_value(b, root);
    ASSERT(!env_journal_owns(a, root)); ASSERT(!env_journal_owns(b, root));
    /* I can free the C-owned live body before obsolete journal resources. */
    gc_release(replacement.as.string_val);
    release_struct_carrier_names(root.as.struct_val);
    free(root.as.struct_val->field_values); free(root.as.struct_val);
    free_environment(a); ASSERT(gc_is_managed(old));
    free_environment(b); ASSERT(!gc_is_managed(old));
    ASSERT_EQ(gc_get_stats().num_objects, before.num_objects);
    ASSERT_EQ(gc_get_stats().current_usage, before.current_usage);
}

static void borrowed_and_carrier(void) {
    Environment *a = create_environment(), *b = create_environment();
    char *names[] = {"value"}; Value seven = create_int(7);
    Value raw = create_struct("C", names, &seven, 1);
    env_share_value_graph(a, b, raw);
    ASSERT(!env_journal_owns(a, raw)); ASSERT(!env_journal_owns(b, raw));
    ASSERT(env_carrier_enable(b));
    Value root = env_create_owned_struct(a, "Default", names, &seven, 1);
    env_share_value_graph(a, b, root);
    ASSERT(!env_journal_owns(a, root)); ASSERT(!env_journal_owns(b, root));
    free_environment(a); free_environment(b);
    ASSERT_EQ(raw.as.struct_val->field_values[0].as.int_val, 7);
    ASSERT_EQ(root.as.struct_val->field_values[0].as.int_val, 7);
    release_struct_carrier_names(raw.as.struct_val);
    free(raw.as.struct_val->field_values); free(raw.as.struct_val);
    release_struct_carrier_names(root.as.struct_val);
    free(root.as.struct_val->field_values); free(root.as.struct_val);
}

/* I reuse still-allocated C body addresses deliberately, independent of malloc. */
static void shared_generation_reuse(bool array) {
    Environment *a = create_environment(), *b = create_environment();
    char *names[] = {"value"}; Value seven = create_int(7);
    Value root = array ? create_array(VAL_INT, 1, 1) : env_create_owned_struct(a, "Old", names, &seven, 1);
    if (array) env_register_shadow_array(a, root.as.array_val);
    env_share_value_graph(a, b, root);
    env_export_shadow_value(a, root);
    if (array) {
        free(root.as.array_val->data);
        Value next = create_array(VAL_INT, 1, 1);
        *root.as.array_val = *next.as.array_val; free(next.as.array_val);
        ((int64_t *)root.as.array_val->data)[0] = 8;
        ASSERT(!env_owns_shadow_array(b, root.as.array_val));
        env_register_shadow_array(a, root.as.array_val);
        ASSERT(!env_owns_shadow_array(b, root.as.array_val));
    } else {
        release_struct_carrier_names(root.as.struct_val); free(root.as.struct_val->field_values);
        Value eight = create_int(8), next = create_struct("New", names, &eight, 1);
        *root.as.struct_val = *next.as.struct_val; free(next.as.struct_val);
        ASSERT(!env_journal_owns(b, root));
        env_journal_record(a, root, true);
        ASSERT(!env_journal_owns(b, root));
    }
    env_share_value_graph(a, b, root);
    size_t records = env_journal_reclaimed_values(), arrays = env_static_array_reclaim_count();
    free_environment(a);
    ASSERT_EQ(env_journal_reclaimed_values() - records, 0);
    ASSERT_EQ(env_static_array_reclaim_count() - arrays, 0);
    ASSERT_EQ(array ? ((int64_t *)root.as.array_val->data)[0] : root.as.struct_val->field_values[0].as.int_val, 8);
    free_environment(b);
    ASSERT_EQ(env_journal_reclaimed_values() - records, array ? 0 : 1);
    ASSERT_EQ(env_static_array_reclaim_count() - arrays, array ? 1 : 0);
}

/* An old A parent edge cannot retire a B constructor at the same address. */
static void shared_stale_child(void) {
    Environment *a = create_environment(), *b = create_environment();
    char *leaf_names[] = {"value"}, *parent_names[] = {"child"};
    Value seven = create_int(7);
    Value source = env_create_owned_struct(a, "Leaf", leaf_names, &seven, 1);
    Value parent = env_create_owned_struct(a, "Parent", parent_names, &source, 1);
    Value child = parent.as.struct_val->field_values[0];
    env_share_value_graph(a, b, child); env_export_shadow_value(a, child);
    StructValue *address = child.as.struct_val;
    release_struct_carrier_names(address); free(address->field_values);
    /* I occupy B's first local generation so per-journal counters collide. */
    (void)env_create_owned_tuple(b, &seven, 1);
    Value eight = create_int(8), next = create_struct("Leaf", leaf_names, &eight, 1);
    *address = *next.as.struct_val; free(next.as.struct_val);
    env_journal_record(b, child, true); env_share_value_graph(b, a, child);
    free_environment(b);
    size_t before = env_journal_reclaimed_values();
    ASSERT(env_journal_discard_fresh(a, parent));
    ASSERT_EQ(env_journal_reclaimed_values() - before, 1);
    ASSERT(env_journal_owns(a, child));
    ASSERT_EQ(child.as.struct_val->field_values[0].as.int_val, 8);
    free_environment(a);
    ASSERT_EQ(env_journal_reclaimed_values() - before, 3);
}

static void shared_deep_chain(void) {
    Environment *a = create_environment(), *b = create_environment();
    Value root = create_int(7);
    for (int i = 0; i < 50001; ++i) root = env_create_owned_tuple(a, &root, 1);
    env_share_value_graph(a, b, root);
    size_t before = env_journal_reclaimed_values();
    free_environment(a); ASSERT_EQ(env_journal_reclaimed_values() - before, 0);
    Value scan = root;
    for (int i = 0; i < 50001; ++i) {
        ASSERT_EQ(scan.type, VAL_TUPLE); scan = scan.as.tuple_val->elements[0];
    }
    ASSERT_EQ(scan.as.int_val, 7);
    free_environment(b); ASSERT_EQ(env_journal_reclaimed_values() - before, 50001);
}

/* I model checked-global evaluation inside a real shadow extent explicitly. */
static void foreign_array_only(bool reverse) {
    Environment *owner = create_environment(), *caller = create_environment();
    ASTNode seven = {.type = AST_NUMBER}; seven.as.number = 7;
    ASTNode *elements[] = {&seven};
    ASTNode array = {.type = AST_ARRAY_LITERAL}; array.as.array_literal.elements = elements; array.as.array_literal.element_count = 1;
    ASTNode *bodies[] = {&array}; char *names[] = {"ask"}; int counts[] = {0};
    EffectHandlerFrame frame = {.effect_name = "Transfer", .handler_bodies = bodies,
        .handler_op_names = names, .handler_param_counts = counts, .handler_count = 1, .env = owner};
    ASTNode perform = {.type = AST_EFFECT_OP}; perform.as.effect_op.effect_name = "Transfer"; perform.as.effect_op.op_name = "ask";
    ASTNode binding = {.type = AST_LET}; binding.as.let.name = "rows";
    binding.as.let.var_type = TYPE_ARRAY; binding.as.let.element_type = TYPE_INT;
    binding.as.let.value = &perform; binding.checked_global = &binding;
    ASTNode shadow = {.type = AST_SHADOW}; shadow.as.shadow.function_name = "array_only"; shadow.as.shadow.body = &binding;
    ASTNode *items[] = {&shadow}; ASTNode program = {.type = AST_PROGRAM}; program.as.program.items = items; program.as.program.count = 1;
    nl_effect_frame_push(&frame); ASSERT(run_shadow_tests(&program, caller, false)); nl_effect_frame_pop();
    Symbol *symbol = env_get_var(caller, "rows"); ASSERT_NOT_NULL(symbol);
    Value root = symbol->value; ASSERT_EQ(root.type, VAL_ARRAY);
    ASSERT(env_owns_shadow_array(owner, root.as.array_val)); ASSERT(env_owns_shadow_array(caller, root.as.array_val));
    size_t before = env_static_array_reclaim_count();
    free_environment(reverse ? caller : owner);
    ASSERT_EQ(env_static_array_reclaim_count() - before, 0);
    ASSERT_EQ(((int64_t *)root.as.array_val->data)[0], 7);
    free_environment(reverse ? owner : caller);
    ASSERT_EQ(env_static_array_reclaim_count() - before, 1);
}

static void foreign_private_refusal(bool caller_private) {
    Environment *owner = create_environment(), *caller = create_environment();
    ASSERT(env_carrier_enable(caller_private ? caller : owner));
    Value root = create_void();
    ASTNode seven = {.type = AST_NUMBER}; seven.as.number = 7;
    ASTNode argument = {.type = AST_IDENTIFIER}; argument.as.identifier = "item";
    ASTNode *args[] = {&argument};
    if (!caller_private) {
        char *fields[] = {"value"}; Value value = create_int(7);
        root = env_create_owned_struct(caller, "Item", fields, &value, 1);
        env_define_var(caller, "item", TYPE_BORROW_SHARED, false, root);
    }
    ASTNode *bodies[] = {&seven}; char *names[] = {"ask"}, *params[] = {"value"}; int counts[] = {caller_private ? 0 : 1};
    EffectHandlerFrame frame = {.effect_name = "Transfer", .handler_bodies = bodies,
        .handler_op_names = names, .handler_param_names = params,
        .handler_param_counts = counts, .handler_count = 1, .env = owner};
    ASTNode perform = {.type = AST_EFFECT_OP}; perform.as.effect_op.effect_name = "Transfer"; perform.as.effect_op.op_name = "ask";
    perform.as.effect_op.args = args; perform.as.effect_op.arg_count = counts[0];
    nl_effect_frame_push(&frame); Value result = repl_eval_node(&perform, caller); nl_effect_frame_pop();
    ASSERT_EQ(result.type, VAL_VOID);
    if (!caller_private) { ASSERT(env_journal_owns(caller, root)); ASSERT_EQ(root.as.struct_val->field_values[0].as.int_val, 7); }
    free_environment(owner); free_environment(caller);
}

int main(int argc, char **argv) {
    ASSERT_EQ(setvbuf(stdout, NULL, _IONBF, 0), 0);
    if (argc > 1) {
        if (strcmp(argv[1], "array-only") == 0) foreign_array_only(false);
        else foreign_private_refusal(false);
        return 0;
    }
    foreign_array_only(false); foreign_array_only(true);
    foreign_private_refusal(false); foreign_private_refusal(true);
    shared_record(false); shared_record(true);
    shared_array(false); shared_array(true);
    shared_mutation(false); shared_mutation(true); shared_struct_array();
    shared_cycle(); shared_export_history(); borrowed_and_carrier();
    shared_generation_reuse(false); shared_generation_reuse(true);
    shared_stale_child(); shared_deep_chain();
    puts("I reclaim shared constructor nodes once, after the last environment reference.");
    return 0;
}
