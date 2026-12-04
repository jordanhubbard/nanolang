/* I serialize real lexer tokens and owned syntax children as diagnostic data. */
#include "nanolang.h"
#include "string_literal_decode.h"
#include <inttypes.h>
#include <limits.h>

int g_argc;
char **g_argv;
typedef char nq_kind_count[(AST_SERVICE_DECL + 1 == 48) ? 1 : -1];

typedef struct { const ASTNode *node; const char *slot; int index; } Child;
typedef struct { Child *rows; size_t count, capacity; } Children;
typedef struct { const ASTNode *node; uint64_t id; unsigned char state; } Seen;
static Seen *seen;
static size_t seen_capacity, seen_count;
static uint64_t next_id;

typedef struct {
    const ASTNode *node;
    uint64_t parent;
    const char *slot;
    int index;
    size_t depth;
    bool exit;
} Frame;
static Frame *stack;
static size_t stack_count, stack_capacity;
static void refuse(void) {
    fputs("I refuse incomplete native parser syntax data.\n", stderr);
    exit(87);
}
static void *grow(void *old, size_t count, size_t bytes) {
    if (!bytes || count > SIZE_MAX / bytes) refuse();
    void *result = realloc(old, count * bytes);
    if (!result) refuse();
    return result;
}
static void raw_hex(const void *bytes, size_t length) {
    static const char digits[] = "0123456789abcdef";
    const unsigned char *p = bytes;
    fputc('"', stdout);
    for (size_t i = 0; i < length; ++i) {
        fputc(digits[p[i] >> 4], stdout);
        fputc(digits[p[i] & 15], stdout);
    }
    fputc('"', stdout);
}
static void text_hex(const char *text) {
    if (!text) fputs("null", stdout);
    else raw_hex(text, strlen(text));
}
static size_t bucket(const ASTNode *node, size_t capacity) {
    uintptr_t key = (uintptr_t)node;
    key ^= key >> 17;
    key *= (uintptr_t)UINT64_C(0x9e3779b97f4a7c15);
    return (size_t)(key & (capacity - 1));
}
static void expand_seen(void) {
    if (seen_capacity > SIZE_MAX / 2) refuse();
    size_t capacity = seen_capacity ? seen_capacity * 2 : 1024;
    Seen *larger = calloc(capacity, sizeof(*larger));
    if (!larger) refuse();
    for (size_t i = 0; i < seen_capacity; ++i) if (seen[i].node) {
        size_t index = bucket(seen[i].node, capacity);
        while (larger[index].node) index = (index + 1) & (capacity - 1);
        larger[index] = seen[i];
    }
    free(seen); seen = larger; seen_capacity = capacity;
}
static Seen *lookup(const ASTNode *node, bool insert) {
    if (!node) return NULL;
    if (!seen_capacity) {
        if (!insert) return NULL;
        expand_seen();
    } else if (insert && seen_count >= seen_capacity / 2) expand_seen();
    size_t index = bucket(node, seen_capacity);
    while (seen[index].node && seen[index].node != node)
        index = (index + 1) & (seen_capacity - 1);
    if (!seen[index].node && insert) {
        if (next_id == UINT64_MAX) refuse();
        seen[index].node = node; seen[index].id = ++next_id; ++seen_count;
    }
    return seen[index].node ? &seen[index] : NULL;
}
static void child(Children *children, const ASTNode *node, const char *slot, int index) {
    if (!node) return;
    if (children->count == children->capacity) {
        if (children->capacity > SIZE_MAX / 2) refuse();
        children->capacity = children->capacity ? children->capacity * 2 : 8;
        children->rows = grow(children->rows, children->capacity, sizeof(*children->rows));
    }
    children->rows[children->count++] = (Child){node, slot, index};
}
static void array(Children *children, ASTNode *const *nodes, int count,
                  const char *slot, bool optional) {
    if (count < 0 || (count && !nodes && !optional)) refuse();
    if (nodes) for (int i = 0; i < count; ++i) {
        if (!nodes[i] && !optional) refuse();
        child(children, nodes[i], slot, i);
    }
}
static void collect(const ASTNode *node, Children *children) {
    switch (node->type) {
    case AST_NUMBER:
        break;
    case AST_FLOAT:
        break;
    case AST_STRING:
        break;
    case AST_BOOL:
        break;
    case AST_IDENTIFIER:
        break;
    case AST_PREFIX_OP:
        array(children, node->as.prefix_op.args, node->as.prefix_op.arg_count, "prefix_op.args", false);
        break;
    case AST_CALL:
        child(children, node->as.call.func_expr, "call.func_expr", -1);
        array(children, node->as.call.args, node->as.call.arg_count, "call.args", false);
        break;
    case AST_MODULE_QUALIFIED_CALL:
        array(children, node->as.module_qualified_call.args, node->as.module_qualified_call.arg_count, "module_qualified_call.args", false);
        break;
    case AST_ARRAY_LITERAL:
        array(children, node->as.array_literal.elements, node->as.array_literal.element_count, "array_literal.elements", false);
        break;
    case AST_LET:
        child(children, node->as.let.value, "let.value", -1);
        break;
    case AST_SET:
        child(children, node->as.set.value, "set.value", -1);
        break;
    case AST_IF:
        child(children, node->as.if_stmt.condition, "if_stmt.condition", -1);
        child(children, node->as.if_stmt.then_branch, "if_stmt.then_branch", -1);
        child(children, node->as.if_stmt.else_branch, "if_stmt.else_branch", -1);
        break;
    case AST_COND:
        array(children, node->as.cond_expr.conditions, node->as.cond_expr.clause_count, "cond_expr.conditions", false);
        array(children, node->as.cond_expr.values, node->as.cond_expr.clause_count, "cond_expr.values", false);
        child(children, node->as.cond_expr.else_value, "cond_expr.else_value", -1);
        break;
    case AST_WHILE:
        child(children, node->as.while_stmt.condition, "while_stmt.condition", -1);
        child(children, node->as.while_stmt.body, "while_stmt.body", -1);
        break;
    case AST_FOR:
        child(children, node->as.for_stmt.range_expr, "for_stmt.range_expr", -1);
        child(children, node->as.for_stmt.body, "for_stmt.body", -1);
        break;
    case AST_RETURN:
        child(children, node->as.return_stmt.value, "return_stmt.value", -1);
        break;
    case AST_BREAK:
        break;
    case AST_CONTINUE:
        break;
    case AST_BLOCK:
        array(children, node->as.block.statements, node->as.block.count, "block.statements", false);
        break;
    case AST_FUNCTION:
        child(children, node->as.function.body, "function.body", -1);
        break;
    case AST_SHADOW:
        child(children, node->as.shadow.body, "shadow.body", -1);
        break;
    case AST_PROGRAM:
        array(children, node->as.program.items, node->as.program.count, "program.items", false);
        break;
    case AST_PRINT:
        child(children, node->as.print.expr, "print.expr", -1);
        break;
    case AST_ASSERT:
        child(children, node->as.assert.condition, "assert.condition", -1);
        break;
    case AST_STRUCT_DEF:
        break;
    case AST_STRUCT_LITERAL:
        array(children, node->as.struct_literal.field_values, node->as.struct_literal.field_count, "struct_literal.field_values", false);
        child(children, node->as.struct_literal.spread_source, "struct_literal.spread_source", -1);
        break;
    case AST_FIELD_ACCESS:
        child(children, node->as.field_access.object, "field_access.object", -1);
        break;
    case AST_ENUM_DEF:
        break;
    case AST_UNION_DEF:
        break;
    case AST_UNION_CONSTRUCT:
        array(children, node->as.union_construct.field_values, node->as.union_construct.field_count, "union_construct.field_values", false);
        break;
    case AST_MATCH:
        child(children, node->as.match_expr.expr, "match_expr.expr", -1);
        array(children, node->as.match_expr.arm_bodies, node->as.match_expr.arm_count, "match_expr.arm_bodies", false);
        array(children, node->as.match_expr.guard_exprs, node->as.match_expr.arm_count, "match_expr.guard_exprs", true);
        break;
    case AST_IMPORT:
        break;
    case AST_MODULE_DECL:
        break;
    case AST_OPAQUE_TYPE:
        break;
    case AST_TUPLE_LITERAL:
        array(children, node->as.tuple_literal.elements, node->as.tuple_literal.element_count, "tuple_literal.elements", false);
        break;
    case AST_TUPLE_INDEX:
        child(children, node->as.tuple_index.tuple, "tuple_index.tuple", -1);
        break;
    case AST_QUALIFIED_NAME:
        break;
    case AST_UNSAFE_BLOCK:
        array(children, node->as.unsafe_block.statements, node->as.unsafe_block.count, "unsafe_block.statements", false);
        break;
    case AST_TRY_OP:
        child(children, node->as.try_op.operand, "try_op.operand", -1);
        break;
    case AST_PAR_BLOCK:
        array(children, node->as.par_block.bindings, node->as.par_block.count, "par_block.bindings", false);
        break;
    case AST_EFFECT_DECL:
        break;
    case AST_HANDLE_EXPR:
        child(children, node->as.handle_expr.body, "handle_expr.body", -1);
        array(children, node->as.handle_expr.handler_bodies, node->as.handle_expr.handler_count, "handle_expr.handler_bodies", false);
        break;
    case AST_PAR_LET:
        array(children, node->as.par_let.values, node->as.par_let.count, "par_let.values", false);
        child(children, node->as.par_let.body, "par_let.body", -1);
        break;
    case AST_EFFECT_HANDLER:
        child(children, node->as.effect_handler.body, "effect_handler.body", -1);
        array(children, node->as.effect_handler.handler_bodies, node->as.effect_handler.handler_count, "effect_handler.handler_bodies", false);
        break;
    case AST_EFFECT_OP:
        array(children, node->as.effect_op.args, node->as.effect_op.arg_count, "effect_op.args", false);
        break;
    case AST_ASYNC_FN:
        child(children, node->as.async_fn.function, "async_fn.function", -1);
        break;
    case AST_AWAIT:
        child(children, node->as.await_expr.expr, "await_expr.expr", -1);
        break;
    case AST_SERVICE_DECL:
        break;
    default: refuse();
    }
}
static void push(Frame frame) {
    if (stack_count == stack_capacity) {
        if (stack_capacity > SIZE_MAX / 2) refuse();
        stack_capacity = stack_capacity ? stack_capacity * 2 : 64;
        stack = grow(stack, stack_capacity, sizeof(*stack));
    }
    stack[stack_count++] = frame;
}
static const char *node_name(const ASTNode *node) {
    switch (node->type) {
    case AST_IDENTIFIER: return node->as.identifier;
    case AST_CALL: return node->as.call.name;
    case AST_FUNCTION: return node->as.function.name;
    case AST_SHADOW: return node->as.shadow.function_name;
    case AST_FIELD_ACCESS: return node->as.field_access.field_name;
    case AST_STRUCT_DEF: return node->as.struct_def.name;
    default: return NULL;
    }
}
static void walk(const ASTNode *root) {
    push((Frame){root, 0, "root", -1, 0, false});
    while (stack_count) {
        Frame frame = stack[--stack_count];
        if (!frame.node) refuse();
        Seen *entry = lookup(frame.node, true);
        if (frame.exit) {
            if (entry->state != 1) refuse();
            entry->state = 2; continue;
        }
        if (entry->state == 1) refuse();
        uint64_t id = entry->id;
        if (entry->state == 2) {
            printf("{\"channel\":\"alias\",\"id\":%" PRIu64 ",\"parent\":%" PRIu64 ",\"slot\":\"%s\",\"index\":%d}\n",
                   id, frame.parent, frame.slot, frame.index);
            continue;
        }
        entry->state = 1;
        const ASTNode *node = frame.node;
        printf("{\"channel\":\"node\",\"id\":%" PRIu64 ",\"parent\":%" PRIu64 ",\"slot\":\"%s\",\"index\":%d,\"kind\":%d,\"line\":%d,\"column\":%d,\"depth\":%zu,\"name_hex\":",
               id, frame.parent, frame.slot, frame.index, node->type, node->line, node->column, frame.depth);
        text_hex(node_name(node));
        printf(",\"lambda_link\":%s,\"global_link\":%s,\"affine_link\":%s}\n",
               node->lambda_definition ? "true" : "false", node->checked_global ? "true" : "false",
               node->affine_use_owner ? "true" : "false");
        Children children = {0}; collect(node, &children);
        frame.exit = true; push(frame);
        if (frame.depth == SIZE_MAX) refuse();
        for (size_t i = children.count; i; --i) {
            Child item = children.rows[i - 1];
            push((Frame){item.node, id, item.slot, item.index, frame.depth + 1, false});
        }
        free(children.rows);
    }
    Seen *ordered = calloc(seen_count, sizeof(*ordered));
    if (seen_count && !ordered) refuse();
    for (size_t i = 0; i < seen_capacity; ++i) if (seen[i].node)
        ordered[seen[i].id - 1] = seen[i];
    for (size_t i = 0; i < seen_count; ++i) {
        const ASTNode *node = ordered[i].node;
        const ASTNode *links[] = {node->lambda_definition, node->checked_global, node->affine_use_owner};
        const char *names[] = {"lambda_definition", "checked_global", "affine_use_owner"};
        for (size_t j = 0; j < 3; ++j) if (links[j]) {
            Seen *target = lookup(links[j], false);
            printf("{\"channel\":\"borrowed-link\",\"id\":%" PRIu64 ",\"slot\":\"%s\",\"target\":%" PRIu64 ",\"outside_root\":%s}\n",
                   ordered[i].id, names[j], target ? target->id : 0, target ? "false" : "true");
        }
    }
    free(ordered);
}
int main(int argc, char **argv) {
    g_argc = argc; g_argv = argv;
    if (argc != 2) refuse();
    FILE *input = fopen(argv[1], "rb");
    if (!input || fseek(input, 0, SEEK_END)) refuse();
    long length = ftell(input);
    if (length < 0 || (uintmax_t)length >= SIZE_MAX || fseek(input, 0, SEEK_SET)) refuse();
    size_t size = (size_t)length;
    char *source = malloc(size + 1);
    if (!source || fread(source, 1, size, input) != size || ferror(input)) refuse();
    if (fclose(input) || memchr(source, 0, size)) refuse();
    source[size] = 0;
    int count = 0;
    Token *tokens = tokenize(source, &count);
    if (!tokens || count <= 0) refuse();
    printf("{\"channel\":\"header\",\"format\":1,\"source_bytes\":%zu,\"tokens\":%d,\"ast_kinds\":48,\"TOKEN_EOF\":%d,\"TOKEN_STRING\":%d,\"AST_CALL\":%d,\"AST_IDENTIFIER\":%d,\"AST_FIELD_ACCESS\":%d,\"AST_FUNCTION\":%d,\"AST_SHADOW\":%d}\n",
           size, count, TOKEN_EOF, TOKEN_STRING, AST_CALL, AST_IDENTIFIER, AST_FIELD_ACCESS, AST_FUNCTION, AST_SHADOW);
    for (int i = 0; i < count; ++i) {
        Token token = tokens[i];
        size_t raw_length = token.value ? strlen(token.value) : 0;
        if (token.value_bytes < 0 || (!token.value && token.value_bytes)) refuse();
        size_t decoded_length = token.value ? (token.token_type == TOKEN_STRING ?
            nl_string_literal_value_bytes(token.value) : raw_length) : 0;
        if ((uintmax_t)token.value_bytes != decoded_length) refuse();
        printf("{\"channel\":\"token\",\"index\":%d,\"kind\":%d,\"line\":%d,\"column\":%d,\"raw_length\":%zu,\"value_bytes\":%" PRId64 ",\"raw_hex\":",
               i, token.token_type, token.line, token.column, raw_length, token.value_bytes);
        text_hex(token.value);
        fputs(",\"decoded_hex\":", stdout);
        char *decoded = NULL;
        if (token.value && token.token_type == TOKEN_STRING) {
            decoded = nl_decode_string_literal(token.value);
            if (!decoded) refuse();
            raw_hex(decoded, decoded_length);
        } else if (token.value) raw_hex(token.value, decoded_length);
        else fputs("null", stdout);
        free(decoded); fputs("}\n", stdout);
    }
    if (tokens[count - 1].token_type != TOKEN_EOF) refuse();
    ASTNode *root = parse_program(tokens, count);
    if (!root) refuse();
    walk(root);
    printf("{\"channel\":\"complete\",\"nodes\":%zu,\"tokens\":%d}\n", seen_count, count);
    if (fflush(stdout) || ferror(stdout)) refuse();
    free_ast(root); free_tokens(tokens, count); free(source); free(stack); free(seen);
    return 0;
}
