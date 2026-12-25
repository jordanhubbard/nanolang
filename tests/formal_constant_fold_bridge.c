/* I export the same checked AST before and after the production optimizer. */
#include "nanolang.h"
#include "fold_constants.h"
#include "nanocore_export.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int g_argc = 0;
char **g_argv = NULL;

/* I admit only the closed expression fragment exercised by this bridge.
 * The legacy exporter erases print/assert and approximates other statements. */
static bool closed_scalar_expression(const ASTNode *node) {
    if (!node) return false;
    if (node->type == AST_NUMBER || node->type == AST_BOOL) return true;
    if (node->type != AST_PREFIX_OP) return false;
    int count = node->as.prefix_op.arg_count;
    TokenType op = node->as.prefix_op.op;
    if (count == 1) {
        if (op != TOKEN_MINUS && op != TOKEN_NOT) return false;
    } else if (count == 2) {
        switch (op) {
            case TOKEN_PLUS: case TOKEN_MINUS: case TOKEN_STAR:
            case TOKEN_SLASH: case TOKEN_PERCENT: case TOKEN_EQ: case TOKEN_NE:
            case TOKEN_LT: case TOKEN_LE: case TOKEN_GT: case TOKEN_GE:
            case TOKEN_AND: case TOKEN_OR: break;
            default: return false;
        }
    } else return false;
    for (int i = 0; i < count; ++i) {
        if (!closed_scalar_expression(node->as.prefix_op.args[i])) return false;
    }
    return true;
}

static bool admitted_body(const ASTNode *body) {
    return body && body->type == AST_BLOCK && body->as.block.count == 1 &&
        body->as.block.statements[0] &&
        body->as.block.statements[0]->type == AST_RETURN &&
        closed_scalar_expression(body->as.block.statements[0]->as.return_stmt.value);
}

int main(void) {
    char source[65537];
    size_t length = fread(source, 1, sizeof source - 1, stdin);
    if (ferror(stdin) || !feof(stdin) || !length) return 2;
    source[length] = 0;
    int count = 0;
    Token *tokens = tokenize(source, &count);
    if (!tokens) return 2;
    ASTNode *program = parse_program(tokens, count);
    free_tokens(tokens, count);
    if (!program) return 2;
    Environment *env = create_environment();
    int status = 2;
    char *before = NULL, *after = NULL;
    if (!env || !type_check_module(program, env)) goto done;
    ASTNode **items = NULL;
    int total = 0;
    if (program->type == AST_PROGRAM) {
        items = program->as.program.items; total = program->as.program.count;
    } else if (program->type == AST_BLOCK) {
        items = program->as.block.statements; total = program->as.block.count;
    }
    ASTNode *body = NULL;
    for (int i = 0; i < total; ++i) {
        ASTNode *node = items[i];
        if (node && node->type == AST_FUNCTION && node->as.function.name &&
            !strcmp(node->as.function.name, "model_value") &&
            node->as.function.param_count == 0) body = node->as.function.body;
    }
    if (!body) goto done;
    if (!admitted_body(body)) {
        fputs("I require one return of a closed integer/boolean expression.\n", stderr);
        goto done;
    }
    before = nanocore_export_sexpr(body, env);
    if (!before) goto done;
    int folds = fold_constants(program, false);
    if (!admitted_body(body)) {
        fputs("I refuse an out-of-fragment folded expression.\n", stderr);
        goto done;
    }
    after = nanocore_export_sexpr(body, env);
    if (!after) goto done;
    printf("%s\n%s\n", before, after);
    fprintf(stderr, "folds=%d\n", folds);
    status = 0;
done:
    free(before); free(after);
    if (env) free_environment(env);
    free_ast(program);
    return status;
}
