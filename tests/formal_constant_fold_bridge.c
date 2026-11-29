/* I export the same checked AST before and after the production optimizer. */
#include "nanolang.h"
#include "fold_constants.h"
#include "nanocore_export.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int g_argc = 0;
char **g_argv = NULL;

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
    before = nanocore_export_sexpr(body, env);
    if (!before) goto done;
    int folds = fold_constants(program, false);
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
