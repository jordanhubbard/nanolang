/* I print the production NanoCore export of one named function (#1287).
 * I use the ordinary production lexer, parser and nanocore_export_sexpr; I
 * add no translation of my own, so a certificate checks that C path. */
#include "../../src/nanolang.h"
#include "../../src/nanocore_export.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int g_argc = 0;
char **g_argv = NULL;

static char *read_file(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long n = ftell(f);
    if (n < 0 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
    char *buf = malloc((size_t)n + 1);
    if (!buf) { fclose(f); return NULL; }
    size_t got = fread(buf, 1, (size_t)n, f);
    fclose(f);
    if (got != (size_t)n) { free(buf); return NULL; }
    buf[n] = 0;
    return buf;
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s FILE.nano FUNCTION\n", argv[0]);
        return 2;
    }
    char *source = read_file(argv[1]);
    if (!source) { fprintf(stderr, "I cannot read %s\n", argv[1]); return 1; }
    int token_count = 0;
    Token *tokens = tokenize(source, &token_count);
    if (!tokens) { fprintf(stderr, "I cannot tokenize %s\n", argv[1]); return 1; }
    ASTNode *program = parse_program(tokens, token_count);
    if (!program || program->type != AST_PROGRAM) {
        fprintf(stderr, "I cannot parse %s\n", argv[1]);
        return 1;
    }
    int status = 1;
    for (int i = 0; i < program->as.program.count; i++) {
        ASTNode *item = program->as.program.items[i];
        if (!item || item->type != AST_FUNCTION) continue;
        if (strcmp(item->as.function.name, argv[2]) != 0) continue;
        char *sexpr = nanocore_export_sexpr(item, NULL);
        if (!sexpr) { fprintf(stderr, "I cannot export %s\n", argv[2]); break; }
        printf("%s\n", sexpr);
        free(sexpr);
        status = 0;
        break;
    }
    if (status) fprintf(stderr, "I found no exportable function %s\n", argv[2]);
    free_ast(program);
    free_tokens(tokens, token_count);
    free(source);
    return status;
}
