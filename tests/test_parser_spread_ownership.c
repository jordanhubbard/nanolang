/* I own every parsed spread operand through success and refusal. */
#include "../src/nanolang.h"
#include "../src/runtime/gc.h"
#include <assert.h>
#include <string.h>
int g_argc;
char **g_argv;

int main(int argc, char **argv) {
    assert(argc == 2 && setvbuf(stdout, NULL, _IONBF, 0) == 0);
    bool error = !strcmp(argv[1], "error");
    bool nested = !strcmp(argv[1], "nested");
    bool call = !strcmp(argv[1], "call");
    bool repeat = !strcmp(argv[1], "repeat");
    assert(error || nested || call || repeat || !strcmp(argv[1], "identifier"));
    const char *source = error ? "let copy = {..base, x: 7" :
        nested ? "let copy = {..{..base, y: 2}, x: 7}" :
        call ? "let copy = {..(select 1), x: 7}" : "let copy = {..base, x: 7}";
    int iterations = repeat ? 128 : 1;
    for (int i = 0; i < iterations; ++i) {
        int count = 0; Token *tokens = tokenize(source, &count); assert(tokens);
        ASTNode *program = parse_repl_input(tokens, count);
        if (error) assert(!program);
        else {
            assert(program && program->type == AST_PROGRAM && program->as.program.count == 1);
            ASTNode *binding = program->as.program.items[0]; assert(binding->type == AST_LET);
            ASTNode *record = binding->as.let.value;
            assert(record && record->type == AST_STRUCT_LITERAL && record->as.struct_literal.field_count == 1);
            ASTNode *spread = record->as.struct_literal.spread_source; assert(spread && spread != record);
            if (nested) {
                assert(spread->type == AST_STRUCT_LITERAL);
                spread = spread->as.struct_literal.spread_source; assert(spread && spread != record);
            }
            if (call) assert(spread->type == AST_CALL && spread->as.call.arg_count == 1);
            else assert(spread->type == AST_IDENTIFIER && !strcmp(spread->as.identifier, "base"));
            free_ast(program);
        }
        free_tokens(tokens, count);
    }
    gc_shutdown();
    printf("{\"case\":\"spread-%s\",\"iterations\":%d,\"rejected\":%s}\n",argv[1],iterations,error?"true":"false");
    return 0;
}
