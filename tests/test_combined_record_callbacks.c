/* I link the actual production eval.o and run my checked source and shadows. */
#include "../src/nanolang.h"
#include "../src/runtime/gc.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#ifdef NDEBUG
#error I require my production-object semantic assertions.
#endif
int g_argc;
char **g_argv;
char g_project_root[4096] = ".";
const char *get_project_root(void) { return g_project_root; }
static const char source[] =
    "struct ComposedLeaf { value: int }\n"
    "struct ComposedContext { label: string, child: ComposedLeaf, action: fn(int) -> int }\n"
    "fn composed_bump(x: int) -> int { return (+ x 1) }\n"
    "shadow composed_bump { assert (== (composed_bump 4) 5) }\n"
    "fn composed_context() -> ComposedContext {\n"
    "    return ComposedContext { label: \"kept\", child: ComposedLeaf { value: 2 }, action: composed_bump }\n"
    "}\n"
    "shadow composed_context {\n"
    "    let context: ComposedContext = (composed_context)\n"
    "    assert (== context.label \"kept\")\n"
    "    assert (== context.child.value 2)\n"
    "    let callback: fn(int) -> int = context.action\n"
    "    assert (== (callback 4) 5)\n"
    "}\n"
    "fn composed_read(context: ComposedContext, x: int) -> int {\n"
    "    assert (== context.label \"kept\")\n"
    "    let callback: fn(int) -> int = context.action\n"
    "    return (+ (callback x) context.child.value)\n"
    "}\n"
    "shadow composed_read { assert (== (composed_read (composed_context) 4) 7) }\n"
    "fn composed_map(x: int) -> int { return (composed_read (composed_context) x) }\n"
    "shadow composed_map { assert (== (composed_map 1) 4) }\n"
    "fn composed_filter(x: int) -> bool { return (> (composed_read (composed_context) x) 4) }\n"
    "shadow composed_filter {\n"
    "    assert (== (composed_filter 1) false)\n"
    "    assert (composed_filter 2)\n"
    "}\n"
    "fn composed_fold(acc: int, x: int) -> int { return (+ acc (composed_read (composed_context) x)) }\n"
    "shadow composed_fold { assert (== (composed_fold 5 2) 10) }\n"
    "fn main() -> int {\n"
    "    let values: array<int> = [1, 2, 3]\n"
    "    let mapped: array<int> = (array_map values composed_map)\n"
    "    assert (== (at mapped 0) 4)\n"
    "    assert (== (at mapped 1) 5)\n"
    "    assert (== (at mapped 2) 6)\n"
    "    let selected: array<int> = (array_filter values composed_filter)\n"
    "    assert (== (array_length selected) 2)\n"
    "    assert (== (at selected 0) 2)\n"
    "    assert (== (at selected 1) 3)\n"
    "    assert (== (array_fold values 0 composed_fold) 15)\n"
    "    assert (== (at values 0) 1)\n"
    "    assert (== (at values 1) 2)\n"
    "    assert (== (at values 2) 3)\n"
    "    return 0\n"
    "}\n"
    "shadow main { assert (== (main) 0) }\n";
int main(void) {
    int count = 0; Token *tokens = tokenize(source, &count);
    assert(tokens && count > 0);
    ASTNode *program = parse_program(tokens, count);
    assert(program && program->type == AST_PROGRAM);
    int functions = 0, shadows = 0;
    for (int i = 0; i < program->as.program.count; ++i) {
        functions += program->as.program.items[i]->type == AST_FUNCTION;
        shadows += program->as.program.items[i]->type == AST_SHADOW;
    }
    assert(functions == 7 && shadows == 7);
    clear_module_cache();
    Environment *env = create_environment(); assert(env);
    typecheck_set_current_file("<combined-production>");
    assert(type_check(program, env));
    assert(run_program(program, env));
    assert(run_shadow_tests(program, env, false));
    Value result = call_function("main", NULL, 0, env);
    assert(result.type == VAL_INT && result.as.int_val == 0);
    free_environment(env); free_ast(program); free_tokens(tokens, count);
    clear_module_cache(); gc_shutdown();
    puts("I compose scalar callbacks and managed record reads through production objects.");
    return 0;
}
