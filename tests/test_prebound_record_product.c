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
    "struct ReadLeaf { value: int }\n"
    "struct ReadNode { value: int, label: string, child: ReadLeaf }\n"
    "fn read_node(node: ReadNode) -> int {\n"
    "    assert (== node.label \"kept\")\n"
    "    return (+ node.value node.child.value)\n"
    "}\n"
    "shadow read_node {\n"
    "    let node: ReadNode = ReadNode { value: 41, label: \"kept\", child: ReadLeaf { value: 1 } }\n"
    "    assert (== (read_node node) 42)\n"
    "}\n"
    "fn change_copy(node: ReadNode) -> int {\n"
    "    let mut local: ReadNode = node\n"
    "    assert (== local.value 41)\n"
    "    assert (== local.child.value 1)\n"
    "    let snapshot: ReadNode = local\n"
    "    set local ReadNode { value: 99, label: \"changed\", child: ReadLeaf { value: 2 } }\n"
    "    assert (== snapshot.value 41)\n"
    "    assert (== snapshot.label \"kept\")\n"
    "    assert (== snapshot.child.value 1)\n"
    "    assert (== local.label \"changed\")\n"
    "    assert (== local.child.value 2)\n"
    "    assert (== node.value 41)\n"
    "    return local.value\n"
    "}\n"
    "shadow change_copy {\n"
    "    let node: ReadNode = ReadNode { value: 41, label: \"kept\", child: ReadLeaf { value: 1 } }\n"
    "    assert (== (change_copy node) 99)\n"
    "    assert (== node.value 41)\n"
    "}\n"
    "fn main() -> int {\n"
    "    let node: ReadNode = ReadNode { value: 41, label: \"kept\", child: ReadLeaf { value: 1 } }\n"
    "    assert (== (read_node node) 42)\n"
    "    assert (== (change_copy node) 99)\n"
    "    assert (== node.value 41)\n"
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
    assert(functions == 3 && shadows == 3);
    clear_module_cache();
    Environment *env = create_environment(); assert(env);
    typecheck_set_current_file("<prebound-production>");
    assert(type_check(program, env));
    assert(run_program(program, env));
    assert(run_shadow_tests(program, env, false));
    Value result = call_function("main", NULL, 0, env);
    assert(result.type == VAL_INT && result.as.int_val == 0);
    free_environment(env); free_ast(program); free_tokens(tokens, count);
    clear_module_cache(); gc_shutdown();
    puts("I preserve checked record reads and ordinary copies through production eval.o.");
    return 0;
}
