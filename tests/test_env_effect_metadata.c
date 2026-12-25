/* #1149: free_environment releases owned effect metadata, and a rejected
 * duplicate effect definition is released rather than dropped.  Run under a
 * real leak checker (LeakSanitizer on Linux, leaks(1) on Darwin); the
 * functional assertions below also pin the release helper's contract. */
#include "../src/nanolang.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int g_argc = 0;
char **g_argv = NULL;
char g_project_root[4096] = ".";
const char *get_project_root(void) { return g_project_root; }

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "FAILED: %s at line %d\n", #cond, __LINE__); exit(1); } } while (0)

static EffectDef make_effect(const char *name, const char *module, int ops) {
    EffectDef e;
    memset(&e, 0, sizeof e);
    e.name = strdup(name);
    e.original_name = NULL;
    e.module_name = module ? strdup(module) : NULL;
    e.op_count = ops;
    e.ops = calloc((size_t)ops, sizeof(EffectOp));
    for (int i = 0; i < ops; ++i) {
        char buf[32];
        snprintf(buf, sizeof buf, "op%d", i);
        e.ops[i].name = strdup(buf);
        e.ops[i].return_type = TYPE_STRUCT;
        e.ops[i].return_type_name = strdup("Point");
        e.ops[i].param_count = 2;
        e.ops[i].params = calloc(2, sizeof(Parameter));
        e.ops[i].params[0].name = strdup("a");
        e.ops[i].params[1].name = NULL; /* unnamed parameter stays legal */
    }
    return e;
}

static void test_direct_define_and_duplicate(void) {
    Environment *env = create_environment();
    env_define_effect(env, make_effect("IO", NULL, 2));
    env_define_effect(env, make_effect("Log", "m", 1));
    CHECK(env->effect_count == 2);
    /* Duplicate: rejected and released, table unchanged. */
    env_define_effect(env, make_effect("IO", NULL, 3));
    CHECK(env->effect_count == 2);
    CHECK(env->effects[0].op_count == 2);
    CHECK(env_get_effect(env, "IO") == &env->effects[0]);
    free_environment(env);
}

static void test_release_helper_contract(void) {
    EffectDef e = make_effect("State", "m", 1);
    env_free_effect_def(&e);
    CHECK(e.name == NULL && e.module_name == NULL && e.ops == NULL && e.op_count == 0);
    env_free_effect_def(&e); /* idempotent */
    env_free_effect_def(NULL);
    env_define_effect(NULL, make_effect("Orphan", NULL, 1)); /* released, not leaked */
}

static void test_checked_program(void) {
    const char *src =
        "effect Ask {\n    ask : string -> int\n    tell : int -> void\n}\n"
        "pub effect Log {\n    log : string -> void\n}\n"
        "fn main() -> int { return 0 }\n"
        "shadow main { assert (== (main) 0) }\n";
    int n = 0;
    Token *t = tokenize(src, &n);
    CHECK(t != NULL);
    ASTNode *prog = parse_program(t, n);
    CHECK(prog != NULL);
    Environment *env = create_environment();
    CHECK(type_check(prog, env));
    CHECK(env->effect_count == 2);
    CHECK(env_get_effect(env, "Ask") != NULL);
    CHECK(env_get_effect(env, "Ask")->op_count == 2);
    free_environment(env);
    free_ast(prog);
    free_tokens(t, n);
}

int main(void) {
    test_direct_define_and_duplicate();
    test_release_helper_contract();
    test_checked_program();
    printf("env effect metadata release: OK\n");
    return 0;
}
