/* #1145: I bind nominal annotations under the declared module owner and give
 * the borrowed environment context back on every result. */
#include "../src/nanolang.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

int g_argc = 0;
char **g_argv = NULL;
char g_project_root[4096] = ".";
const char *get_project_root(void) { return g_project_root; }

static ASTNode *parse(const char *source) {
    int count = 0;
    Token *tokens = tokenize(source, &count);
    assert(tokens);
    ASTNode *program = parse_program(tokens, count);
    assert(program && program->type == AST_PROGRAM);
    free_tokens(tokens, count);
    return program;
}

static Environment *inferred_environment(void) {
    Environment *env = create_environment();
    assert(env);
    /* The import loader restores this inferred filename owner before
     * type_check_module calls the binder. */
    env->current_module = env_own_checker_allocation(env, strdup("module"));
    assert(env->current_module);
    return env;
}

static void define_record(Environment *env, const char *owner, bool is_extern) {
    StructDef record = {0};
    record.name = strdup("Record");
    record.module_name = strdup(owner);
    record.is_pub = true;
    record.is_extern = is_extern;
    assert(record.name && record.module_name);
    env_define_struct(env, record);
}

static void binds_success_under_declared_owner(void) {
    Environment *env = inferred_environment();
    char *borrowed = env->current_module;
    /* The same source name already belongs to an imported owner. */
    define_record(env, "payload", false);
    ASTNode *program = parse("module nvm2c_module\npub struct Record { value: int }\n");
    assert(bind_nominal_records(program, env));
    assert(env->current_module == borrowed && !strcmp(env->current_module, "module"));
    ASTNode *declaration = program->as.program.items[1];
    assert(declaration->type == AST_STRUCT_DEF);
    assert(!strcmp(declaration->as.struct_def.original_name, "Record"));
    /* The bound identity is the declared owner's, never the inferred file's. */
    assert(strstr(declaration->as.struct_def.name, "6e766d32635f6d6f64756c65_Record"));
    assert(!strstr(declaration->as.struct_def.name, "__nano_record_6d6f64756c65_"));
    free_ast(program);
    free_environment(env);
}

static void restores_after_refusal(void) {
    Environment *env = inferred_environment();
    char *borrowed = env->current_module;
    define_record(env, "foreign_owner", true);
    ASTNode *program = parse("module nvm2c_module\npub struct Record { value: int }\n");
    program->as.program.items[1]->as.struct_def.is_extern = true;
    assert(!bind_nominal_records(program, env));
    assert(env->current_module == borrowed && !strcmp(env->current_module, "module"));
    free_ast(program);
    free_environment(env);
}

static void restores_without_declaration(void) {
    Environment *env = inferred_environment();
    char *borrowed = env->current_module;
    ASTNode *program = parse("struct Local { value: int }\n");
    assert(bind_nominal_records(program, env));
    assert(env->current_module == borrowed);
    free_ast(program);
    free_environment(env);
}

int main(void) {
    binds_success_under_declared_owner();
    restores_after_refusal();
    restores_without_declaration();
    puts("nominal owner context: ok");
    return 0;
}
