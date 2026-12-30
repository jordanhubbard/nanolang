/* #1638: the typechecker's module context strings have one owner.
 *
 * `module <name>` makes type_check/type_check_module install a heap copy of
 * the name as env->current_module, and load_module_internal installs a
 * path-derived name while it checks an imported module. Both copies used to
 * leak: the root copy was never freed, and the imported one was freed only
 * when the module had its own declaration (and the replacement then leaked).
 * The environment now owns them as checker allocations. Enum definitions
 * checked in either context also release their module_name copy, and a
 * rejected duplicate EnumDef is released instead of dropped. I run every case
 * under a real leak checker (LeakSanitizer on Linux, leaks(1) on Darwin), so
 * a missing free fails the run and a stray free of a borrowed AST or
 * environment string fails under the allocator. */
#include "../src/nanolang.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

int g_argc = 0;
char **g_argv = NULL;
char g_project_root[4096] = ".";
const char *get_project_root(void) { return g_project_root; }

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "FAILED: %s at line %d\n", #cond, __LINE__); exit(1); } } while (0)

/* I mirror bin/nano_virt's root pipeline and its full teardown. */
static bool check_source(const char *source, const char *file, bool as_module) {
    int token_count = 0;
    Token *tokens = tokenize(source, &token_count);
    CHECK(tokens);
    ASTNode *program = parse_program(tokens, token_count);
    CHECK(program);
    clear_module_cache();
    Environment *env = create_environment();
    CHECK(env);
    ModuleList *modules = create_module_list();
    typecheck_set_current_file(file);
    env_set_current_file(env, file);
    bool ok = process_imports(program, env, modules, file);
    if (ok) ok = as_module ? type_check_module(program, env) : type_check(program, env);
    if (ok) {
        /* The root context is the declared name, not a borrowed AST string. */
        CHECK(env->current_module);
        CHECK(env->current_module != program->as.program.items[0]->as.module_decl.name);
    }
    free_ast(program);
    free_environment(env);
    free_module_list(modules);
    clear_module_cache();
    free_tokens(tokens, token_count);
    return ok;
}

static const char *ROOT_WITH_DECL =
    "module root_ctx\n"
    "enum Tone { Low, High }\n"
    "fn main() -> int { return 0 }\n"
    "shadow main { assert (== (main) 0) }\n";

/* Under #1700 I copy the outer payload's nominal name when each arm binds
 * the same name. Both match forms must release that copy when replacing it. */
static const char *ROOT_WITH_MATCH_BINDINGS =
    "module root_ctx\n"
    "struct Box { value: int }\n"
    "union Choice { Some { number: int }, None {} }\n"
    "fn main() -> int {\n"
    "    let payload: Box = Box { value: 1 }\n"
    "    let choice: Choice = Choice.Some { number: 42 }\n"
    "    match choice {\n"
    "        Some(payload) => { assert (== payload.number 42) }\n"
    "        None(_) => { assert false }\n"
    "    }\n"
    "    let number: int = match choice {\n"
    "        Some(payload) => payload.number\n"
    "        None(_) => 0\n"
    "    }\n"
    "    return (- number (+ payload.value 41))\n"
    "}\n"
    "shadow main { assert (== (main) 0) }\n";

/* modules/std/env.nano declares `module std_env`, so its check replaces the
 * path-derived context name mid-module. */
static const char *ROOT_IMPORTING_DECLARED_MODULE =
    "module root_ctx\n"
    "from \"modules/std/env.nano\" import argc\n"
    "fn main() -> int { return (argc) }\n"
    "shadow main { assert (>= (main) 0) }\n";

static const char *ROOT_IMPORTING_UNDECLARED_MODULE_FMT =
    "module root_ctx\n"
    "from \"%s\" import helper\n"
    "fn main() -> int { return (helper) }\n"
    "shadow main { assert (== (main) 7) }\n";

static const char *ROOT_IMPORTING_REJECTED_MODULE_FMT =
    "module root_ctx\n"
    "from \"%s\" import broken\n"
    "fn main() -> int { return (broken) }\n"
    "shadow main { assert (== (main) 0) }\n";

static void write_file(const char *path, const char *text) {
    FILE *f = fopen(path, "w");
    CHECK(f);
    CHECK(fputs(text, f) >= 0);
    CHECK(fclose(f) == 0);
}

int main(void) {
    CHECK(check_source(ROOT_WITH_DECL, "root_ctx.nano", false));
    CHECK(check_source(ROOT_WITH_DECL, "root_ctx.nano", true));
    CHECK(check_source(ROOT_WITH_MATCH_BINDINGS, "root_ctx.nano", false));
    CHECK(check_source(ROOT_IMPORTING_DECLARED_MODULE, "root_ctx.nano", false));

    char dir[] = "/tmp/nl1638.XXXXXX";
    CHECK(mkdtemp(dir));
    char plain[256], rejected[256], source[1024];

    /* No declaration: the path-derived name is the only context copy. */
    snprintf(plain, sizeof plain, "%s/plain_helper.nano", dir);
    write_file(plain,
        "pub enum Shade { Light = 3, Dark = 7 }\n"
        "pub fn helper() -> int { return 7 }\n"
        "shadow helper { assert (== (helper) 7) }\n");
    snprintf(source, sizeof source, ROOT_IMPORTING_UNDECLARED_MODULE_FMT, plain);
    CHECK(check_source(source, "root_ctx.nano", false));

    /* A declared module that fails its check takes the error path. */
    snprintf(rejected, sizeof rejected, "%s/rejected_helper.nano", dir);
    write_file(rejected,
        "module rejected_helper\n"
        "pub fn broken() -> int { return \"not an int\" }\n"
        "shadow broken { assert (== (broken) 0) }\n");
    snprintf(source, sizeof source, ROOT_IMPORTING_REJECTED_MODULE_FMT, rejected);
    CHECK(!check_source(source, "root_ctx.nano", false));

    unlink(plain);
    unlink(rejected);
    rmdir(dir);
    printf("typechecker module context ownership: OK\n");
    return 0;
}
