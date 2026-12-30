/* repl.c -- Interactive REPL for nanolang
 *
 * run_repl() is called by:
 *   - nanorepl standalone binary (repl_main.c)
 *   - nano --repl flag            (nano_main.c)
 *
 * Each input line is parsed and evaluated in a persistent environment so that
 * variables and functions defined in earlier lines remain visible.  Readline
 * is used for line editing and history when available.
 *
 * Multi-line input: if the line has unbalanced (, [ or { the REPL keeps
 * reading (with a continuation prompt) until the brackets are balanced.
 *
 * Hot-reload commands:
 *   :load <file.nano>   -- load and eval a .nano file into the current session
 *   :save <file.nano>   -- save all source fragments evaluated this session
 *   :reload <file.nano> -- recompile file and hot-patch changed function
 *                          bindings in the running environment (no restart)
 */

#define _POSIX_C_SOURCE 200809L

#include "nanolang.h"
#include "interpreter_ffi.h"
#include <limits.h>
#include <string.h>
#include <unistd.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef HAVE_READLINE
/* readline's deprecated 'Function' typedef clashes with nanolang's Function type */
#  define Function RL_Function_deprecated
#  include <readline/readline.h>
#  include <readline/history.h>
#  undef Function
#endif

/* --- bracket balance helper ----------------------------------------------- */

/* Returns >0 if more input is needed (unbalanced open), 0 if balanced. */
static int bracket_balance(const char *src) {
    int depth = 0;
    bool in_string = false;
    char str_delim = 0;
    for (const char *p = src; *p; p++) {
        if (in_string) {
            if (*p == '\\') { p++; continue; }
            if (*p == str_delim) in_string = false;
            continue;
        }
        if (*p == '"' || *p == '\'') { in_string = true; str_delim = *p; continue; }
        if (*p == '(' || *p == '[' || *p == '{') depth++;
        if (*p == ')' || *p == ']' || *p == '}') depth--;
    }
    return depth > 0 ? depth : 0;
}

/* --- line reading ---------------------------------------------------------- */

static char *read_line_repl(const char *prompt) {
#ifdef HAVE_READLINE
    char *line = readline(prompt);
    if (line && *line) add_history(line);
    return line;   /* caller must free() */
#else
    printf("%s", prompt);
    fflush(stdout);
    char buf[4096];
    if (!fgets(buf, sizeof(buf), stdin)) return NULL;
    size_t len = strlen(buf);
    if (len > 0 && buf[len - 1] == '\n') buf[len - 1] = '\0';
    return strdup(buf);
#endif
}

/* Read a (possibly multi-line) input.  Returns heap-allocated source or NULL
 * on EOF. */
static char *read_input(void) {
    char *line = read_line_repl("nano> ");
    if (!line) return NULL;

    char *src = line;
    while (bracket_balance(src) > 0) {
        char *cont = read_line_repl("...   ");
        if (!cont) break;
        size_t old_len = strlen(src);
        size_t add_len = strlen(cont);
        char *next = realloc(src, old_len + add_len + 2);
        if (!next) { free(cont); break; }
        src = next;
        src[old_len] = '\n';
        memcpy(src + old_len + 1, cont, add_len + 1);
        free(cont);
    }
    return src;
}

/* --- value display --------------------------------------------------------- */

static void show_result(Value val, Environment *env) {
    if (val.type == VAL_VOID) return;
    printf("=> ");
    repl_print_value(val, env);
    printf("\n");
}

/* --- help / banner --------------------------------------------------------- */

static void print_banner(void) {
    printf("nanolang REPL  (type :help for commands, Ctrl-D to exit)\n");
}

static void print_help(void) {
    printf(":help              -- show this message\n");
    printf(":quit              -- exit the REPL\n");
    printf(":env               -- list bound variable names\n");
    printf(":modules           -- list loaded modules and their public functions\n");
    printf(":clear             -- clear variable bindings (functions are retained)\n");
    printf(":load <file.nano>  -- load and evaluate a .nano file into this session\n");
    printf(":save <file.nano>  -- save all source typed/loaded this session to a file\n");
    printf(":reload <file.nano>-- recompile file and hot-patch changed function bindings\n");
    printf("\n");
    printf("Any nanolang expression or statement is evaluated immediately.\n");
    printf("Variables and functions persist across lines.\n");
    printf("Function calls use prefix syntax: (func arg1 arg2)\n");
}

/* --- AST lifetime management ---------------------------------------------- */
/*
 * I retain programs and their source until the environment that borrows from
 * them retires.
 */
typedef struct {
    ASTNode *program;
    char *source;
} ReplProgram;

typedef struct {
    ReplProgram *items;
    size_t count, capacity;
    bool retire;
} ReplPrograms;

static bool repl_reserve_program(ReplPrograms *programs) {
    if (programs->count < programs->capacity) return true;
    size_t max = SIZE_MAX / sizeof *programs->items;
    if (programs->capacity > max / 2) return false;
    size_t capacity = programs->capacity ? programs->capacity * 2 : 64;
    ReplProgram *items = realloc(programs->items, capacity * sizeof *items);
    if (!items) return false;
    programs->items = items;
    programs->capacity = capacity;
    return true;
}

/* I consume both allocations even if I cannot admit the input. */
static bool repl_track(ReplPrograms *programs, ASTNode *program, char *source) {
    if (!repl_reserve_program(programs)) {
        free_ast(program);
        free(source);
        fprintf(stderr, "error: I rejected this REPL input because I could not retain it\n");
        return false;
    }
    programs->items[programs->count++] = (ReplProgram){program, source};
    return true;
}

static void repl_free_all(ReplPrograms *programs) {
    for (size_t i = 0; i < programs->count; i++) {
        free_ast(programs->items[i].program);
        free(programs->items[i].source);
    }
    free(programs->items);
}

/* ── Source history for :save ──────────────────────────────────────────────
 *
 * We keep a parallel list of source strings that were typed interactively
 * (not loaded from files — those have their own source on disk).  This lets
 * :save write a file that can be :load-ed in a new session to restore state.
 */
#define REPL_MAX_HISTORY 4096
static char *g_repl_history[REPL_MAX_HISTORY]; /* raw source strings, heap-alloc */
static int   g_repl_history_count = 0;

static void repl_history_append(const char *src) {
    if (g_repl_history_count < REPL_MAX_HISTORY) {
        g_repl_history[g_repl_history_count++] = strdup(src);
    }
}

static void repl_history_free(void) {
    for (int i = 0; i < g_repl_history_count; i++) free(g_repl_history[i]);
    g_repl_history_count = 0;
}

/* ── Read entire file into heap-allocated string ───────────────────────── */

static char *read_file_contents(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz < 0) { fclose(f); return NULL; }
    rewind(f);
    char *buf = malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return NULL; }
    size_t got = fread(buf, 1, (size_t)sz, f);
    buf[got] = '\0';
    fclose(f);
    return buf;
}

/* ── Admission checkpoint: a rejected input publishes nothing (#1227) ──── *
 *
 * Imports and the checker register declarations, aliases, generic instances
 * and module metadata into the live environment before they decide whether
 * the input is acceptable. Every one of those registries only grows during an
 * admission, so I record their lengths (and the heads of the prepend-only
 * import lists) first. On rejection I cut each registry back to its recorded
 * length and dispose of the withdrawn tail with the environment's own
 * teardown, so earlier variables, functions, values and modules keep their
 * identity. Modules first loaded by the rejected input leave the loader cache
 * too, so a later import loads them afresh instead of finding a cached AST
 * whose declarations I have withdrawn.
 */
typedef struct {
    int symbols, functions, structs, enums, unions, opaque_types, effects;
    int generic_instances, generic_func_instances, namespaces, modules;
    int service_origins, selective_imports, module_cache;
    int *module_function_counts; /* per pre-existing module */
    int *module_struct_counts;
    GlobalImport *global_imports;
    EnumImport *enum_imports;
    EffectImport *effect_imports;
    char *current_module;        /* owned copy of the name */
    bool current_module_is_unsafe;
    bool builtins_registered;
} ReplCheckpoint;

static void repl_checkpoint_take(Environment *env, ReplCheckpoint *cp) {
    memset(cp, 0, sizeof *cp);
    cp->symbols = env->symbol_count;
    cp->functions = env->function_count;
    cp->structs = env->struct_count;
    cp->enums = env->enum_count;
    cp->unions = env->union_count;
    cp->opaque_types = env->opaque_type_count;
    cp->effects = env->effect_count;
    cp->generic_instances = env->generic_instance_count;
    cp->generic_func_instances = env->generic_func_instance_count;
    cp->namespaces = env->namespace_count;
    cp->modules = env->module_count;
    cp->service_origins = env->service_origin_count;
    cp->selective_imports = env->import_tracker ? env->import_tracker->import_count : 0;
    cp->module_cache = module_cache_count();
    if (env->module_count > 0) {
        cp->module_function_counts = calloc((size_t)env->module_count, sizeof(int));
        cp->module_struct_counts = calloc((size_t)env->module_count, sizeof(int));
        if (!cp->module_function_counts || !cp->module_struct_counts) {
            fprintf(stderr, "error: out of memory checkpointing the REPL environment\n");
            exit(1);
        }
        for (int i = 0; i < env->module_count; i++) {
            cp->module_function_counts[i] = env->modules[i].function_count;
            cp->module_struct_counts[i] = env->modules[i].struct_count;
        }
    }
    cp->global_imports = env->global_imports;
    cp->enum_imports = env->enum_imports;
    cp->effect_imports = env->effect_imports;
    if (env->current_module) {
        cp->current_module = strdup(env->current_module);
        if (!cp->current_module) {
            fprintf(stderr, "error: out of memory checkpointing the REPL environment\n");
            exit(1);
        }
    }
    cp->current_module_is_unsafe = env->current_module_is_unsafe;
    cp->builtins_registered = env->builtins_registered;
}

static void repl_checkpoint_release(ReplCheckpoint *cp) {
    free(cp->module_function_counts);
    free(cp->module_struct_counts);
    free(cp->current_module);
    memset(cp, 0, sizeof *cp);
}

/* Moves elements [keep, *count) of *array into a fresh array owned by the
 * scratch environment, and truncates the live registry to keep. */
static void *repl_take_tail(void *array, int *count, int keep, size_t size, int *taken) {
    *taken = 0;
    if (!array || *count <= keep) return NULL;
    int n = *count - keep;
    void *tail = malloc((size_t)n * size);
    if (!tail) {
        fprintf(stderr, "error: out of memory withdrawing a rejected REPL input\n");
        exit(1);
    }
    memcpy(tail, (char *)array + (size_t)keep * size, (size_t)n * size);
    *count = keep;
    *taken = n;
    return tail;
}

/* Array parameter placeholders are owned by the live environment's
 * checker_allocations list; detach them before free_environment(scratch)
 * runs static-array reclamation so they are freed once at session exit. */
static void repl_detach_checker_owned_arrays(const Environment *owner,
                                             Symbol *symbols, int count) {
    for (int i = 0; i < count; i++) {
        if (symbols[i].value.type == VAL_ARRAY &&
            env_is_checker_allocation(owner, symbols[i].value.as.array_val)) {
            symbols[i].value = create_void();
        }
    }
}

static void repl_checkpoint_restore(Environment *env, ReplCheckpoint *cp,
                                    ReplPrograms *programs) {
    /* Everything withdrawn from growing registries is disposed of by the
     * environment's own teardown, including checker placeholder values such
     * as struct parameter copies (#1227). */
    Environment *scratch = calloc(1, sizeof *scratch);
    if (!scratch) {
        fprintf(stderr, "error: out of memory withdrawing a rejected REPL input\n");
        exit(1);
    }
    if (env->symbol_count > cp->symbols) {
        env_symbol_index_invalidate(env);
        scratch->symbols = repl_take_tail(env->symbols, &env->symbol_count, cp->symbols,
                                          sizeof(Symbol), &scratch->symbol_count);
        repl_detach_checker_owned_arrays(env, scratch->symbols, scratch->symbol_count);
    }

    /* Function names and bodies borrow the tracked ASTs; the name index
     * rebuilds itself once it sees fewer slots than it indexed. */
    if (env->function_count > cp->functions) env->function_count = cp->functions;
    while (env->effect_count > cp->effects)
        env_free_effect_def(&env->effects[--env->effect_count]);
    if (env->import_tracker && env->import_tracker->import_count > cp->selective_imports)
        env->import_tracker->import_count = cp->selective_imports;

    /* Module metadata entries that existed before keep their identity but
     * lose any export names the rejected input appended. */
    for (int i = 0; i < cp->modules && i < env->module_count; i++) {
        ModuleInfo *mod = &env->modules[i];
        for (int j = cp->module_function_counts[i]; j < mod->function_count; j++)
            free(mod->exported_functions[j]);
        if (mod->function_count > cp->module_function_counts[i])
            mod->function_count = cp->module_function_counts[i];
        for (int j = cp->module_struct_counts[i]; j < mod->struct_count; j++)
            free(mod->exported_structs[j]);
        if (mod->struct_count > cp->module_struct_counts[i])
            mod->struct_count = cp->module_struct_counts[i];
    }

    scratch->structs = repl_take_tail(env->structs, &env->struct_count, cp->structs,
                                      sizeof(StructDef), &scratch->struct_count);
    scratch->enums = repl_take_tail(env->enums, &env->enum_count, cp->enums,
                                    sizeof(EnumDef), &scratch->enum_count);
    scratch->unions = repl_take_tail(env->unions, &env->union_count, cp->unions,
                                     sizeof(UnionDef), &scratch->union_count);
    scratch->opaque_types = repl_take_tail(env->opaque_types, &env->opaque_type_count,
                                           cp->opaque_types, sizeof(OpaqueTypeDef),
                                           &scratch->opaque_type_count);
    scratch->generic_instances = repl_take_tail(env->generic_instances,
                                                &env->generic_instance_count,
                                                cp->generic_instances,
                                                sizeof(GenericInstantiation),
                                                &scratch->generic_instance_count);
    scratch->generic_func_instances = repl_take_tail(env->generic_func_instances,
                                                     &env->generic_func_instance_count,
                                                     cp->generic_func_instances,
                                                     sizeof(GenericFuncInstance),
                                                     &scratch->generic_func_instance_count);
    scratch->namespaces = repl_take_tail(env->namespaces, &env->namespace_count,
                                         cp->namespaces, sizeof(ModuleNamespace),
                                         &scratch->namespace_count);
    scratch->modules = repl_take_tail(env->modules, &env->module_count, cp->modules,
                                      sizeof(ModuleInfo), &scratch->module_count);

    /* Prepend-only import lists: detach the nodes added since the checkpoint. */
    if (env->enum_imports != cp->enum_imports) {
        EnumImport *head = env->enum_imports, *last = head;
        while (last->next && last->next != cp->enum_imports) last = last->next;
        last->next = NULL;
        scratch->enum_imports = head;
        env->enum_imports = cp->enum_imports;
    }
    if (env->effect_imports != cp->effect_imports) {
        EffectImport *head = env->effect_imports, *last = head;
        while (last->next && last->next != cp->effect_imports) last = last->next;
        last->next = NULL;
        scratch->effect_imports = head;
        env->effect_imports = cp->effect_imports;
    }
    /* Global import nodes are checker allocations the live environment keeps
     * owning; I only unlink them. */
    env->global_imports = cp->global_imports;

    while (env->service_origin_count > cp->service_origins)
        free(env->service_origins[--env->service_origin_count]);

    /* A `module` declaration in the rejected input replaced the context. */
    bool same_module = (!env->current_module && !cp->current_module) ||
        (env->current_module && cp->current_module &&
         strcmp(env->current_module, cp->current_module) == 0);
    if (!same_module) {
        /* The replaced context is a checker allocation the environment
         * already owns (#1638); I hand it my copy the same way. */
        env->current_module = env_own_checker_allocation(env, cp->current_module);
        cp->current_module = NULL;
    }
    env->current_module_is_unsafe = cp->current_module_is_unsafe;
    env->builtins_registered = cp->builtins_registered;

    while (module_cache_count() > cp->module_cache) {
        /* If I cannot take ownership, the cache keeps the ASTs until teardown.
         * I retire the session so a later import cannot see a withdrawn module. */
        if (!repl_reserve_program(programs)) {
            fprintf(stderr, "error: I am closing the REPL because I could not retain withdrawn modules\n");
            programs->retire = true;
            break;
        }
        ASTNode *ast = module_cache_pop();
        /* Withdrawn declarations may still be borrowed by diagnostics state;
         * the session frees these ASTs with its own programs. */
        if (ast) programs->items[programs->count++] = (ReplProgram){ast, NULL};
    }

    free_environment(scratch);
    repl_checkpoint_release(cp);
}

/* ── Admission: check, then evaluate with retained nominal metadata ───── *
 *
 * The checker registers each top-level `let` as a placeholder symbol (void
 * value) that carries the checked nominal name (struct/union/enum, or the
 * record element of an array). Evaluation then defines the real binding,
 * which the runtime inserts without that name, so a later input such as
 * `point.value` cannot resolve its struct type (#1228).
 *
 * I move the checked nominal name off each placeholder, drop the placeholders
 * so only evaluated bindings stay live, and attach the name to the binding
 * that evaluation defines. Values and their ownership are untouched: I only
 * move a metadata string the checker already owns.
 */
typedef struct {
    const ASTNode *decl;  /* borrowed: the tracked `let` node */
    char *nominal;        /* owned checked struct_type_name, or NULL */
    bool is_resource;
} ReplCheckedLet;

static int collect_checked_lets(Environment *env, int before, ASTNode *program,
                                ReplCheckedLet **out) {
    *out = NULL;
    int count = 0;
    for (int i = 0; i < program->as.program.count; i++)
        if (program->as.program.items[i]->type == AST_LET) count++;
    if (count == 0) return 0;
    ReplCheckedLet *lets = calloc((size_t)count, sizeof *lets);
    if (!lets) { fprintf(stderr, "error: out of memory retaining REPL binding metadata\n"); exit(1); }
    int n = 0;
    for (int i = 0; i < program->as.program.count; i++) {
        ASTNode *item = program->as.program.items[i];
        if (item->type != AST_LET) continue;
        lets[n].decl = item;
        /* The placeholder stamped with this declaration holds the checked
         * facts; the newest same-name placeholder is only a fallback. */
        Symbol *placeholder = NULL;
        for (int s = env->symbol_count - 1; s >= before && !placeholder; s--)
            if (env->symbols[s].global_declaration == item) placeholder = &env->symbols[s];
        for (int s = env->symbol_count - 1; s >= before && !placeholder; s--) {
            Symbol *sym = &env->symbols[s];
            if (!sym->global_declaration && sym->name && item->as.let.name &&
                strcmp(sym->name, item->as.let.name) == 0) placeholder = sym;
        }
        if (placeholder) {
            lets[n].nominal = placeholder->struct_type_name;
            lets[n].is_resource = placeholder->is_resource;
            placeholder->struct_type_name = NULL;
        }
        n++;
    }
    *out = lets;
    return n;
}

static void drop_checker_placeholders(Environment *env, int before) {
    if (env->symbol_count <= before) return;
    env_symbol_index_invalidate(env);
    Environment *scratch = calloc(1, sizeof *scratch);
    if (!scratch) {
        fprintf(stderr, "error: out of memory dropping REPL checker placeholders\n");
        exit(1);
    }
    scratch->symbols = repl_take_tail(env->symbols, &env->symbol_count, before,
                                      sizeof(Symbol), &scratch->symbol_count);
    repl_detach_checker_owned_arrays(env, scratch->symbols, scratch->symbol_count);
    free_environment(scratch);
}

static void attach_checked_let(Environment *env, int before_eval, ReplCheckedLet *let) {
    const char *name = let->decl->as.let.name;
    if (!name || env->symbol_count <= before_eval) return;
    Symbol *binding = &env->symbols[env->symbol_count - 1];
    if (!binding->name || strcmp(binding->name, name) != 0) binding = env_get_var(env, name);
    if (!binding) return;
    /* Replace whatever the runtime inherited from an earlier same-name binding. */
    free(binding->struct_type_name);
    binding->struct_type_name = let->nominal;
    binding->is_resource = let->is_resource;
    binding->is_global = true;
    binding->global_declaration = (ASTNode *)let->decl;
    let->nominal = NULL;
}

/* Returns false when the input is rejected by the checker (nothing evaluated). */
static bool admit_program(ASTNode *program, Environment *env, const char *origin,
                          ReplPrograms *programs) {
    ReplCheckpoint checkpoint;
    repl_checkpoint_take(env, &checkpoint);

    ModuleList *mods = create_module_list();
    bool imported = process_imports(program, env, mods, origin);
    free_module_list(mods);
    if (!imported) {
        repl_checkpoint_restore(env, &checkpoint, programs);
        fprintf(stderr, "error: input rejected: an import failed; nothing published\n");
        return false;
    }

    int before = env->symbol_count;
    bool ok = type_check_module(program, env);
    if (!ok) {
        repl_checkpoint_restore(env, &checkpoint, programs);
        fprintf(stderr, "error: input rejected by the type checker; nothing evaluated\n");
        return false;
    }
    repl_checkpoint_release(&checkpoint);
    ReplCheckedLet *lets = NULL;
    int let_count = collect_checked_lets(env, before, program, &lets);
    drop_checker_placeholders(env, before);

    int let_index = 0;
    for (int i = 0; i < program->as.program.count; i++) {
        ASTNode *node = program->as.program.items[i];
        /* Imports were processed above; definitions were registered by the checker. */
        if (node->type == AST_IMPORT || node->type == AST_MODULE_DECL ||
            node->type == AST_FUNCTION || node->type == AST_SHADOW) {
            continue;
        }
        int before_eval = env->symbol_count;
        bool owns_callable;
        Value result = repl_eval_node_with_callable_owner(node, env, &owns_callable);
        if (node->type == AST_LET && let_index < let_count) {
            attach_checked_let(env, before_eval, &lets[let_index]);
        }
        if (node->type == AST_LET) let_index++;
        show_result(result, env);
        if (owns_callable) {
            free_function_value(result);
        }
    }
    for (int i = 0; i < let_count; i++) free(lets[i].nominal);
    free(lets);
    return true;
}

/* ── :load <file> — eval file contents in current env ─────────────────── */

/* I consume the heap-allocated source on each path. */
static int eval_file_source(const char *path, char *src, Environment *env,
                            ReplPrograms *programs) {
    int token_count = 0;
    Token *tokens = tokenize(src, &token_count);
    if (!tokens) {
        fprintf(stderr, "error: lexing '%s' failed\n", path);
        free(src);
        return -1;
    }
    ASTNode *program = parse_repl_input(tokens, token_count);
    free_tokens(tokens, token_count);
    if (!program) {
        fprintf(stderr, "error: parsing '%s' failed\n", path);
        free(src);
        return -1;
    }
    if (program->type != AST_PROGRAM || program->as.program.count == 0) {
        free_ast(program);
        free(src);
        return 0;
    }
    if (!repl_track(programs, program, src)) return -1;
    int count = program->as.program.count;
    return admit_program(program, env, path, programs) ? count : -1;
}

static void cmd_load(const char *path, Environment *env, ReplPrograms *programs) {
    char *src = read_file_contents(path);
    if (!src) { fprintf(stderr, "error: cannot open '%s'\n", path); return; }
    typecheck_set_current_file(path);
    int n = eval_file_source(path, src, env, programs);
    typecheck_set_current_file("<repl>");
    if (n > 0) printf("; loaded %d definition(s) from '%s'\n", n, path);
    else if (n == 0) printf("(empty file '%s' — nothing loaded)\n", path);
}

/* ── :save <file> — write session source history to file ──────────────── */

static void cmd_save(const char *path) {
    FILE *f = fopen(path, "w");
    if (!f) { fprintf(stderr, "error: cannot write to '%s'\n", path); return; }
    int written = 0;
    for (int i = 0; i < g_repl_history_count; i++) {
        if (g_repl_history[i] && *g_repl_history[i]) {
            fprintf(f, "%s\n", g_repl_history[i]);
            written++;
        }
    }
    fclose(f);
    printf("; saved %d fragment(s) to '%s'\n", written, path);
}

/* ── :reload <file> — hot-patch changed function bindings ─────────────── *
 *
 * Algorithm:
 *   1. Type-check the file in a scratch environment that borrows the live
 *      function signatures the file does not redefine, so cross-references
 *      to live functions resolve. A changed signature rejects the reload.
 *   2. For each function defined in the temp env that also exists in the live
 *      env, overwrite the live binding with the new one (hot-patch in-place).
 *   3. New functions (not previously defined) are added to the live env.
 *   4. The parsed AST is adopted into g_repl_programs so function bodies
 *      that reference AST nodes remain valid after tmp env is freed.
 *
 * Variable state is preserved across reload — only function bindings change.
 */

static bool repl_program_defines_function(const ASTNode *program, const char *name) {
    for (int i = 0; i < program->as.program.count; i++) {
        const ASTNode *item = program->as.program.items[i];
        if (item->type == AST_FUNCTION && item->as.function.name &&
            strcmp(item->as.function.name, name) == 0) return true;
    }
    return false;
}

static bool repl_names_equal(const char *a, const char *b) {
    return (!a && !b) || (a && b && strcmp(a, b) == 0);
}

static bool repl_fn_sigs_equal(FunctionSignature *a, FunctionSignature *b) {
    if (!a || !b) return a == b;
    return function_signatures_equal(a, b);
}

static bool repl_type_infos_equal(const TypeInfo *a, const TypeInfo *b) {
    if (!a || !b) return a == b;
    return type_infos_equal(a, b);
}

/* A hot patch keeps every admitted caller sound only if the parameter and
 * return types it was checked against are unchanged. */
static bool repl_signatures_match(const Function *live, const Function *next) {
    if (live->param_count != next->param_count) return false;
    if (live->return_type != next->return_type) return false;
    if (live->return_type == TYPE_ARRAY &&
        live->return_element_type != next->return_element_type) return false;
    if (!repl_names_equal(live->return_struct_type_name, next->return_struct_type_name))
        return false;
    if (!repl_fn_sigs_equal(live->return_fn_sig, next->return_fn_sig)) return false;
    if (!repl_type_infos_equal(live->return_type_info, next->return_type_info)) return false;
    for (int i = 0; i < live->param_count; i++) {
        const Parameter *a = &live->params[i], *b = &next->params[i];
        if (a->type != b->type) return false;
        if (a->type == TYPE_ARRAY && a->element_type != b->element_type) return false;
        if (!repl_names_equal(a->struct_type_name, b->struct_type_name)) return false;
        if (!repl_fn_sigs_equal(a->fn_sig, b->fn_sig)) return false;
        if (!repl_type_infos_equal(a->type_info, b->type_info)) return false;
    }
    return true;
}

/* I compare the declaration tokens, including parameter names and contracts
 * that the parser inserts into the body. Source locations can move. */
static bool repl_definitions_match(const ASTNode *live, const ASTNode *next) {
    if (!next || !live->reload_tokens || !next->reload_tokens ||
        live->reload_token_count != next->reload_token_count) return false;
    for (int i = 0; i < live->reload_token_count; i++) {
        const Token *a = &live->reload_tokens[i], *b = &next->reload_tokens[i];
        if (a->token_type != b->token_type || !repl_names_equal(a->value, b->value))
            return false;
    }
    return true;
}

static Function *repl_reload_target(Environment *env, const char *name,
                                    const ASTNode *loaded_module) {
    /* I keep name-based patches for files supplied as standalone patches.
     * For an imported file I use its cached source, including alternate paths. */
    if (!loaded_module) return env_get_function(env, name);
    for (int i = 0; i < env->function_count; i++) {
        Function *live = &env->functions[i];
        if (live->name && !live->alias_of && !live->lexical_scope &&
            strcmp(live->name, name) == 0 &&
            get_cached_module_ast(live->source_file) == loaded_module) return live;
    }
    return NULL;
}

typedef struct {
    ASTNode *item;
    int live_slot;
    Type return_type;
    bool unchanged;
} ReplPatch;

static void cmd_reload(const char *path, Environment *env, ReplPrograms *programs) {
    char *src = read_file_contents(path);
    if (!src) { fprintf(stderr, "error: cannot open '%s'\n", path); return; }

    typecheck_set_current_file(path);
    int token_count = 0;
    Token *tokens = tokenize(src, &token_count);
    if (!tokens) {
        fprintf(stderr, "error: lexing '%s' failed\n", path);
        free(src); typecheck_set_current_file("<repl>"); return;
    }
    ASTNode *program = parse_repl_input(tokens, token_count);
    free_tokens(tokens, token_count);
    if (!program) {
        fprintf(stderr, "error: parsing '%s' failed\n", path);
        free(src); typecheck_set_current_file("<repl>"); return;
    }
    if (program->type != AST_PROGRAM || program->as.program.count == 0) {
        free_ast(program); free(src);
        typecheck_set_current_file("<repl>");
        printf("(empty file '%s' — nothing reloaded)\n", path);
        return;
    }

    int n_items = program->as.program.count;
    ASTNode **new_items = calloc((size_t)n_items, sizeof *new_items);
    ReplPatch *patches = calloc((size_t)n_items, sizeof *patches);
    if (!new_items || !patches) {
        free(new_items); free(patches);
        free_ast(program); free(src);
        typecheck_set_current_file("<repl>");
        fprintf(stderr, "error: out of memory\n"); return;
    }

    /* I resolve session bindings by their live declaration identity. Reload
     * preserves their values, so a file's top-level lets cannot supply new
     * bindings to the checker. */
    Environment *tmp = create_environment();
    for (int s = 0; s < env->symbol_count; s++) {
        const Symbol *live = &env->symbols[s];
        if (!live->name || !live->is_global || !live->global_declaration) continue;
        env_define_var_with_type_info(tmp, live->name, live->type, live->element_type,
                                     live->type_info, live->is_mut, create_void());
        Symbol *binding = &tmp->symbols[tmp->symbol_count - 1];
        binding->is_global = true;
        binding->global_declaration = live->global_declaration;
        binding->is_resource = live->is_resource;
        binding->resource_state = live->resource_state;
        free(binding->struct_type_name);
        binding->struct_type_name = live->struct_type_name ? strdup(live->struct_type_name) : NULL;
    }

    /* I lend the scratch checker signatures for functions outside the patch.
     * Its teardown never frees borrowed function entries. */
    for (int f = 0; f < env->function_count; f++) {
        Function *live = &env->functions[f];
        if (!live->name || !live->body || live->is_extern || live->module_name) continue;
        if (repl_program_defines_function(program, live->name)) continue;
        if (env_get_function(tmp, live->name)) continue;
        env_define_function(tmp, *live);
    }
    ASTNode wrapper = *program;
    wrapper.as.program.items = new_items;
    wrapper.as.program.count = 0;
    for (int i = 0; i < n_items; i++) {
        ASTNode *item = program->as.program.items[i];
        if (item->type != AST_LET) new_items[wrapper.as.program.count++] = item;
    }
    bool ok = type_check_module(&wrapper, tmp);
    typecheck_set_current_file("<repl>");
    if (!ok) {
        free(new_items); free(patches);
        free_environment(tmp);
        free_ast(program); free(src);
        fprintf(stderr, "error: '%s' failed type checking — nothing reloaded\n", path);
        return;
    }

    /* Function records in tmp own checker allocations (names, type info) that
     * die with tmp, so I only borrow AST-owned fields from the tracked program.
     * I decide every patch before touching the live environment. */
    const char *module_source = get_cached_module_source_path(path);
    const ASTNode *loaded_module = get_cached_module_ast(module_source);
    int new_count = 0, patch_count = 0, unchanged_count = 0;
    for (int i = 0; i < n_items; i++) {
        ASTNode *item = program->as.program.items[i];
        if (item->type != AST_FUNCTION || !item->as.function.name) continue;
        Function *checked = env_get_function(tmp, item->as.function.name);
        if (!checked || !checked->body) continue;
        Function *live = repl_reload_target(env, item->as.function.name, loaded_module);
        if (live && live->body) {
            /* Callers already admitted were checked against the live
             * signature; a changed signature would make them unsound. */
            if (!repl_signatures_match(live, checked)) {
                fprintf(stderr, "error: '%s' changes the signature of '%s' — nothing reloaded\n",
                        path, item->as.function.name);
                free(new_items); free(patches);
                free_environment(tmp);
                free_ast(program); free(src);
                return;
            }
            bool unchanged = repl_definitions_match(live->body, item->as.function.body);
            patches[patch_count++] = (ReplPatch){
                .item = item,
                .live_slot = (int)(live - env->functions),
                .return_type = checked->return_type,
                .unchanged = unchanged
            };
            if (unchanged) unchanged_count++;
        } else if (!live) {
            new_items[new_count++] = item;
        }
    }
    /* A new function is checked with its own shadow test, as on :load. */
    int new_fn_count = new_count;
    for (int i = 0; i < n_items && new_fn_count > 0; i++) {
        ASTNode *item = program->as.program.items[i];
        if (item->type != AST_SHADOW || !item->as.shadow.function_name) continue;
        for (int k = 0; k < new_fn_count; k++) {
            if (strcmp(new_items[k]->as.function.name, item->as.shadow.function_name) == 0) {
                new_items[new_count++] = item;
                break;
            }
        }
    }
    free_environment(tmp);

    /* I keep the AST only if the live environment can borrow from it. */
    bool adopted = new_count > 0 || patch_count > unchanged_count;
    if (adopted && !repl_track(programs, program, src)) {
        free(new_items);
        free(patches);
        return;
    }

    /* New functions are registered by the checker in the live environment,
     * which then owns their checker allocations. A rejection withdraws them
     * and leaves every existing binding unpatched (#1227). */
    if (new_count > 0) {
        ReplCheckpoint checkpoint;
        repl_checkpoint_take(env, &checkpoint);
        wrapper.as.program.count = new_count;
        /* I retain the cache-owned source after this command's input is freed. */
        const char *saved_source_file = env_current_file(env);
        if (module_source) env_set_current_file(env, module_source);
        typecheck_set_current_file(path);
        int symbols_before = env->symbol_count;
        bool added_ok = type_check_module(&wrapper, env);
        env_set_current_file(env, saved_source_file);
        typecheck_set_current_file("<repl>");
        /* Parameters and locals the checker bound are placeholders, not
         * session variables; ordinary admission drops them the same way. */
        if (added_ok) drop_checker_placeholders(env, symbols_before);
        if (!added_ok) {
            repl_checkpoint_restore(env, &checkpoint, programs);
            free(new_items); free(patches);
            fprintf(stderr, "error: '%s' new functions failed type checking — nothing reloaded\n", path);
            return;
        }
        repl_checkpoint_release(&checkpoint);
    }
    int added = new_fn_count;
    int patched = 0;
    for (int i = 0; i < patch_count; i++) {
        ReplPatch *patch = &patches[i];
        ASTNode *item = patch->item;
        if (patch->unchanged) {
            if (!item->as.function.is_anonymous)
                printf("; %s [unchanged]\n", item->as.function.name);
            continue;
        }
        /* I keep the selected slot across new declarations that grow the array. */
        Function *live = &env->functions[patch->live_slot];
        live->body = item->as.function.body;
        live->params = item->as.function.params;
        live->param_count = item->as.function.param_count;
        live->return_type = patch->return_type;
        patched++;
    }
    free(new_items); free(patches);
    if (!adopted) { free_ast(program); free(src); }
    printf("; reload '%s': %d function(s) hot-patched, %d new\n", path, patched, added);
}

/* --- main loop ------------------------------------------------------------ */

int run_repl(void) {
    print_banner();
    ReplPrograms programs = {0};

    clear_module_cache();
    Environment *env = create_environment();
    env->retain_reload_tokens = true;
    (void)ffi_init(false);
    typecheck_set_current_file("<repl>");

    bool running = true;
    while (running && !programs.retire) {
        char *src = read_input();
        if (!src) {
            printf("\n");
            break;
        }

        /* Trim whitespace in-place for command detection */
        char *trimmed = src;
        while (*trimmed == ' ' || *trimmed == '\t') trimmed++;
        size_t tlen = strlen(trimmed);
        while (tlen > 0 && (trimmed[tlen-1] == ' '  || trimmed[tlen-1] == '\t' ||
                            trimmed[tlen-1] == '\r'  || trimmed[tlen-1] == '\n')) {
            trimmed[--tlen] = '\0';
        }

        if (tlen == 0) { free(src); continue; }

        /* Meta-commands */
        if (strcmp(trimmed, ":quit") == 0 || strcmp(trimmed, ":exit") == 0 ||
            strcmp(trimmed, ":q")   == 0) {
            running = false;
            free(src);
            continue;
        }
        if (strcmp(trimmed, ":help") == 0 || strcmp(trimmed, ":h") == 0 ||
            strcmp(trimmed, ":?")   == 0) {
            print_help();
            free(src);
            continue;
        }
        if (strcmp(trimmed, ":env") == 0) {
            printf("Bound variables:\n");
            for (int i = 0; i < env->symbol_count; i++)
                printf("  %s\n", env->symbols[i].name);
            free(src);
            continue;
        }
        if (strcmp(trimmed, ":clear") == 0) {
            env->symbol_count = 0;
            printf("(bindings cleared)\n");
            free(src);
            continue;
        }
        if (strcmp(trimmed, ":modules") == 0) {
            printf("Loaded modules:\n");
            for (int i = 0; i < env->module_count; i++) {
                const ModuleInfo *module = &env->modules[i];
                printf("  %s\n", module->name ? module->name : "<anonymous>");
                for (int j = 0; j < module->function_count; j++)
                    printf("    %s\n", module->exported_functions[j]);
            }
            free(src);
            continue;
        }
        /* :reload <path> */
        if (strncmp(trimmed, ":reload", 7) == 0 &&
            (trimmed[7] == ' ' || trimmed[7] == '\t')) {
            const char *path = trimmed + 8;
            while (*path == ' ' || *path == '\t') path++;
            if (*path == '\0') {
                fprintf(stderr, "Usage: :reload <file.nano>\n");
            } else {
                /* [wasm] note: WASM hot-reload is not supported; use interpreter mode */
                cmd_reload(path, env, &programs);
            }
            free(src);
            continue;
        }

        /* :load <file.nano> */
        if (strncmp(trimmed, ":load ", 6) == 0) {
            const char *path = trimmed + 6;
            while (*path == ' ' || *path == '\t') path++;
            cmd_load(path, env, &programs);
            free(src);
            continue;
        }

        /* :save <file.nano> */
        if (strncmp(trimmed, ":save ", 6) == 0) {
            const char *path = trimmed + 6;
            while (*path == ' ' || *path == '\t') path++;
            cmd_save(path);
            free(src);
            continue;
        }

        /* :reload <file.nano> */
        if (strncmp(trimmed, ":reload ", 8) == 0) {
            const char *path = trimmed + 8;
            while (*path == ' ' || *path == '\t') path++;
            cmd_reload(path, env, &programs);
            free(src);
            continue;
        }

        /* Lex */
        int token_count = 0;
        Token *tokens = tokenize(src, &token_count);
        if (!tokens) {
            fprintf(stderr, "error: lexing failed\n");
            free(src);
            continue;
        }

        /* Parse (REPL mode: accepts any statement, not just top-level decls) */
        ASTNode *program = parse_repl_input(tokens, token_count);
        free_tokens(tokens, token_count);  /* tokens not needed after parse */
        if (!program) {
            fprintf(stderr, "error: parse failed\n");
            free(src);
            continue;
        }

        if (program->type != AST_PROGRAM || program->as.program.count == 0) {
            free_ast(program);
            free(src);
            continue;
        }

        /* Keep the AST and source alive: function bodies registered in the env
         * reference nodes inside this program -- freeing early causes crashes. */
        if (!repl_track(&programs, program, src)) continue;

        /* Check, then evaluate with checked nominal metadata retained. Only
         * accepted input enters the :save history (#1225/#1227). */
        if (admit_program(program, env, "<repl>", &programs)) repl_history_append(trimmed);
    }

    free_environment(env);
    repl_free_all(&programs);
    repl_history_free();
    clear_module_cache();
    return programs.retire ? 1 : 0;
}
