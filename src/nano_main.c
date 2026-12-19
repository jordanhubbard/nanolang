/* nano_main.c — Tree-walking interpreter entry point for nanolang
 *
 * Usage: nano script.nano [args...]
 *
 * Runs nanolang programs directly via the eval.c interpreter, skipping the
 * C transpiler.  The pipeline is: lex → parse → import → typecheck →
 * supervised shadow tests → run_program (registers top-level items) → main().
 *
 * #1209: interpreter options (help/version, tracing, property tests) are
 * accepted only before the script path; everything after it belongs to the
 * script.  Shadow tests run automatically in a supervised child with the
 * same deadline nanoc uses, and a failing or late shadow refuses the run.
 */

#define _POSIX_C_SOURCE 200809L

#include "nanolang.h"
#include <stdbool.h>
#include "module_builder.h"
#include "interpreter_ffi.h"
#include "cps_pass.h"
#include "coroutine.h"
#include "proptest.h"
#include "tracing.h"
#include "runtime/shadow_timeout.h"
#include <fcntl.h>
#include <signal.h>
#include <sys/wait.h>
#include <time.h>
#include <errno.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* Runtime access for interpreted programs that call argc()/argv() */
int g_argc = 0;
char **g_argv = NULL;

/* Project root (resolved from binary location so module loading works) */
char g_project_root[PATH_MAX] = "";

const char *get_project_root(void) {
    return g_project_root[0] ? g_project_root : ".";
}

static void resolve_project_root(const char *argv0) {
    char exe_path[PATH_MAX];
    if (realpath(argv0, exe_path) == NULL) {
        if (getcwd(g_project_root, sizeof(g_project_root)) == NULL)
            strcpy(g_project_root, ".");
        return;
    }
    char *slash = strrchr(exe_path, '/');
    if (slash) {
        *slash = '\0';
        slash = strrchr(exe_path, '/');
        if (slash) *slash = '\0';
    }
    safe_strncpy(g_project_root, exe_path, sizeof(g_project_root));
}

/* I poll the shadow child until it exits or its deadline passes, measuring the
 * clock after every poll (including the reaping one), so a late reap is late
 * and a clock failure is never on time. I kill and reap only an unreaped
 * child. On WAIT_FAILED errno holds the waitpid error. */
enum {
    NANO_SHADOW_CHILD_EXITED = 0,
    NANO_SHADOW_CHILD_TIMED_OUT = 1,
    NANO_SHADOW_CHILD_CLOCK_FAILED = 2,
    NANO_SHADOW_CHILD_WAIT_FAILED = 3
};

static int nano_supervise_shadow_child(pid_t child, int seconds, int *status) {
    struct timespec start, now, pause = {0, 10000000};
    int clock_ok = clock_gettime(CLOCK_MONOTONIC, &start) == 0;
    for (;;) {
        pid_t waited = waitpid(child, status, WNOHANG);
        if (waited < 0 && errno != EINTR) return NANO_SHADOW_CHILD_WAIT_FAILED;
        int clock_failed = !clock_ok || clock_gettime(CLOCK_MONOTONIC, &now) != 0;
        int expired = !clock_failed && (now.tv_sec - start.tv_sec > seconds ||
            (now.tv_sec - start.tv_sec == seconds && now.tv_nsec >= start.tv_nsec));
        int outcome = clock_failed ? NANO_SHADOW_CHILD_CLOCK_FAILED :
            expired ? NANO_SHADOW_CHILD_TIMED_OUT : NANO_SHADOW_CHILD_EXITED;
        if (waited == child) return outcome;
        if (outcome != NANO_SHADOW_CHILD_EXITED) {
            kill(child, SIGKILL);
            do { waited = waitpid(child, status, 0); } while (waited < 0 && errno == EINTR);
            return waited < 0 ? NANO_SHADOW_CHILD_WAIT_FAILED : outcome;
        }
        nanosleep(&pause, NULL);
    }
}

/* I run the program's shadow tests in a supervised child before any program
 * effect. The child inherits the checked program but cannot change my state;
 * its diagnostics go to stderr so program stdout stays the program's own. */
static bool run_supervised_shadows(ASTNode *program, Environment *env,
                                   const char *input_file) {
    int shadow_seconds = nl_shadow_timeout_seconds(10);
    if (shadow_seconds < 0) return false;
    int completion[2];
    if (pipe(completion) != 0) {
        fprintf(stderr, "I cannot create the shadow completion channel.\n");
        return false;
    }
    if (fcntl(completion[0], F_SETFL, O_NONBLOCK) < 0 ||
        fcntl(completion[0], F_SETFD, FD_CLOEXEC) < 0 ||
        fcntl(completion[1], F_SETFD, FD_CLOEXEC) < 0) {
        close(completion[0]);
        close(completion[1]);
        fprintf(stderr, "I cannot configure the shadow completion channel.\n");
        return false;
    }
    fflush(NULL);
    pid_t child = fork();
    if (child == 0) {
        close(completion[0]);
        signal(SIGALRM, SIG_DFL);
        alarm((unsigned)shadow_seconds);
        /* Shadow execution is not the traced program run. */
        g_tracing_config.enabled = false;
        if (dup2(STDERR_FILENO, STDOUT_FILENO) < 0) _exit(1);
        bool passed = type_check_shadow_scope(program, env, NULL, input_file, false) &&
            run_shadow_tests_scope(program, env, NULL, input_file, false, false);
        unsigned char done = 1;
        if (passed && write(completion[1], &done, 1) != 1) passed = false;
        close(completion[1]);
        fflush(NULL);
        _exit(passed ? 0 : 1);
    }
    int fork_error = errno;
    close(completion[1]);
    if (child < 0) {
        close(completion[0]);
        fprintf(stderr, "I cannot start shadow execution: %s\n", strerror(fork_error));
        return false;
    }
    int status = 0;
    int supervised = nano_supervise_shadow_child(child, shadow_seconds, &status);
    int wait_error = errno;
    unsigned char done = 0;
    bool completed = read(completion[0], &done, 1) == 1 && done == 1;
    close(completion[0]);
    if (supervised == NANO_SHADOW_CHILD_WAIT_FAILED) {
        fprintf(stderr, "I cannot supervise shadow execution: %s\n", strerror(wait_error));
        return false;
    }
    if (supervised == NANO_SHADOW_CHILD_CLOCK_FAILED) {
        fprintf(stderr, "I cannot measure the shadow execution deadline.\n");
        return false;
    }
    if (supervised == NANO_SHADOW_CHILD_TIMED_OUT ||
        (WIFSIGNALED(status) && WTERMSIG(status) == SIGALRM)) {
        fprintf(stderr, "I stopped shadow execution after %d seconds.\n", shadow_seconds);
        return false;
    }
    if (!completed || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        fprintf(stderr, "nano: shadow tests failed; I will not run '%s'.\n", input_file);
        return false;
    }
    return true;
}

/* Run a nanolang source file through the interpreter */
static int interpret_file(const char *input_file, bool do_proptest,
                           const PropTestOptions *proptest_opts) {
    /* Read source */
    FILE *file = fopen(input_file, "r");
    if (!file) {
        fprintf(stderr, "nano: cannot open '%s': %s\n", input_file, strerror(errno));
        return 1;
    }
    fseek(file, 0, SEEK_END);
    long size = ftell(file);
    fseek(file, 0, SEEK_SET);
    char *source = malloc((size_t)size + 1);
    if (!source) { fclose(file); fprintf(stderr, "nano: out of memory\n"); return 1; }
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-result"
    fread(source, 1, (size_t)size, file);
#pragma GCC diagnostic pop
    source[size] = '\0';
    fclose(file);

    /* Phase 1: Lex */
    int token_count = 0;
    Token *tokens = tokenize(source, &token_count);
    if (!tokens) {
        fprintf(stderr, "nano: lexing failed\n");
        free(source);
        return 1;
    }

    /* Phase 2: Parse */
    ASTNode *program = parse_program(tokens, token_count);
    if (!program) {
        fprintf(stderr, "nano: parsing failed\n");
        free_tokens(tokens, token_count);
        free(source);
        return 1;
    }

    /* Phase 3: Create environment and load imports */
    clear_module_cache();
    Environment *env = create_environment();
    ModuleList *modules = create_module_list();
    if (!process_imports(program, env, modules, input_file)) {
        fprintf(stderr, "nano: module loading failed\n");
        free_ast(program);
        free_tokens(tokens, token_count);
        free_environment(env);
        free_module_list(modules);
        clear_module_cache();
        free(source);
        return 1;
    }

    /* Phase 4: Type check (also registers all functions/structs/enums/unions) */
    typecheck_set_current_file(input_file);
    if (!type_check(program, env)) {
        fprintf(stderr, "nano: type checking failed\n");
        free_ast(program);
        free_tokens(tokens, token_count);
        free_environment(env);
        free_module_list(modules);
        clear_module_cache();
        free(source);
        return 1;
    }

    /* Phase 4.5: Initialize FFI and load module shared libraries */
    (void)ffi_init(false);
    for (int i = 0; i < modules->count; i++) {
        const char *module_path = modules->module_paths[i];
        char *module_dir = strdup(module_path);
        char *last_slash = strrchr(module_dir, '/');
        if (last_slash) {
            *last_slash = '\0';
        } else {
            free(module_dir);
            module_dir = strdup(".");
        }
        ModuleBuildMetadata *meta = module_load_metadata(module_dir);
        char mod_name[256];
        if (meta && meta->name) {
            snprintf(mod_name, sizeof(mod_name), "%s", meta->name);
        } else {
            const char *base = last_slash ? (last_slash + 1) : module_path;
            snprintf(mod_name, sizeof(mod_name), "%s", base);
            char *dot = strrchr(mod_name, '.');
            if (dot) *dot = '\0';
        }
        (void)ffi_load_module(mod_name, module_path, env, false);
        if (meta) module_metadata_free(meta);
        free(module_dir);
    }

    /* Phase 4.7: CPS transform (async/await) */
    cps_pass(program);

    /* Phase 4.8: Initialize coroutine scheduler */
    nano_scheduler_init();

    /* Phase 4.9: Shadow tests run automatically before any program effect */
    if (!run_supervised_shadows(program, env, input_file)) {
        free_ast(program);
        free_tokens(tokens, token_count);
        free_environment(env);
        free_module_list(modules);
        clear_module_cache();
        free(source);
        return 1;
    }

    /* Phase 5: Run program (evaluates top-level lets, registers structs/enums/unions) */
    if (!run_program(program, env)) {
        fprintf(stderr, "nano: runtime error\n");
        free_ast(program);
        free_tokens(tokens, token_count);
        free_environment(env);
        free_module_list(modules);
        clear_module_cache();
        free(source);
        return 1;
    }

    /* Phase 5.5: Property-based testing mode */
    if (do_proptest) {
        int prop_rc = proptest_run_program(program, env, proptest_opts, input_file);
        free_ast(program);
        free_tokens(tokens, token_count);
        free_environment(env);
        free_module_list(modules);
        clear_module_cache();
        free(source);
        return prop_rc;
    }

    /* Phase 6: Call main() */
    Function *main_fn = env_get_function(env, "main");
    int exit_code = 0;
    if (main_fn) {
        Value result = call_function("main", NULL, 0, env);
        if (result.type == VAL_INT) {
            exit_code = (int)result.as.int_val;
        }
    }
    /* If no main function, the program ran as a script and we're done */

    /* Phase 6.5: Drain coroutine scheduler — run any pending async coroutines */
    nano_scheduler_run_until_done();

    /* Cleanup */
    free_ast(program);
    free_tokens(tokens, token_count);
    free_environment(env);
    free_module_list(modules);
    clear_module_cache();
    free(source);

    return exit_code;
}

static void print_usage(const char *argv0) {
    printf("nano - Nanolang tree-walking interpreter\n\n");
    printf("Usage: %s [options] <script.nano> [args...]\n\n", argv0);
    printf("Runs a nanolang program directly via the interpreter,\n");
    printf("without compiling to C.  Use 'nanoc' to compile instead.\n");
    printf("Shadow tests run automatically before the program; a failing\n");
    printf("shadow refuses the run.  Options must precede the script path;\n");
    printf("every argument after it is passed to the script.\n\n");
    printf("Options:\n");
    printf("  --help, -h              Show this help message\n");
    printf("  --version               Show version\n");
    printf("  --trace-all             Trace every call and variable operation\n");
    printf("  --trace-function=<name> Trace calls to a function (repeatable)\n");
    printf("  --trace-var=<name>      Trace declarations/reads/assignments of a variable\n");
    printf("  --trace-scope=<name>    Trace everything while <name> is active\n");
    printf("  --trace-regex=<pattern> Trace functions and variables matching a POSIX ERE\n");
    printf("  --proptest              Run @property-annotated functions (QuickCheck-style)\n");
    printf("  --proptest-seed N       Set PRNG seed for reproducibility\n");
    printf("  --proptest-n N          Number of random cases per property (default: 100)\n");
    printf("  --proptest-v            Verbose: print each test case\n");
    printf("  --                      End options; the next argument is the script\n");
}

int main(int argc, char *argv[]) {
    g_argc = argc;
    g_argv = argv;

    resolve_project_root(argv[0]);

    /* Examples use this to pick a smaller workload than compiled C. */
    setenv("NANO_INTERPRETER", "1", 0);

    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }

    /* Parse options before the script name; the script owns the rest. */
    bool do_proptest = false;
    PropTestOptions proptest_opts = {
        .n_runs  = PROPTEST_DEFAULT_RUNS,
        .verbose = false,
        .seed    = 0,
    };

    int script_arg = argc;
    for (int i = 1; i < argc; i++) {
        const char *arg = argv[i];
        if (strcmp(arg, "--help") == 0 || strcmp(arg, "-h") == 0) {
            print_usage(argv[0]);
            tracing_cleanup();
            return 0;
        } else if (strcmp(arg, "--version") == 0) {
            printf("nano (nanolang interpreter)\n");
            tracing_cleanup();
            return 0;
        } else if (strcmp(arg, "--proptest") == 0) {
            do_proptest = true;
        } else if (strcmp(arg, "--proptest-v") == 0) {
            proptest_opts.verbose = true;
        } else if (strcmp(arg, "--proptest-seed") == 0 && i + 1 < argc) {
            proptest_opts.seed = (uint64_t)strtoull(argv[++i], NULL, 10);
        } else if (strcmp(arg, "--proptest-n") == 0 && i + 1 < argc) {
            proptest_opts.n_runs = atoi(argv[++i]);
        } else if (strcmp(arg, "--") == 0) {
            script_arg = i + 1;
            break;
        } else if (arg[0] == '-' && arg[1] != '\0') {
            int traced = tracing_configure_flag(arg);
            if (traced < 0) {
                tracing_cleanup();
                return 1;
            }
            if (traced == 0) {
                fprintf(stderr, "nano: unknown option '%s' (see --help)\n", arg);
                tracing_cleanup();
                return 1;
            }
        } else {
            /* First non-option argument is the script */
            script_arg = i;
            break;
        }
    }

    if (script_arg >= argc) {
        fprintf(stderr, "nano: no script file specified\n");
        tracing_cleanup();
        return 1;
    }

    /* The script sees the same argv whether or not I consumed options:
     * argv[0] is nano, argv[1] the script, then its own arguments. */
    int script_argc = argc - script_arg + 1;
    char **script_argv = malloc(sizeof(char *) * (size_t)(script_argc + 1));
    if (!script_argv) {
        fprintf(stderr, "nano: out of memory\n");
        tracing_cleanup();
        return 1;
    }
    script_argv[0] = argv[0];
    for (int i = script_arg; i < argc; i++) script_argv[i - script_arg + 1] = argv[i];
    script_argv[script_argc] = NULL;
    g_argc = script_argc;
    g_argv = script_argv;

    int rc = interpret_file(argv[script_arg], do_proptest, &proptest_opts);
    fflush(stdout);
    tracing_cleanup();
    g_argc = argc;
    g_argv = argv;
    free(script_argv);
    return rc;
}
