#define _POSIX_C_SOURCE 200809L
/* I require metadata exhaustion to fail explicitly before returning success. */
#include "../src/nanolang.h"
#include "../src/runtime/gc.h"
#include <assert.h>
#include <errno.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

int g_argc;
char **g_argv;
static long calloc_budget = -1, realloc_budget = -1;

static bool allowed(long *budget, const char *kind, size_t count, size_t width) {
    if (*budget < 0) return true;
    if (*budget) { --*budget; return true; }
    static const char marker[] = "I inject one metadata allocation refusal.\n";
    assert(write(STDERR_FILENO, marker, sizeof marker-1) == (ssize_t)(sizeof marker-1));
    fprintf(stderr, "{\"allocation\":\"%s\",\"count\":%zu,\"width\":%zu}\n", kind, count, width);
    return false;
}

void *nano_shadow_test_calloc(size_t count, size_t width) {
    return allowed(&calloc_budget, "calloc", count, width) ? calloc(count, width) : NULL;
}
void *nano_shadow_test_realloc(void *pointer, size_t bytes) {
    return allowed(&realloc_budget, "realloc", 1, bytes) ? realloc(pointer, bytes) : NULL;
}

static Value registered(Environment *env, bool wide) {
    Value root = create_array(wide ? VAL_ARRAY : VAL_INT, wide ? 32 : 1, wide ? 32 : 1);
    env_register_shadow_array(env, root.as.array_val);
    if (wide) for (int i = 0; i < 32; ++i) {
        Value child = create_array(VAL_INT, 0, 0);
        env_register_shadow_array(env, child.as.array_val);
        ((Value *)root.as.array_val->data)[i] = child;
    }
    return root;
}

static void fail_metadata(int mode) {
    Environment *env = create_environment(); assert(env);
    Value root;
    if (mode < 2) {
        root = create_array(VAL_INT, 0, 0);
        calloc_budget = mode;
        env_register_shadow_array(env, root.as.array_val);
    } else if (mode == 6) {
        for (int i = 0; i < 16; ++i) (void)registered(env, false);
        root = create_array(VAL_INT, 0, 0);
        calloc_budget = 0;
        env_register_shadow_array(env, root.as.array_val);
    } else {
        root = registered(env, mode >= 7);
        switch (mode) {
            case 2: realloc_budget = 0; env_clear_variables(env); break;
            case 3: calloc_budget = 0; env_clear_variables(env); break;
            case 4: realloc_budget = 0; env_export_shadow_value(env, root); break;
            case 5: calloc_budget = 0; env_export_shadow_value(env, root); break;
            case 7: realloc_budget = 1; env_export_shadow_value(env, root); break;
            case 8: realloc_budget = 1; env_clear_variables(env); break;
            case 9: calloc_budget = 1; env_clear_variables(env); break;
            case 10: calloc_budget = 1; env_export_shadow_value(env, root); break;
            default: assert(!"I require a known refusal stage.");
        }
    }
    _exit(0); /* I fail the parent assertion if the product returns success. */
}

int main(void) {
    assert(setvbuf(stdout, NULL, _IONBF, 0) == 0);
    alarm(10);
    for (int mode = 0; mode < 11; ++mode) {
        int channel[2]; assert(pipe(channel) == 0);
        pid_t child = fork(); assert(child >= 0);
        if (!child) {
            close(channel[0]);
            assert(dup2(channel[1], STDERR_FILENO) >= 0);
            close(channel[1]);
            fail_metadata(mode);
        }
        close(channel[1]);
        char output[4096], chunk[512]; size_t used = 0; bool overflow = false;
        ssize_t count;
        while ((count = read(channel[0], chunk, sizeof chunk)) != 0) {
            if (count < 0 && errno == EINTR) continue;
            assert(count > 0);
            if (used+(size_t)count < sizeof output) {
                memcpy(output+used, chunk, (size_t)count); used += (size_t)count;
            } else overflow = true;
        }
        close(channel[0]); output[used] = 0;
        int status; pid_t waited;
        do { waited = waitpid(child, &status, 0); } while (waited < 0 && errno == EINTR);
        assert(waited == child && WIFEXITED(status) && WEXITSTATUS(status) == 1);
        assert(!overflow && strstr(output, "I inject one metadata allocation refusal."));
        assert(strstr(output, "I could not track array reclamation."));
        assert(!strstr(output, "Sanitizer") && !strstr(output, "runtime error:"));
        struct Entry { Array *array; bool owned; };
        struct Owner { struct Entry *arrays; size_t count, capacity, owned_count; };
        size_t counts[] = {1,32,1,32,1,32,64,1,1,64,64};
        size_t widths[] = {sizeof(struct Owner),sizeof(struct Entry),16*sizeof(Array *),
            sizeof(void *),16*sizeof(Value),sizeof(void *),sizeof(struct Entry),
            32*sizeof(Value),32*sizeof(Array *),sizeof(void *),sizeof(void *)};
        const char *kind = mode==2 || mode==4 || mode==7 || mode==8 ? "realloc" : "calloc";
        char expected[160];
        int n = snprintf(expected, sizeof expected,
            "{\"allocation\":\"%s\",\"count\":%zu,\"width\":%zu}\n",
            kind, counts[mode], widths[mode]);
        assert(n > 0 && (size_t)n < sizeof expected && strstr(output, expected));
        fputs(output, stdout);
        printf("{\"case\":\"metadata-refusal\",\"stage\":%d,\"exit\":1}\n", mode);
    }
    Environment *env = create_environment(); assert(env);
    (void)registered(env, true);
    size_t before = env_static_array_reclaim_count();
    env_clear_variables(env);
    assert(env_static_array_reclaim_count()-before == 33);
    free_environment(env); gc_shutdown();
    alarm(0);
    puts("I recover in my parent after all eleven isolated metadata refusals.");
    return 0;
}
