#define _POSIX_C_SOURCE 200809L
/* I require exact retirement without using one C frame per array edge. */
#include "../src/nanolang.h"
#include "../src/runtime/gc.h"
#include <assert.h>
#include <string.h>
#include <time.h>
#include <sys/resource.h>

int g_argc;
char **g_argv;

static Value tracked(Environment *env, ValueType type, int length) {
    Value v = create_array(type, length, length);
    env_register_shadow_array(env, v.as.array_val);
    return v;
}

static void graph_controls(void) {
    for (int binding = 0; binding < 2; ++binding) {
        for (int shape = 0; shape < 3; ++shape) {
            Environment *env = create_environment(); assert(env);
            Value root;
            size_t expected;
            if (!shape) {
                root = tracked(env, VAL_ARRAY, 1);
                ((Value *)root.as.array_val->data)[0] = root;
                expected = 1;
            } else if (shape == 1) {
                Value child = tracked(env, VAL_INT, 0);
                Value left = tracked(env, VAL_ARRAY, 1);
                Value right = tracked(env, VAL_ARRAY, 1);
                ((Value *)left.as.array_val->data)[0] = child;
                ((Value *)right.as.array_val->data)[0] = child;
                root = tracked(env, VAL_ARRAY, 2);
                ((Value *)root.as.array_val->data)[0] = left;
                ((Value *)root.as.array_val->data)[1] = right;
                expected = 4;
            } else {
                root = tracked(env, VAL_STRUCT, 1);
                Value child = tracked(env, VAL_ARRAY, 1);
                ((Value *)child.as.array_val->data)[0] = root;
                char *names[] = {"cells"};
                Value row = create_struct("Row", names, &child, 1);
                ((StructValue **)root.as.array_val->data)[0] = row.as.struct_val;
                expected = 2;
            }
            if (binding) env_define_var(env, "retained", TYPE_ARRAY, false, root);
            size_t before = env_static_array_reclaim_count();
            env_clear_variables(env);
            assert(env_static_array_reclaim_count()-before == expected);
            assert(!env->shadow_arrays);
            free_environment(env);
            printf("{\"case\":\"array-graph\",\"binding\":%d,\"shape\":%d,\"reclaimed\":%zu}\n",
                   binding, shape, expected);
        }
    }
    gc_shutdown();
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "graph")) { graph_controls(); return 0; }
    assert(argc == 3);
    char *end = NULL;
    unsigned long depth = strtoul(argv[1], &end, 10);
    assert(end && !*end && depth > 0 && depth <= 300000);
    bool binding = !strcmp(argv[2], "binding");
    assert(binding || !strcmp(argv[2], "registry"));
    struct rlimit stack;
    assert(getrlimit(RLIMIT_STACK, &stack) == 0);
    struct timespec begin, built, retired;
    assert(clock_gettime(CLOCK_MONOTONIC, &begin) == 0);
    Environment *env = create_environment(); assert(env);
    Value value = create_array(VAL_INT, 1, 1);
    ((long long *)value.as.array_val->data)[0] = 7;
    env_register_shadow_array(env, value.as.array_val);
    for (unsigned long i = 0; i < depth; ++i) {
        Value parent = create_array(VAL_ARRAY, 1, 1);
        ((Value *)parent.as.array_val->data)[0] = value;
        env_register_shadow_array(env, parent.as.array_val);
        value = parent;
    }
    if (binding) env_define_var(env, "retained", TYPE_ARRAY, false, value);
    assert(clock_gettime(CLOCK_MONOTONIC, &built) == 0);
    size_t before = env_static_array_reclaim_count();
    env_clear_variables(env);
    assert(env_static_array_reclaim_count() - before == depth + 1);
    assert(!env->shadow_arrays);
    assert(clock_gettime(CLOCK_MONOTONIC, &retired) == 0);
    free_environment(env);
    gc_shutdown();
    double build_seconds = (double)(built.tv_sec-begin.tv_sec) +
        (double)(built.tv_nsec-begin.tv_nsec)/1e9;
    double retire_seconds = (double)(retired.tv_sec-built.tv_sec) +
        (double)(retired.tv_nsec-built.tv_nsec)/1e9;
    printf("{\"case\":\"array-depth\",\"mode\":\"%s\",\"depth\":%lu,"
           "\"reclaimed\":%lu,\"stack_soft_bytes\":%llu,"
           "\"build_seconds\":%.9f,\"retire_seconds\":%.9f}\n",
           argv[2], depth, depth+1, (unsigned long long)stack.rlim_cur,
           build_seconds, retire_seconds);
    return 0;
}
