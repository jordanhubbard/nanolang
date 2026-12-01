/* I retire each shared child once and preserve exported caller storage. */
#include "../src/nanolang.h"
#include "../src/runtime/gc.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int g_argc;
char **g_argv;

int main(int argc, char **argv) {
    assert(argc == 2);
    bool binding = !strcmp(argv[1], "binding");
    bool exported = !strcmp(argv[1], "export");
    assert(binding || exported || !strcmp(argv[1], "registry"));
    const int width = 100000;
    Environment *env = create_environment();
    assert(env);
    Value root = create_array(VAL_ARRAY, width, width);
    env_register_shadow_array(env, root.as.array_val);
    Value *items = root.as.array_val->data;
    assert(items);
    for (int i = 0; i < width; i += 2) {
        Value child = create_array(VAL_INT, 1, 1);
        ((long long *)child.as.array_val->data)[0] = i;
        env_register_shadow_array(env, child.as.array_val);
        items[i] = items[i + 1] = child;
    }
    if (binding) env_define_var(env, "retained", TYPE_ARRAY, false, root);
    if (exported) env_export_shadow_value(env, root);
    size_t before = env_static_array_reclaim_count();
    env_clear_variables(env);
    size_t reclaimed = env_static_array_reclaim_count() - before;
    assert(!env->shadow_arrays);
    assert(reclaimed == (exported ? 0 : (size_t)width / 2 + 1));
    if (exported) {
        assert(root.as.array_val->length == width);
        for (int i = 0; i < width; i += 2) {
            assert(items[i].type == VAL_ARRAY && items[i + 1].type == VAL_ARRAY);
            assert(items[i].as.array_val == items[i + 1].as.array_val);
            Array *child = items[i].as.array_val;
            assert(child->length == 1 && ((long long *)child->data)[0] == i);
            free(child->data);
            free(child);
        }
        free(root.as.array_val->data);
        free(root.as.array_val);
    }
    free_environment(env);
    assert(env_static_array_reclaim_count() - before == reclaimed);
    gc_shutdown();
    printf("{\"case\":\"array-width\",\"mode\":\"%s\",\"edges\":%d,"
           "\"distinct_arrays\":%d,\"reclaimed\":%zu}\n",
           argv[1], width, width / 2 + 1, reclaimed);
    return 0;
}
