#include "../src/nanolang.h"
#include <assert.h>
#include <signal.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
static size_t storage_fail_size;
static void *storage_test_malloc(size_t size);
#define malloc storage_test_malloc
#include "../src/env.c"
#undef malloc
static void *storage_test_malloc(size_t size) {
    if (storage_fail_size && size == storage_fail_size) return NULL;
    return malloc(size);
}
int g_argc = 0;
char **g_argv = NULL;
static size_t chunks(Environment *env) {
    size_t n = 0;
    for (JournalResourceChunk *c = env->value_journal->resource_chunks; c; c = c->next) ++n;
    return n;
}
static void repeat_discard(bool spill) {
    Environment *env = create_environment();
    char *names[] = {"value"}; Value seven = create_int(7);
    size_t warmed = 0;
    for (int i = 0; i < 20000; ++i) {
        Value value = env_create_owned_struct(env, "Transient", names, &seven, 1);
        JournalValue *entry = journal_find(env, value);
        assert(entry && entry->resources_pooled);
        if (spill) {
            for (int k = 0; k < 20; ++k) {
                Value text = create_string("I retain replacement history.");
                env_journal_store_field(env, value, 0, text, true);
                value.as.struct_val->field_values[0] = text;
            }
            assert(!entry->resources_pooled);
        }
        assert(env_journal_discard_fresh(env, value));
        if (i == 99) warmed = chunks(env);
        if (i >= 100) assert(chunks(env) == warmed);
    }
    free_environment(env);
}
static void share_clear(bool origin_first) {
    Environment *a = create_environment(), *b = create_environment();
    char *names[] = {"value"}; Value seven = create_int(7);
    Value value = env_create_owned_struct(a, "Shared", names, &seven, 1);
    JournalValue *entry = journal_find(a, value);
    assert(entry->resources_pooled);
    JournalResource *pooled = entry->resources;
    env_share_value_graph(a, b, value);
    entry = journal_find(b, value);
    assert(entry && entry == journal_find(a, value));
    assert(!entry->resources_pooled && entry->resources != pooled);
    for (int i = 0; i < 1000; ++i) {
        Value scratch = env_create_owned_struct(a, "Overwrite", names, &seven, 1);
        assert(env_journal_discard_fresh(a, scratch));
    }
    free_environment(origin_first ? a : b);
    assert(value.as.struct_val->field_values[0].as.int_val == 7);
    Environment *remaining = origin_first ? b : a;
    Value text = create_string("I survive either clear order.");
    env_journal_store_field(remaining, value, 0, text, true);
    value.as.struct_val->field_values[0] = text;
    assert(strcmp(value.as.struct_val->field_values[0].as.string_val, "I survive either clear order.") == 0);
    free_environment(remaining);
}
/* I keep distinct keys live across growth, then reconstruct a retired key
 * exactly at each relocation/rehash threshold without relying on malloc reuse. */
static void registration_growth(bool reconstruct) {
    Environment *env = create_environment();
    Value keys[80];
    for (size_t i = 0; i < 80; ++i) {
        StructValue *body = calloc(1, sizeof *body); assert(body);
        keys[i] = (Value){.type = VAL_STRUCT, .as.struct_val = body};
        if (reconstruct && (i == 16 || i == 32 || i == 64)) {
            struct EnvValueJournal *journal = env->value_journal;
            size_t count = journal->count, capacity = journal->capacity;
            size_t slots = journal->slot_count;
            JournalValue *retired = journal_find_handle(env, keys[0]);
            size_t index = (size_t)(retired - journal->values);
            journal_retire_entry(env, retired);
            JournalValue *again = journal_new_handle(env, keys[0]);
            assert((size_t)(again - journal->values) == index);
            assert(journal->count == count);
            assert(journal->capacity > capacity && journal->slot_count > slots);
            again->owned = true; again->generation = 1;
        }
        JournalValue *entry = journal_new_handle(env, keys[i]);
        entry->owned = true; entry->generation = i + 1;
        for (size_t k = 0; k <= i; ++k) {
            JournalValue *found = journal_find_handle(env, keys[k]);
            assert(found && found->owned && found->generation == k + 1);
        }
    }
    /* These low-level handles track metadata only; I own the test keys here. */
    free_environment(env);
    for (size_t i = 0; i < 80; ++i) free(keys[i].as.struct_val);
}
/* I fail only a selected essential metadata allocation in an isolated child. */
static void allocation_refusal(int route) {
    int pipefd[2]; assert(pipe(pipefd) == 0);
    pid_t child = fork(); assert(child >= 0);
    if (child == 0) {
        close(pipefd[0]); assert(dup2(pipefd[1], STDERR_FILENO) >= 0); close(pipefd[1]);
        struct rlimit no_core = {0, 0}; assert(setrlimit(RLIMIT_CORE, &no_core) == 0);
        Environment *a = create_environment(), *b = create_environment();
        char *names[] = {"value"}; Value seven = create_int(7);
        if (route == 0) {
            storage_fail_size = sizeof(JournalResourceChunk);
            (void)env_create_owned_struct(a, "Fault", names, &seven, 1);
        } else {
            Value value = env_create_owned_struct(a, "Fault", names, &seven, 1);
            JournalValue *entry = journal_find(a, value);
            assert(entry && entry->resources_pooled);
            if (route == 1) {
                Value text = create_string("spill");
                storage_fail_size = entry->capacity * 2 * sizeof(JournalResource);
                env_journal_store_field(a, value, 0, text, true);
            } else {
                storage_fail_size = route == 2 ? sizeof(JournalValue) : entry->count * sizeof(JournalResource);
                env_share_value_graph(a, b, value);
            }
        }
        _exit(91);
    }
    close(pipefd[1]); int status; assert(waitpid(child, &status, 0) == child);
    char message[512]; ssize_t size = read(pipefd[0], message, sizeof message - 1);
    assert(size > 0); message[size] = '\0'; char extra;
    assert(read(pipefd[0], &extra, 1) == 0); close(pipefd[0]);
    assert(WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT);
    assert(strcmp(message, "I cannot track my runtime value allocations.\n") == 0);
}
int main(void) {
    gc_init();
    GCStats baseline = gc_get_stats();
    for (int route = 0; route < 4; ++route) allocation_refusal(route);
    registration_growth(false);
    registration_growth(true);
    repeat_discard(false);
    assert(gc_get_stats().num_objects == baseline.num_objects);
    repeat_discard(true);
    assert(gc_get_stats().num_objects == baseline.num_objects);
    share_clear(false);
    assert(gc_get_stats().num_objects == baseline.num_objects);
    share_clear(true);
    GCStats after = gc_get_stats();
    assert(after.num_objects == baseline.num_objects && after.current_usage == baseline.current_usage);
    printf("I reuse retired metadata, preserve spill history and survive both shared clear orders; JournalValue=%zu bytes.\n", sizeof(JournalValue));
    puts("I preserve live keys and retired generations across relocation and rehash.");
    puts("I refuse chunk, spill and shared-metadata allocation failures.");
    gc_shutdown();
    return 0;
}
