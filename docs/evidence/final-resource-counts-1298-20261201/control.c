#include "source/src/nanolang.h"
#include <assert.h>
#include <errno.h>
#include <signal.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
static void counter_control_free(void *pointer);
#define free counter_control_free
#include "source/src/env.c"
#undef free
int g_argc = 0;
char **g_argv = NULL;
static bool record_frees;
static uintptr_t freed_addresses[16];
static size_t freed_count;
static void counter_control_free(void *pointer) {
    if (record_frees && pointer) {
        assert(freed_count < 16);
        freed_addresses[freed_count++] = (uintptr_t)pointer;
    }
    free(pointer);
}
static void metadata_only(void) {
    memset(&observer_counts, 0, sizeof observer_counts);
    JournalResource resources[] = {
        {(void *)(uintptr_t)1, -1, JOURNAL_FREE, JOURNAL_BODY, true},
        {(void *)(uintptr_t)3, 7, JOURNAL_STRING, JOURNAL_TEXT, false}
    };
    JournalValue entry = {.value = {.type = VAL_STRUCT, .as.struct_val = (void *)(uintptr_t)5},
        .owned = true, .resources_pooled = true, .resources = resources, .count = 2,
        .record_children = (void *)(uintptr_t)7, .child_count = 7};
    observer_count_entry(&entry);
    assert(observer_counts.retire_calls == 1 && observer_counts.owned_entries == 1);
    assert(observer_counts.pooled_entries == 1 && observer_counts.resource_items == 2);
    assert(observer_counts.child_items == 7 && observer_counts.owned[0] == 1);
    assert(observer_counts.unowned[11] == 1 && observer_counts.string_calls == 0);
}
static void retire_order(bool observed) {
    memset(&observer_counts, 0, sizeof observer_counts);
    void *a = malloc(8), *b = malloc(16), *c = malloc(24), *borrowed = malloc(8);
    assert(a && b && c && borrowed);
    memset(borrowed, 0x55, 8);
    JournalResource *resources = malloc(4 * sizeof *resources); assert(resources);
    resources[0] = (JournalResource){a, -1, JOURNAL_FREE, JOURNAL_BODY, true};
    resources[1] = (JournalResource){borrowed, 0, JOURNAL_FREE, JOURNAL_TEXT, false};
    resources[2] = (JournalResource){b, 0, JOURNAL_FREE, JOURNAL_NAME, true};
    resources[3] = (JournalResource){c, 1, JOURNAL_FREE, JOURNAL_SIG, true};
    uintptr_t expected[] = {(uintptr_t)a, (uintptr_t)b, (uintptr_t)c, (uintptr_t)resources};
    JournalValue entry = {.owned = true, .resources = resources, .count = 4, .capacity = 4};
    size_t reclaimed = s_journal_reclaimed;
    freed_count = 0; record_frees = true;
    if (observed) observer_counted_retire_entry(NULL, &entry);
    else journal_retire_entry(NULL, &entry);
    record_frees = false;
    assert(freed_count == 4 && memcmp(freed_addresses, expected, sizeof expected) == 0);
    assert(s_journal_reclaimed == reclaimed + 1);
    assert(!entry.owned && !entry.resources && !entry.count && !entry.capacity);
    for (size_t i = 0; i < 8; ++i) assert(((unsigned char *)borrowed)[i] == 0x55);
    if (observed) {
        size_t owned = 0, unowned = 0;
        for (size_t i = 0; i < 32; ++i) { owned += observer_counts.owned[i]; unowned += observer_counts.unowned[i]; }
        assert(observer_counts.retire_calls == 1 && observer_counts.resource_items == 4);
        assert(owned == 3 && unowned == 1 && observer_counts.string_calls == 0);
    }
    free(borrowed);
}
static void pooled_and_shared(bool share, bool reverse) {
    Environment *a = create_environment(), *b = share ? create_environment() : NULL;
    char *names[] = {"value"}; Value seven = create_int(7);
    Value value = env_create_owned_struct(a, "Counted", names, &seven, 1);
    JournalValue *entry = journal_find(a, value);
    assert(entry && entry->resources_pooled && entry->count == 3);
    if (share) {
        env_share_value_graph(a, b, value);
        env_cleanup_observe_final(reverse ? b : a);
        assert(observer_counts.retire_calls == 0 && observer_counts.resource_items == 0);
        assert(value.as.struct_val->field_values[0].as.int_val == 7);
        env_cleanup_observe_final(reverse ? a : b);
    } else env_cleanup_observe_final(a);
    assert(observer_counts.retire_calls == 1 && observer_counts.resource_items == 3);
    assert(observer_counts.owned[0] == 3 && observer_counts.string_calls == 0);
    assert(observer_counts.pooled_entries == (share ? 0u : 1u));
    free_environment(a); if (b) free_environment(b);
}
static void string_retire_boundary(void) {
    GCStats baseline = gc_get_stats();
    char *managed = gc_alloc_string(3); assert(managed);
    JournalResource *resources = malloc(sizeof *resources); assert(resources);
    *resources = (JournalResource){managed, 0, JOURNAL_STRING, JOURNAL_TEXT, false};
    JournalValue entry = {.owned = true, .resources = resources, .count = 1, .capacity = 1};
    memset(&observer_counts, 0, sizeof observer_counts);
    observer_counted_retire_entry(NULL, &entry);
    assert(observer_counts.string_calls == 0 && observer_counts.unowned[11] == 1);
    assert(gc_is_managed(managed) && gc_get_header(managed)->ref_count == 1);
    resources = malloc(sizeof *resources); assert(resources);
    *resources = (JournalResource){managed, 0, JOURNAL_STRING, JOURNAL_TEXT, true};
    entry = (JournalValue){.owned = true, .resources = resources, .count = 1, .capacity = 1};
    memset(&observer_counts, 0, sizeof observer_counts);
    observer_counted_retire_entry(NULL, &entry);
    assert(observer_counts.string_calls == 1 && observer_counts.managed_hits == 1);
    assert(observer_counts.ref_one == 1 && observer_counts.owned[11] == 1);
    assert(gc_get_stats().num_objects == baseline.num_objects);
    assert(gc_get_stats().current_usage == baseline.current_usage);
}
static void gc_boundaries(void) {
    char *stale = gc_alloc_string(4); assert(stale);
    uintptr_t stale_address = (uintptr_t)stale;
    gc_release(stale);
    GCStats baseline = gc_get_stats();
    memset(&observer_counts, 0, sizeof observer_counts);
    observer_counts.cleanup_start = baseline;
    void *unmanaged = malloc(8); assert(unmanaged);
    char stack_value[] = "caller";
    observer_counted_gc_release(NULL);
    observer_counted_gc_release(unmanaged);
    observer_counted_gc_release((void *)stale_address);
    observer_counted_gc_release(stack_value);
    observer_counted_gc_release((void *)(uintptr_t)1);
    free(unmanaged);
    char *managed = gc_alloc_string(3); assert(managed);
    size_t managed_bytes = gc_get_header(managed)->size;
    gc_retain(managed);
    observer_counts.journal_start = gc_get_stats();
    assert(gc_get_header(managed)->ref_count == 2);
    observer_counted_gc_release(managed);
    assert(gc_is_managed(managed) && gc_get_header(managed)->ref_count == 1);
    observer_counted_gc_release(managed);
    observer_counts.journal_end = gc_get_stats();
    assert(observer_counts.string_calls == 7 && observer_counts.managed_hits == 2);
    assert(observer_counts.unmanaged_misses == 5 && observer_counts.null_calls == 1);
    assert(observer_counts.ref_one == 1 && observer_counts.ref_many == 1 && !observer_counts.ref_zero);
    assert(observer_counts.journal_end.num_objects == baseline.num_objects);
    assert(observer_counts.journal_end.current_usage == baseline.current_usage);
    assert(observer_counts.journal_end.total_freed - baseline.total_freed == managed_bytes);
    errno = EDOM; observer_counts_report(); assert(errno == EDOM);
}
static void refusal(bool overflow) {
    int fds[2]; assert(pipe(fds) == 0);
    pid_t pid = fork(); assert(pid >= 0);
    if (pid == 0) {
        close(fds[0]); assert(dup2(fds[1], STDERR_FILENO) >= 0); close(fds[1]);
        struct rlimit no_core = {0, 0}; assert(setrlimit(RLIMIT_CORE, &no_core) == 0);
        memset(&observer_counts, 0, sizeof observer_counts);
        JournalResource bad = {(void *)(uintptr_t)1, -1, (JournalRelease)99, JOURNAL_BODY, true};
        JournalValue entry = {0};
        if (overflow) observer_counts.retire_calls = SIZE_MAX;
        else { entry.resources = &bad; entry.count = 1; }
        observer_count_entry(&entry);
        _exit(91);
    }
    close(fds[1]); int status; assert(waitpid(pid, &status, 0) == pid);
    char message[256]; ssize_t n = read(fds[0], message, sizeof message - 1); assert(n > 0);
    message[n] = '\0'; char extra; assert(read(fds[0], &extra, 1) == 0); close(fds[0]);
    assert(WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT);
    assert(strcmp(message, "I cannot trust my diagnostic resource counters.\n") == 0);
}
int main(void) {
    gc_init();
    metadata_only();
    retire_order(false); retire_order(true);
    pooled_and_shared(false, false);
    pooled_and_shared(true, false);
    pooled_and_shared(true, true);
    string_retire_boundary();
    gc_boundaries();
    refusal(true); refusal(false);
    gc_shutdown();
    puts("I count metadata without following invalid pointees.");
    puts("I preserve exact ordinary/observed free order and the caller's borrowed storage.");
    puts("I count null, unmanaged, stale and managed GC boundaries and preserve errno.");
    puts("I refuse overflowing counters and invalid resource tags.");
    return 0;
}
