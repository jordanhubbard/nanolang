#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static void *trace_malloc(size_t size);
static void trace_free(void *ptr);
#define malloc trace_malloc
#define free trace_free
#include GC_SOURCE
#undef malloc
#undef free
static bool trace_enabled;
static size_t next_id;
static struct { void *ptr; size_t id; } live[4096];
static void *trace_malloc(size_t size) {
    void *ptr = malloc(size);
    if (trace_enabled && ptr) {
        size_t i = 0; while (i < 4096 && live[i].ptr) ++i; assert(i < 4096);
        live[i].ptr = ptr; live[i].id = ++next_id;
        printf("A %zu %zu\n", live[i].id, size);
    }
    return ptr;
}
static void trace_free(void *ptr) {
    if (trace_enabled && ptr) {
        size_t i = 0; while (i < 4096 && live[i].ptr != ptr) ++i; assert(i < 4096);
        printf("F %zu\n", live[i].id); live[i].ptr = NULL;
    }
    free(ptr);
}
static void collisions(void) {
    gc_release(NULL); gc_release((void *)(uintptr_t)1);
    for (int trial = 0; trial < 3; ++trial) {
        void *owners[4096]; size_t count = 0, bucket = 0; bool found = false;
        gc_init();
        while (!found && count < 4096) {
            owners[count++] = gc_alloc(9, GC_TYPE_OPAQUE); assert(owners[count-1]);
            for (size_t i = 0; i < gc_state.hash_bucket_count; ++i) {
                GCHashEntry *e = gc_state.hash_table[i];
                if (e && e->next && e->next->next) { found = true; bucket = i; break; }
            }
        }
        assert(found);
        GCHashEntry *head = gc_state.hash_table[bucket], *middle = head->next, *tail = middle;
        while (tail->next) tail = tail->next;
        void *selected = trial == 0 ? head->ptr : trial == 1 ? middle->ptr : tail->ptr;
        gc_retain(selected); gc_release(selected);
        assert(gc_is_managed(selected) && gc_get_header(selected)->ref_count == 1);
        GCStats before = gc_get_stats(); size_t bytes = gc_get_header(selected)->size;
        gc_release(selected); assert(!gc_is_managed(selected));
        GCStats after = gc_get_stats();
        assert(after.num_objects + 1 == before.num_objects);
        assert(after.current_usage + bytes == before.current_usage);
        assert(after.total_freed == before.total_freed + bytes);
        for (size_t i = 0; i < count; ++i) if (owners[i] != selected) assert(gc_is_managed(owners[i]));
        gc_release(selected); /* I leave a stale, unmanaged address untouched. */
        gc_shutdown(); assert(gc_get_stats().num_objects == 0);
        gc_release(selected);
    }
    gc_init(); void *single = gc_alloc(1, GC_TYPE_OPAQUE); assert(single);
    size_t bucket = gc_hash_ptr(single); gc_release(single);
    assert(gc_state.hash_table[bucket] == NULL); gc_shutdown();
}
static size_t finalized;
static void *other_owner;
static void nested_finalizer(void *self) {
    assert(!gc_is_managed(self)); ++finalized;
    if (trace_enabled) puts("Z nested");
}
static void growing_finalizer(void *self) {
    assert(!gc_is_managed(self)); ++finalized;
    if (trace_enabled) puts("Z growing");
    void *created[512];
    for (size_t i = 0; i < 512; ++i) { created[i] = gc_alloc_string(i % 17); assert(created[i]); }
    gc_release(other_owner); other_owner = NULL;
    for (size_t i = 0; i < 512; ++i) gc_release(created[i]);
}
static void finalizer_growth(void) {
    gc_init(); finalized = 0;
    other_owner = gc_alloc_opaque(1, nested_finalizer); assert(other_owner);
    void *root = gc_alloc_opaque(1, growing_finalizer); assert(root);
    gc_release(root); assert(finalized == 2);
    assert(gc_get_stats().num_objects == 0 && gc_get_stats().current_usage == 0);
    gc_shutdown();
}
static uint32_t random_state = 0x19374a61u;
static uint32_t random_word(void) {
    random_state ^= random_state << 13; random_state ^= random_state >> 17;
    random_state ^= random_state << 5; return random_state;
}
static void state_model(void) {
    void *owners[128] = {0}; unsigned refs[128] = {0}; size_t sizes[128] = {0};
    gc_init();
    for (size_t step = 0; step < 10000; ++step) {
        size_t i = random_word() % 128;
        if (!owners[i]) {
            size_t n = random_word() % 71 + 1;
            owners[i] = gc_alloc(n, GC_TYPE_OPAQUE); assert(owners[i]);
            refs[i] = 1; sizes[i] = sizeof(GCHeader) + n;
        } else if ((random_word() & 1u) && refs[i] < 5) {
            gc_retain(owners[i]); ++refs[i];
        } else {
            gc_release(owners[i]); if (!--refs[i]) owners[i] = NULL;
        }
        size_t objects = 0, bytes = 0;
        for (size_t k = 0; k < 128; ++k) {
            assert(gc_is_managed(owners[k]) == (owners[k] != NULL));
            if (owners[k]) { ++objects; bytes += sizes[k]; assert(gc_get_header(owners[k])->ref_count == refs[k]); }
        }
        GCStats stats = gc_get_stats(); assert(stats.num_objects == objects && stats.current_usage == bytes);
        if (trace_enabled) printf("S %zu %zu %zu %zu\n", stats.num_objects, stats.current_usage, stats.total_allocated, stats.total_freed);
    }
    gc_shutdown(); GCStats stats = gc_get_stats();
    assert(!stats.num_objects && !stats.current_usage && stats.total_allocated == stats.total_freed);
    if (trace_enabled) printf("E %zu %zu\n", stats.total_allocated, stats.total_freed);
}
int main(int argc, char **argv) {
    (void)argv;
    if (argc == 1) collisions();
    trace_enabled = argc > 1;
    state_model(); finalizer_growth();
    for (size_t i = 0; i < 4096; ++i) assert(live[i].ptr == NULL);
    puts("I preserve collision removal, retained owners, exact GC allocation/free traces and recursive finalizer growth.");
    return 0;
}
