/* I count real allocations across callback refusal and shutdown reentry. */
#define main original_gc_allocation_main
#include "test_gc_allocation_failure.c"
#undef main

static void *shutdown_owners[3];

static void refuse_shutdown_allocation(void *owner) {
    CHECK(finalizer_count < 3);
    size_t index = 2 - finalizer_count;
    CHECK(owner == shutdown_owners[index]);
    CHECK(*(int *)owner == (int)index);
    ++finalizer_count;
    for (size_t i = 0; i < 3; ++i)
        CHECK(gc_is_managed(shutdown_owners[i]) == (i <= index));
    GCStats before = gc_get_stats();
    size_t count = live_count, bytes = live_bytes, calls = attempts;
    CHECK(gc_alloc(0, GC_TYPE_OPAQUE) == NULL);
    CHECK(gc_alloc_string(7) == NULL);
    CHECK(gc_alloc_opaque(sizeof(int), observe_finalizer) == NULL);
    same_stats(before, gc_get_stats());
    CHECK(live_count == count && live_bytes == bytes && attempts == calls);
    gc_init();
    gc_shutdown();
    same_stats(before, gc_get_stats());
    CHECK(gc_is_managed(owner));
}

int main(void) {
    gc_init();
    for (size_t i = 0; i < 3; ++i) {
        shutdown_owners[i] = gc_alloc_opaque(sizeof(int), refuse_shutdown_allocation);
        CHECK(shutdown_owners[i]);
        *(int *)shutdown_owners[i] = (int)i;
    }
    CHECK(live_count == 6);
    gc_shutdown();
    CHECK(finalizer_count == 3);
    CHECK(live_count == 0 && live_bytes == 0);
    for (size_t i = 0; i < 3; ++i) CHECK(!gc_is_managed(shutdown_owners[i]));
    GCStats stopped = gc_get_stats();
    CHECK(stopped.current_usage == 0 && stopped.num_objects == 0);
    CHECK(stopped.total_allocated == stopped.total_freed);
    gc_shutdown();
    same_stats(stopped, gc_get_stats());
    gc_init();
    char *fresh = gc_alloc_string(7);
    CHECK(fresh && fresh[7] == '\0' && gc_is_managed(fresh));
    gc_release(fresh);
    gc_shutdown();
    CHECK(finalizer_count == 3);
    CHECK(live_count == 0 && live_bytes == 0);
    CHECK(gc_get_stats().total_allocated == gc_get_stats().total_freed);
    puts("I refuse callback allocations during shutdown, preserve visibility and order, and permit reinitialization.");
    return 0;
}
