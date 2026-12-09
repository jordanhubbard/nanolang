/* I retain immediate callback releases without following retired owners. */
#define main original_gc_allocation_main
#include "test_gc_allocation_failure.c"
#undef main

static void *owners[4];
static int mode, owner_count, calls, order[4], seen[4];
static bool explicit_release[4];

static void release_from_shutdown(void *owner) {
    int id = *(int *)owner;
    CHECK(id >= 0 && id < owner_count && owners[id] == owner);
    CHECK(calls < 4 && !seen[id]);
    seen[id] = 1;
    order[calls++] = id;
    bool visible = !explicit_release[id];
    CHECK(gc_is_managed(owner) == visible);
    GCStats before = gc_get_stats();
    size_t count = live_count, bytes = live_bytes, allocations = attempts;
    gc_release(owner);
    CHECK(gc_is_managed(owner) == visible && *(int *)owner == id);
    same_stats(before, gc_get_stats());
    CHECK(live_count == count && live_bytes == bytes);
    CHECK(gc_alloc_string(7) == NULL && attempts == allocations);
    int foreign = 17;
    gc_release(&foreign);
    gc_release((char *)owner + 1);
    CHECK(foreign == 17);
    if (id == owner_count - 1) {
        int target = mode == 3 ? 0 : 1;
        CHECK(gc_is_managed(owners[target]));
        if (mode == 0) {
            gc_retain(owners[target]);
            gc_release(owners[target]);
            CHECK(gc_is_managed(owners[target]) && !seen[target]);
        }
        gc_release(owners[target]);
        CHECK(!gc_is_managed(owners[target]));
        if (mode != 3) CHECK(seen[target] == 1);
        gc_release(owners[target]);
        CHECK(gc_is_managed(owner) && *(int *)owner == id);
        if (mode == 0 || mode == 1) CHECK(gc_is_managed(owners[0]));
        if (mode == 1) CHECK(gc_is_managed(owners[2]));
    } else if (mode == 2 && id == 1) {
        CHECK(gc_is_managed(owners[0]));
        gc_release(owners[0]);
        CHECK(!gc_is_managed(owners[0]) && seen[0] == 1);
        CHECK(gc_is_managed(owners[2]));
    }
}

static void shutdown_case(int which) {
    mode = which;
    owner_count = mode == 1 ? 4 : mode == 3 ? 2 : 3;
    calls = 0;
    memset(owners, 0, sizeof owners);
    memset(seen, 0, sizeof seen);
    memset(explicit_release, 0, sizeof explicit_release);
    if (mode != 3) explicit_release[1] = true;
    if (mode == 2) explicit_release[0] = true;
    CHECK(live_count == 0 && live_bytes == 0);
    for (int i = 0; i < owner_count; ++i) {
        if (mode == 3 && i == 0) owners[i] = gc_alloc_string(7);
        else {
            owners[i] = gc_alloc_opaque(sizeof(int), release_from_shutdown);
            CHECK(owners[i]);
            *(int *)owners[i] = i;
        }
        CHECK(owners[i]);
    }
    CHECK(live_count == (size_t)owner_count * 2);
    gc_shutdown();
    static const int expected[4][4] = {{2,1,0,0},{3,1,2,0},{2,1,0,0},{1,0,0,0}};
    CHECK(calls == (mode == 3 ? 1 : owner_count));
    for (int i = 0; i < calls; ++i) CHECK(order[i] == expected[mode][i]);
    for (int i = 0; i < owner_count; ++i) CHECK(!gc_is_managed(owners[i]));
    CHECK(live_count == 0 && live_bytes == 0);
    GCStats stopped = gc_get_stats();
    CHECK(stopped.current_usage == 0 && stopped.num_objects == 0);
    CHECK(stopped.total_allocated == stopped.total_freed);
    gc_shutdown();
    same_stats(stopped, gc_get_stats());
    printf("I passed shutdown release case %d with %d exact finalizers.\n", mode, calls);
}

static char *spawned;
static int normal_calls;
static void release_normally(void *owner) {
    CHECK(!gc_is_managed(owner));
    ++normal_calls;
    spawned = gc_alloc_string(7);
    CHECK(spawned && gc_is_managed(spawned));
    memcpy(spawned, "normal", 7);
}

int main(void) {
    for (int i = 0; i < 4; ++i) shutdown_case(i);
    void *normal = gc_alloc_opaque(1, release_normally);
    CHECK(normal);
    gc_release(normal);
    CHECK(normal_calls == 1 && !strcmp(spawned, "normal"));
    CHECK(gc_is_managed(spawned) && live_count == 2);
    gc_release(spawned);
    gc_shutdown();
    CHECK(live_count == 0 && live_bytes == 0);
    CHECK(gc_get_stats().total_allocated == gc_get_stats().total_freed);
    puts("I preserve ordinary finalizer allocations after shutdown reinitialization.");
    return 0;
}
