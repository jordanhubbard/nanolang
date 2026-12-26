/* #1365: shutdown release/reentry boundary.
 *
 * A shutdown finalizer may gc_release another live owner, which frees it
 * immediately. Before #1365, gc_shutdown kept a saved next pointer across the
 * finalizer and then read the freed header (ASan heap-use-after-free).
 *
 * I include gc.c directly so I can count its actual malloc/free calls (owner
 * headers and registry entries) and prove that every allocation is returned.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static size_t live_allocs;
static size_t alloc_calls;

static void *counting_malloc(size_t n) {
    void *p = malloc(n);
    if (p) { ++live_allocs; ++alloc_calls; }
    return p;
}

static void counting_free(void *p) {
    if (p) --live_allocs;
    free(p);
}

#define malloc counting_malloc
#define free counting_free
#include "../src/runtime/gc.c"
#undef malloc
#undef free

#define CHECK(cond) do { if (!(cond)) { \
    fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
    exit(1); } } while (0)

enum { MAX_OWNERS = 5 };

static void *owners[MAX_OWNERS];
static int owner_count;
static int mode;
static int calls;
static int order[MAX_OWNERS * 2];
static int finalized[MAX_OWNERS];
static int inner_shutdowns;

static int owner_id(void *owner) {
    for (int i = 0; i < owner_count; ++i)
        if (owners[i] == owner) return i;
    return -1;
}

static void same_stats(GCStats a, GCStats b) {
    CHECK(a.total_allocated == b.total_allocated);
    CHECK(a.total_freed == b.total_freed);
    CHECK(a.current_usage == b.current_usage);
    CHECK(a.num_objects == b.num_objects);
}

/* Finalizer used by every opaque owner. Behaviour depends on the case. */
static void on_finalize(void *owner) {
    int id = owner_id(owner);
    CHECK(id >= 0);
    CHECK(*(int *)owner == id);
    CHECK(finalized[id] == 0);              /* never finalized twice */
    finalized[id] = 1;
    order[calls++] = id;

    if (owner != gc_state.shutdown_owner) {
        /* Released via gc_release (possibly from another shutdown callback):
         * already unregistered before its finalizer runs. */
        CHECK(!gc_is_managed(owner));
        if (mode == 2 && id == 1) {
            /* Cascade: a callback-released owner releases a further owner. */
            CHECK(gc_is_managed(owners[0]));
            gc_release(owners[0]);
            CHECK(!gc_is_managed(owners[0]) && finalized[0] == 1);
        }
        return;
    }

    /* Shutdown finalizer: I am still visible while my callback runs. */
    CHECK(gc_is_managed(owner));

    /* Own release is ignored; shutdown reclaims me after I return. */
    GCStats before = gc_get_stats();
    size_t allocs = live_allocs, attempts = alloc_calls;
    gc_release(owner);
    CHECK(gc_is_managed(owner) && *(int *)owner == id);
    same_stats(before, gc_get_stats());

    /* Foreign and interior pointers are not owners. */
    int foreign = 17;
    gc_release(&foreign);
    gc_release((char *)owner + 1);
    CHECK(foreign == 17);

    /* #1364: allocation is refused without touching the allocator. */
    CHECK(gc_alloc(0, GC_TYPE_OPAQUE) == NULL);
    CHECK(gc_alloc_string(7) == NULL);
    CHECK(gc_alloc_opaque(sizeof(int), on_finalize) == NULL);
    CHECK(alloc_calls == attempts && live_allocs == allocs);
    same_stats(before, gc_get_stats());

    /* Recursive shutdown is a no-op. */
    gc_shutdown();
    ++inner_shutdowns;
    CHECK(gc_state.initialized && gc_is_managed(owner));
    same_stats(before, gc_get_stats());

    /* Owners finalized earlier in shutdown are retired: not managed, and
     * releasing them again is a harmless no-op. */
    for (int i = 0; i < owner_count; ++i) {
        if (i != id && finalized[i]) {
            CHECK(!gc_is_managed(owners[i]));
            gc_release(owners[i]);
        }
    }

    /* The first shutdown finalizer releases a later owner. */
    if (calls != 1) return;
    int target = (mode == 3) ? 0 : 1;
    CHECK(gc_is_managed(owners[target]));
    size_t live_before = live_allocs;
    gc_release(owners[target]);
    if (mode == 4) {
        /* The target holds an extra reference: only the count drops. */
        CHECK(gc_is_managed(owners[target]) && finalized[target] == 0);
        CHECK(live_allocs == live_before);
        return;
    }
    /* Freed immediately: header plus registry entry returned. */
    CHECK(!gc_is_managed(owners[target]));
    CHECK(live_allocs == live_before - (mode == 2 ? 4 : 2));
    if (mode != 3) CHECK(finalized[target] == 1);
    gc_release(owners[target]);           /* retired: no-op */
    CHECK(gc_is_managed(owner));
    for (int i = 0; i < owner_count; ++i)
        if (!finalized[i] && i != target) CHECK(gc_is_managed(owners[i]));
}

/* mode 0: head releases adjacent next owner           (3 owners)
 * mode 1: head releases non-adjacent owner             (4 owners)
 * mode 2: head releases next, whose finalizer cascades (3 owners)
 * mode 3: head releases a managed string child         (2 owners)
 * mode 4: head releases next owner holding 2 references (3 owners) */
static void shutdown_case(int which, const int *expected, int expected_calls) {
    mode = which;
    owner_count = (mode == 1) ? 4 : (mode == 3) ? 2 : 3;
    calls = 0;
    inner_shutdowns = 0;
    memset(owners, 0, sizeof owners);
    memset(finalized, 0, sizeof finalized);
    memset(order, -1, sizeof order);
    CHECK(live_allocs == 0);

    gc_init();
    for (int i = 0; i < owner_count; ++i) {
        if (mode == 3 && i == 0) {
            owners[i] = gc_alloc_string(7);
            CHECK(owners[i]);
            memcpy(owners[i], "string", 7);
        } else {
            owners[i] = gc_alloc_opaque(sizeof(int), on_finalize);
            CHECK(owners[i]);
            *(int *)owners[i] = i;
        }
    }
    if (mode == 4) gc_retain(owners[1]);
    CHECK(live_allocs == (size_t)owner_count * 2);   /* header + registry entry */
    CHECK(gc_get_stats().num_objects == (size_t)owner_count);

    gc_shutdown();

    CHECK(calls == expected_calls);
    for (int i = 0; i < calls; ++i) CHECK(order[i] == expected[i]);
    for (int i = 0; i < owner_count; ++i) CHECK(!gc_is_managed(owners[i]));
    CHECK(live_allocs == 0);
    CHECK(!gc_state.initialized && !gc_state.shutting_down);
    CHECK(gc_state.shutdown_owner == NULL && gc_state.all_objects == NULL);
    GCStats stopped = gc_get_stats();
    CHECK(stopped.current_usage == 0 && stopped.num_objects == 0);
    CHECK(stopped.total_allocated == stopped.total_freed);

    gc_shutdown();                          /* repeated shutdown: no-op */
    same_stats(stopped, gc_get_stats());
    CHECK(live_allocs == 0);
    printf("I passed shutdown release case %d with %d exact finalizers.\n", mode, calls);
}

/* #1364 focused regression: one opaque owner whose shutdown finalizer asks
 * for gc_alloc_string(7). Before the allocation boundary, the string's 48-byte
 * header allocation succeeded, the saved-next traversal never visited it, and
 * the registry clear plus stats accounting erased it: one live allocation
 * remained while GCStats reported zero objects and zero bytes. */
static char *shutdown_string;
static void *shutdown_external;
static int external_finalized;
static int lone_calls;

static void finalize_external(void *p) {
    CHECK(p == shutdown_external);
    ++external_finalized;
    free(p);
}

static void allocate_during_shutdown(void *owner) {
    ++lone_calls;
    CHECK(gc_state.shutting_down && owner == gc_state.shutdown_owner);
    CHECK(gc_is_managed(owner));
    size_t attempts = alloc_calls, allocs = live_allocs;
    shutdown_string = gc_alloc_string(7);
    CHECK(shutdown_string == NULL);
    CHECK(alloc_calls == attempts && live_allocs == allocs);
    /* Wrapping an external pointer is refused too, and the wrapper hands the
     * pointer back to its finalizer immediately instead of leaking it. */
    shutdown_external = malloc(16);
    CHECK(shutdown_external);
    CHECK(gc_wrap_external(shutdown_external, finalize_external) == NULL);
    CHECK(external_finalized == 1 && live_allocs == allocs);
}

static void lone_owner_allocation_case(void) {
    CHECK(live_allocs == 0);
    gc_init();
    void *owner = gc_alloc_opaque(sizeof(int), allocate_during_shutdown);
    CHECK(owner);
    CHECK(live_allocs == 2 && gc_get_stats().num_objects == 1);
    gc_shutdown();
    CHECK(lone_calls == 1 && shutdown_string == NULL);
    CHECK(live_allocs == 0);            /* no untracked allocation survives */
    GCStats s = gc_get_stats();
    CHECK(s.num_objects == 0 && s.current_usage == 0);
    CHECK(s.total_allocated == s.total_freed);
    CHECK(!gc_state.shutting_down && gc_state.all_objects == NULL);
    /* Admission reopens after shutdown (implicit reinitialization). */
    char *after = gc_alloc_string(7);
    CHECK(after && gc_is_managed(after) && live_allocs == 2);
    gc_release(after);
    gc_shutdown();
    CHECK(live_allocs == 0);
    puts("I refuse shutdown-finalizer allocations with no untracked or zero-accounted owner.");
}

static char *spawned;
static int normal_calls;

static void release_normally(void *owner) {
    CHECK(!gc_is_managed(owner));
    ++normal_calls;
    spawned = gc_alloc_string(7);           /* allowed outside shutdown */
    CHECK(spawned && gc_is_managed(spawned));
    memcpy(spawned, "normal", 7);
}

int main(void) {
    static const int e0[] = {2, 1, 0};
    static const int e1[] = {3, 1, 2, 0};
    static const int e2[] = {2, 1, 0};
    static const int e3[] = {1};
    static const int e4[] = {2, 1, 0};
    shutdown_case(0, e0, 3);
    shutdown_case(1, e1, 4);
    shutdown_case(2, e2, 3);
    shutdown_case(3, e3, 1);
    shutdown_case(4, e4, 3);
    lone_owner_allocation_case();

    /* Implicit reinitialization and ordinary finalizer allocations afterward. */
    void *normal = gc_alloc_opaque(1, release_normally);
    CHECK(normal && gc_state.initialized);
    gc_release(normal);
    CHECK(normal_calls == 1 && strcmp(spawned, "normal") == 0);
    CHECK(gc_is_managed(spawned) && live_allocs == 2);
    gc_release(spawned);
    CHECK(live_allocs == 0);
    gc_shutdown();
    CHECK(live_allocs == 0);
    CHECK(gc_get_stats().total_allocated == gc_get_stats().total_freed);
    puts("I preserve ordinary finalizer allocations after shutdown reinitialization.");
    return 0;
}
