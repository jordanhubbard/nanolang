/*
 * test_gc_struct.c — unit tests for src/runtime/gc_struct.c
 *
 * Exercises: gc_struct_new, gc_struct_free, gc_struct_set_field,
 * gc_struct_get_field, gc_struct_get_field_by_name, gc_struct_get_field_index,
 * gc_struct_clone.
 */

#define _POSIX_C_SOURCE 200809L
#include "../src/nanolang.h"
#include "../src/runtime/gc_struct.h"
#include "../src/runtime/gc.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <stdbool.h>

/* Required by runtime/cli.c */
int g_argc = 0;
char **g_argv = NULL;
char g_project_root[4096] = ".";
const char *get_project_root(void) { return g_project_root; }

/* ── Test runner ─────────────────────────────────────────────────────────── */

static int g_pass = 0, g_fail = 0;
#define PASS(name) do { g_pass++; printf("  %-55s PASS\n", (name)); } while(0)
#define FAIL(name, msg) do { g_fail++; printf("  %-55s FAIL: %s\n", (name), (msg)); } while(0)
#define ASSERT(cond, msg) do { if (!(cond)) { FAIL(test_name, (msg)); return; } } while(0)
#define ASSERT_EQ(a, b, msg) do { if ((a) != (b)) { FAIL(test_name, (msg)); return; } } while(0)
#define ASSERT_STR(a, b, msg) do { if (!a || strcmp((a),(b))!=0) { FAIL(test_name, (msg)); return; } } while(0)

/* ── Tests ───────────────────────────────────────────────────────────────── */

static void test_new_and_free(void) {
    const char *test_name = "gc_struct_new_and_free";
    gc_init();

    GCStruct *s = gc_struct_new("Point", 2);
    ASSERT(s != NULL, "gc_struct_new returned NULL");
    ASSERT_STR(s->struct_name, "Point", "struct_name wrong");
    ASSERT_EQ(s->field_count, 2, "field_count wrong");
    ASSERT(s->field_names != NULL, "field_names NULL");
    ASSERT(s->field_values != NULL, "field_values NULL");

    gc_release(s);
    gc_shutdown();
    PASS(test_name);
}

static void test_set_and_get_primitive(void) {
    const char *test_name = "gc_struct_set_get_primitive";
    gc_init();

    GCStruct *s = gc_struct_new("Rect", 3);
    ASSERT(s != NULL, "alloc failed");

    /* Store primitive ints as pointer-sized values */
    intptr_t w = 100, h = 200, depth = 3;
    gc_struct_set_field(s, 0, "width",  (void*)w, FIELD_INT, false);
    gc_struct_set_field(s, 1, "height", (void*)h, FIELD_INT, false);
    gc_struct_set_field(s, 2, "depth",  (void*)depth, FIELD_INT, false);

    ASSERT_EQ((intptr_t)gc_struct_get_field(s, 0), w, "width wrong");
    ASSERT_EQ((intptr_t)gc_struct_get_field(s, 1), h, "height wrong");
    ASSERT_EQ((intptr_t)gc_struct_get_field(s, 2), depth, "depth wrong");

    gc_release(s);
    gc_shutdown();
    PASS(test_name);
}

static void test_get_field_by_name(void) {
    const char *test_name = "gc_struct_get_field_by_name";
    gc_init();

    GCStruct *s = gc_struct_new("Color", 3);
    ASSERT(s != NULL, "alloc failed");

    gc_struct_set_field(s, 0, "r", (void*)(intptr_t)255, FIELD_INT, false);
    gc_struct_set_field(s, 1, "g", (void*)(intptr_t)128, FIELD_INT, false);
    gc_struct_set_field(s, 2, "b", (void*)(intptr_t)64,  FIELD_INT, false);

    ASSERT_EQ((intptr_t)gc_struct_get_field_by_name(s, "r"), 255, "r wrong");
    ASSERT_EQ((intptr_t)gc_struct_get_field_by_name(s, "g"), 128, "g wrong");
    ASSERT_EQ((intptr_t)gc_struct_get_field_by_name(s, "b"), 64,  "b wrong");
    ASSERT(gc_struct_get_field_by_name(s, "missing") == NULL, "missing should be NULL");

    gc_release(s);
    gc_shutdown();
    PASS(test_name);
}

static void test_get_field_index(void) {
    const char *test_name = "gc_struct_get_field_index";
    gc_init();

    GCStruct *s = gc_struct_new("Vec2", 2);
    ASSERT(s != NULL, "alloc failed");

    gc_struct_set_field(s, 0, "x", (void*)(intptr_t)10, FIELD_INT, false);
    gc_struct_set_field(s, 1, "y", (void*)(intptr_t)20, FIELD_INT, false);

    ASSERT_EQ(gc_struct_get_field_index(s, "x"), 0, "x index wrong");
    ASSERT_EQ(gc_struct_get_field_index(s, "y"), 1, "y index wrong");
    ASSERT_EQ(gc_struct_get_field_index(s, "z"), -1, "z should be -1");

    gc_release(s);
    gc_shutdown();
    PASS(test_name);
}

static void test_get_field_out_of_bounds(void) {
    const char *test_name = "gc_struct_get_field_out_of_bounds";
    gc_init();

    GCStruct *s = gc_struct_new("Small", 1);
    ASSERT(s != NULL, "alloc failed");
    gc_struct_set_field(s, 0, "only", (void*)(intptr_t)42, FIELD_INT, false);

    /* Out of bounds returns NULL (not crash) */
    ASSERT(gc_struct_get_field(s, 5) == NULL, "out-of-bounds should return NULL");
    ASSERT(gc_struct_get_field(s, -1) == NULL, "negative index should return NULL");

    gc_release(s);
    gc_shutdown();
    PASS(test_name);
}

static void test_set_field_update(void) {
    const char *test_name = "gc_struct_set_field_update";
    gc_init();

    GCStruct *s = gc_struct_new("Counter", 1);
    ASSERT(s != NULL, "alloc failed");

    gc_struct_set_field(s, 0, "count", (void*)(intptr_t)1, FIELD_INT, false);
    ASSERT_EQ((intptr_t)gc_struct_get_field(s, 0), 1, "initial wrong");

    /* Update same field — old non-GC value just replaced */
    gc_struct_set_field(s, 0, "count", (void*)(intptr_t)99, FIELD_INT, false);
    ASSERT_EQ((intptr_t)gc_struct_get_field(s, 0), 99, "update wrong");

    gc_release(s);
    gc_shutdown();
    PASS(test_name);
}

static void test_null_free(void) {
    const char *test_name = "gc_struct_free_null";
    gc_init();
    gc_release(NULL);  /* Should not crash */
    gc_struct_free(NULL);  /* Direct call with NULL should not crash */
    gc_shutdown();
    PASS(test_name);
}

static void test_clone_primitive(void) {
    const char *test_name = "gc_struct_clone_primitive";
    gc_init();

    GCStruct *orig = gc_struct_new("Pair", 2);
    ASSERT(orig != NULL, "alloc failed");
    gc_struct_set_field(orig, 0, "first",  (void*)(intptr_t)10, FIELD_INT, false);
    gc_struct_set_field(orig, 1, "second", (void*)(intptr_t)20, FIELD_INT, false);

    GCStruct *clone = gc_struct_clone(orig);
    ASSERT(clone != NULL, "clone failed");
    ASSERT(clone != orig, "clone is same pointer");
    ASSERT_STR(clone->struct_name, "Pair", "clone name wrong");
    ASSERT_EQ((intptr_t)gc_struct_get_field(clone, 0), 10, "clone first wrong");
    ASSERT_EQ((intptr_t)gc_struct_get_field(clone, 1), 20, "clone second wrong");

    gc_release(orig);
    gc_release(clone);
    gc_shutdown();
    PASS(test_name);
}

static void test_gc_object_field_retain_release(void) {
    const char *test_name = "gc_struct_gc_object_field";
    gc_init();

    /* Allocate a GC string to store as a struct field */
    char *str = (char*)gc_alloc(8, GC_TYPE_STRING);
    ASSERT(str != NULL, "gc_alloc failed");
    strcpy(str, "hello");

    GCStruct *s = gc_struct_new("Named", 1);
    ASSERT(s != NULL, "struct alloc failed");

    /* Set GC field — should retain str (rc goes 1→2) */
    gc_struct_set_field(s, 0, "name", str, FIELD_STRING, true);

    /* Release our own reference; struct still holds it */
    gc_release(str);

    /* Release struct via GC — it will call gc_struct_free which releases str */
    gc_release(s);

    gc_shutdown();
    PASS(test_name);
}

static void test_field_types(void) {
    const char *test_name = "gc_struct_field_types";
    gc_init();

    GCStruct *s = gc_struct_new("Mixed", 3);
    ASSERT(s != NULL, "alloc failed");

    gc_struct_set_field(s, 0, "i", (void*)(intptr_t)42,  FIELD_INT,   false);
    gc_struct_set_field(s, 1, "b", (void*)(intptr_t)1,   FIELD_BOOL,  false);
    gc_struct_set_field(s, 2, "f", (void*)(intptr_t)0,   FIELD_FLOAT, false);

    ASSERT_EQ(s->field_types[0], (uint8_t)FIELD_INT,   "type[0] wrong");
    ASSERT_EQ(s->field_types[1], (uint8_t)FIELD_BOOL,  "type[1] wrong");
    ASSERT_EQ(s->field_types[2], (uint8_t)FIELD_FLOAT, "type[2] wrong");

    gc_release(s);
    gc_shutdown();
    PASS(test_name);
}

/* #1119: Two-owner shutdown control — allocate observer, then target.
 * Shutdown frees target first; observer's finalizer queries gc_is_managed
 * on the released target pointer without dereferencing it and must see false. */
static void *two_owner_target = NULL;
static int two_owner_target_finalized = 0;
static int two_owner_observer_finalized = 0;
static bool two_owner_target_was_managed_in_observer = true;
static bool two_owner_observer_was_managed_in_self = false;

static void two_owner_target_finalizer(void *object) {
    (void)object;
    two_owner_target_finalized++;
}

static void two_owner_observer_finalizer(void *object) {
    two_owner_observer_was_managed_in_self = gc_is_managed(object);
    two_owner_target_was_managed_in_observer = gc_is_managed(two_owner_target);
    two_owner_observer_finalized++;
}

static void test_shutdown_two_owner_stale_registry(void) {
    const char *test_name = "gc_shutdown_two_owner_stale_registry";
    gc_init();

    two_owner_target = NULL;
    two_owner_target_finalized = 0;
    two_owner_observer_finalized = 0;
    two_owner_target_was_managed_in_observer = true;
    two_owner_observer_was_managed_in_self = false;

    void *observer = gc_alloc_opaque(16, two_owner_observer_finalizer);
    void *target = gc_alloc_opaque(16, two_owner_target_finalizer);
    ASSERT(observer != NULL && target != NULL, "alloc failed");
    two_owner_target = target;

    ASSERT(gc_is_managed(observer), "observer not managed before shutdown");
    ASSERT(gc_is_managed(target), "target not managed before shutdown");

    gc_shutdown();

    ASSERT_EQ(two_owner_target_finalized, 1, "target finalizer count wrong");
    ASSERT_EQ(two_owner_observer_finalized, 1, "observer finalizer count wrong");
    ASSERT(two_owner_observer_was_managed_in_self, "observer hidden during own finalizer");
    ASSERT(!two_owner_target_was_managed_in_observer, "already-freed target still reported managed");
    ASSERT(!gc_is_managed(observer), "observer still managed after shutdown");
    ASSERT(!gc_is_managed(target), "target still managed after shutdown");

    GCStats after = gc_get_stats();
    ASSERT_EQ(after.current_usage, (size_t)0, "current_usage non-zero after shutdown");
    ASSERT_EQ(after.num_objects, (size_t)0, "num_objects non-zero after shutdown");
    ASSERT_EQ(after.total_freed, after.total_allocated, "total_freed != total_allocated");
    PASS(test_name);
}

/* #1119: Three-owner LIFO shutdown registry visibility, header/pointer
 * identity, refcount preservation, accounting, idempotent shutdown and
 * reinitialization control. */
static void *registry_owners[3];
static int registry_finalizations;
static int registry_visibility_failed;

static void inspect_shutdown_registry(void *object) {
    int index = *(unsigned char *)object;
    if (index != 2 - registry_finalizations) {
        registry_visibility_failed = 1;
    }
    if (!gc_is_managed(object)) {
        registry_visibility_failed = 2;
    }
    for (int i = 0; i < 3; ++i) {
        bool expected = (i <= index);
        if (gc_is_managed(registry_owners[i]) != expected) {
            registry_visibility_failed = 3;
        }
    }
    registry_finalizations++;
}

static void test_shutdown_registry_visibility(void) {
    const char *test_name = "gc_shutdown_registry_visibility";
    gc_init();
    registry_finalizations = 0;
    registry_visibility_failed = 0;

    for (int i = 0; i < 3; ++i) {
        registry_owners[i] = gc_alloc_opaque(1, inspect_shutdown_registry);
        ASSERT(registry_owners[i] != NULL, "failed to allocate finalizer owner");
        *(unsigned char *)registry_owners[i] = (unsigned char)i;
        GCHeader *hdr = gc_get_header(registry_owners[i]);
        ASSERT(gc_header_to_ptr(hdr) == registry_owners[i], "header/ptr round-trip mismatch");
        ASSERT_EQ(hdr->ref_count, (uint32_t)1, "initial ref_count wrong");
    }

    /* Verify reference counts stay intact before shutdown */
    gc_retain(registry_owners[1]);
    ASSERT_EQ(gc_get_header(registry_owners[1])->ref_count, (uint32_t)2, "retain ref_count wrong");
    gc_release(registry_owners[1]);
    ASSERT_EQ(gc_get_header(registry_owners[1])->ref_count, (uint32_t)1, "release ref_count wrong");
    ASSERT(gc_is_managed(registry_owners[1]), "owner unmanaged while ref_count == 1");

    gc_shutdown();

    ASSERT_EQ(registry_visibility_failed, 0, "shutdown registry visibility or order violated");
    ASSERT_EQ(registry_finalizations, 3, "shutdown finalizer count wrong");
    for (int i = 0; i < 3; ++i) {
        ASSERT(!gc_is_managed(registry_owners[i]), "owner still managed after shutdown");
    }

    GCStats after = gc_get_stats();
    ASSERT_EQ(after.current_usage, (size_t)0, "current_usage non-zero after shutdown");
    ASSERT_EQ(after.num_objects, (size_t)0, "num_objects non-zero after shutdown");
    ASSERT_EQ(after.total_freed, after.total_allocated, "total_freed != total_allocated");

    /* Idempotent repeated shutdown */
    gc_shutdown();
    ASSERT_EQ(registry_finalizations, 3, "repeated shutdown re-ran finalizers");
    GCStats repeated = gc_get_stats();
    ASSERT_EQ(repeated.total_allocated, after.total_allocated, "repeated shutdown altered total_allocated");
    ASSERT_EQ(repeated.total_freed, after.total_freed, "repeated shutdown altered total_freed");

    /* Reinitialization after shutdown */
    gc_init();
    void *fresh = gc_alloc(8, GC_TYPE_OPAQUE);
    ASSERT(fresh != NULL && gc_is_managed(fresh), "fresh owner unmanaged after reinit");
    gc_retain(fresh);
    ASSERT_EQ(gc_get_header(fresh)->ref_count, (uint32_t)2, "fresh retain ref_count wrong");
    gc_release(fresh);
    ASSERT(gc_is_managed(fresh), "fresh owner freed early");
    gc_release(fresh);
    ASSERT(!gc_is_managed(fresh), "fresh owner still managed after final release");
    gc_shutdown();
    PASS(test_name);
}

/* #1118: Reject overflowing GC allocation sizes before allocation or
 * registration while preserving existing owners, refcounts, logical header
 * sizes, foreign-pointer safety, valid neighboring sizes, and statistics. */
static int overflow_live_finalized = 0;
static int overflow_refused_finalized = 0;

static void overflow_live_finalizer(void *object) {
    (void)object;
    overflow_live_finalized++;
}

static void overflow_refused_finalizer(void *object) {
    (void)object;
    overflow_refused_finalized++;
}

static void test_alloc_size_overflow_boundaries(void) {
    const char *test_name = "gc_alloc_size_overflow_boundaries";
    overflow_live_finalized = 0;
    overflow_refused_finalized = 0;

    /* Uninitialized state: overflowing requests must return NULL without
     * allocating, registering, or invoking finalizers. */
    ASSERT(gc_alloc(SIZE_MAX, GC_TYPE_OPAQUE) == NULL, "uninit SIZE_MAX not refused");
    ASSERT(gc_alloc(SIZE_MAX - sizeof(GCHeader) + 1, GC_TYPE_OPAQUE) == NULL,
           "uninit boundary+1 not refused");
    ASSERT(gc_alloc_opaque(SIZE_MAX, overflow_refused_finalizer) == NULL,
           "uninit opaque SIZE_MAX not refused");
    ASSERT(gc_alloc_string(SIZE_MAX) == NULL, "uninit string SIZE_MAX not refused");
    ASSERT_EQ(overflow_refused_finalized, 0, "uninit refused finalizer invoked");

    gc_init();

    /* Establish a live managed owner with a finalizer and retained refcount. */
    void *live = gc_alloc_opaque(24, overflow_live_finalizer);
    ASSERT(live != NULL, "live owner alloc failed");
    gc_retain(live);
    ASSERT(gc_is_managed(live), "live owner unmanaged");
    ASSERT(gc_header_to_ptr(gc_get_header(live)) == live, "live header/ptr mismatch");
    ASSERT_EQ(gc_get_header(live)->ref_count, (uint32_t)2, "live ref_count wrong");
    ASSERT_EQ(gc_get_header(live)->size, sizeof(GCHeader) + 24, "live logical header size wrong");

    GCStats before = gc_get_stats();

    /* Extreme overflowing gc_alloc requests across object types. */
    const size_t overflow_sizes[] = {
        SIZE_MAX,
        SIZE_MAX - 1,
        SIZE_MAX - sizeof(GCHeader) + 1,
        SIZE_MAX - sizeof(GCHeader) + 2
    };
    const GCObjectType types[] = {
        GC_TYPE_OPAQUE, GC_TYPE_STRING, GC_TYPE_ARRAY, GC_TYPE_STRUCT
    };
    for (size_t i = 0; i < sizeof(overflow_sizes) / sizeof(overflow_sizes[0]); ++i) {
        for (size_t t = 0; t < sizeof(types) / sizeof(types[0]); ++t) {
            ASSERT(gc_alloc(overflow_sizes[i], types[t]) == NULL,
                   "overflowing gc_alloc not refused");
        }
        ASSERT(gc_alloc_opaque(overflow_sizes[i], overflow_refused_finalizer) == NULL,
               "overflowing gc_alloc_opaque not refused");
    }

    /* Extreme overflowing gc_alloc_string requests (including length + 1 wrap). */
    const size_t overflow_str_lengths[] = {
        SIZE_MAX,
        SIZE_MAX - 1,
        SIZE_MAX - sizeof(GCHeader),
        SIZE_MAX - sizeof(GCHeader) + 1
    };
    for (size_t i = 0; i < sizeof(overflow_str_lengths) / sizeof(overflow_str_lengths[0]); ++i) {
        ASSERT(gc_alloc_string(overflow_str_lengths[i]) == NULL,
               "overflowing gc_alloc_string not refused");
    }

    /* Verify refusal preserved stats, live owner identity/refcount/size, and finalizers. */
    GCStats after_refusal = gc_get_stats();
    ASSERT_EQ(after_refusal.total_allocated, before.total_allocated, "refusal altered total_allocated");
    ASSERT_EQ(after_refusal.total_freed, before.total_freed, "refusal altered total_freed");
    ASSERT_EQ(after_refusal.current_usage, before.current_usage, "refusal altered current_usage");
    ASSERT_EQ(after_refusal.num_objects, before.num_objects, "refusal altered num_objects");
    ASSERT_EQ(after_refusal.num_collections, before.num_collections, "refusal altered num_collections");
    ASSERT(gc_is_managed(live), "live owner lost registration after refusal");
    ASSERT(gc_header_to_ptr(gc_get_header(live)) == live, "live identity changed after refusal");
    ASSERT_EQ(gc_get_header(live)->ref_count, (uint32_t)2, "live ref_count changed after refusal");
    ASSERT_EQ(gc_get_header(live)->size, sizeof(GCHeader) + 24, "live size changed after refusal");
    ASSERT_EQ(overflow_live_finalized, 0, "live finalizer ran during refusal");
    ASSERT_EQ(overflow_refused_finalized, 0, "refused finalizer ran");

    /* Foreign pointer controls remain safe no-ops. */
    unsigned char foreign_byte = 0x5A;
    ASSERT(!gc_is_managed(&foreign_byte), "foreign stack pointer reported managed");
    ASSERT(!gc_is_managed(NULL), "NULL reported managed");
    gc_release(&foreign_byte);
    gc_release(NULL);
    ASSERT_EQ(gc_get_stats().num_objects, before.num_objects, "foreign release altered num_objects");
    ASSERT_EQ(gc_get_header(live)->ref_count, (uint32_t)2, "foreign release altered live ref_count");

    /* Unchanged neighboring valid sizes (0, 1, around sizeof(GCHeader), 64). */
    const size_t valid_sizes[] = {
        0, 1, sizeof(GCHeader) - 1, sizeof(GCHeader), sizeof(GCHeader) + 1, 64
    };
    for (size_t i = 0; i < sizeof(valid_sizes) / sizeof(valid_sizes[0]); ++i) {
        size_t sz = valid_sizes[i];
        void *p = gc_alloc(sz, GC_TYPE_OPAQUE);
        ASSERT(p != NULL, "valid neighboring gc_alloc failed");
        ASSERT(gc_is_managed(p), "valid neighboring owner unmanaged");
        GCHeader *h = gc_get_header(p);
        ASSERT(gc_header_to_ptr(h) == p, "valid header/ptr round-trip mismatch");
        ASSERT_EQ(h->size, sizeof(GCHeader) + sz, "valid logical header size wrong");
        ASSERT_EQ(h->ref_count, (uint32_t)1, "valid initial ref_count wrong");
        if (sz > 0) {
            memset(p, 0xA5, sz);
        }
        gc_retain(p);
        ASSERT_EQ(h->ref_count, (uint32_t)2, "valid retain ref_count wrong");
        gc_release(p);
        ASSERT(gc_is_managed(p), "valid owner freed prematurely");
        gc_release(p);
        ASSERT(!gc_is_managed(p), "valid owner still managed after release");
    }

    /* Valid empty and non-empty strings remain unchanged. */
    char *empty = gc_alloc_string(0);
    ASSERT(empty != NULL, "gc_alloc_string(0) failed");
    ASSERT_EQ(empty[0], '\0', "empty string not NUL-terminated");
    ASSERT_EQ(gc_get_header(empty)->size, sizeof(GCHeader) + 1, "empty string logical size wrong");
    gc_release(empty);
    ASSERT(!gc_is_managed(empty), "empty string still managed after release");

    char *hello = gc_alloc_string(5);
    ASSERT(hello != NULL, "gc_alloc_string(5) failed");
    ASSERT_EQ(hello[5], '\0', "hello string not NUL-terminated");
    ASSERT_EQ(gc_get_header(hello)->size, sizeof(GCHeader) + 6, "hello string logical size wrong");
    memcpy(hello, "hello", 5);
    ASSERT_STR(hello, "hello", "hello string contents wrong");
    gc_release(hello);
    ASSERT(!gc_is_managed(hello), "hello string still managed after release");

    /* Drop one ref on live owner, then shutdown should finalize it exactly once. */
    gc_release(live);
    ASSERT(gc_is_managed(live), "live owner freed at ref_count 1");
    ASSERT_EQ(overflow_live_finalized, 0, "live finalizer ran before shutdown");
    gc_shutdown();

    ASSERT_EQ(overflow_live_finalized, 1, "live finalizer count wrong after shutdown");
    ASSERT(!gc_is_managed(live), "live owner still managed after shutdown");
    GCStats after_shutdown = gc_get_stats();
    ASSERT_EQ(after_shutdown.current_usage, (size_t)0, "current_usage non-zero after shutdown");
    ASSERT_EQ(after_shutdown.num_objects, (size_t)0, "num_objects non-zero after shutdown");
    ASSERT_EQ(after_shutdown.total_freed, after_shutdown.total_allocated,
              "total_freed != total_allocated after shutdown");

    /* Reinitialization after shutdown continues to refuse overflows and serve valid allocs. */
    gc_init();
    ASSERT(gc_alloc(SIZE_MAX, GC_TYPE_OPAQUE) == NULL, "post-reinit SIZE_MAX not refused");
    ASSERT(gc_alloc_string(SIZE_MAX) == NULL, "post-reinit string SIZE_MAX not refused");
    GCStats reinit_stats = gc_get_stats();
    ASSERT_EQ(reinit_stats.total_allocated, (size_t)0, "post-reinit refusal allocated bytes");
    ASSERT_EQ(reinit_stats.num_objects, (size_t)0, "post-reinit refusal created object");

    void *fresh = gc_alloc(16, GC_TYPE_OPAQUE);
    ASSERT(fresh != NULL && gc_is_managed(fresh), "post-reinit valid alloc failed");
    gc_release(fresh);
    ASSERT(!gc_is_managed(fresh), "post-reinit valid alloc still managed after release");
    gc_shutdown();

    PASS(test_name);
}

/* ── main ────────────────────────────────────────────────────────────────── */

int main(void) {
    printf("\n[gc_struct] GC-managed struct tests...\n\n");

    test_new_and_free();
    test_set_and_get_primitive();
    test_get_field_by_name();
    test_get_field_index();
    test_get_field_out_of_bounds();
    test_set_field_update();
    test_null_free();
    test_clone_primitive();
    test_gc_object_field_retain_release();
    test_field_types();
    test_shutdown_two_owner_stale_registry();
    test_shutdown_registry_visibility();
    test_alloc_size_overflow_boundaries();

    printf("\n");
    if (g_fail == 0) {
        printf("All %d gc_struct tests passed.\n", g_pass);
        return 0;
    }
    printf("%d/%d gc_struct tests FAILED.\n", g_fail, g_pass + g_fail);
    return 1;
}
