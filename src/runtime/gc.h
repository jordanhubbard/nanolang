/*
 * Garbage Collector for nanolang
 * 
 * Reference counting GC. Native reference cycles must be broken manually.
 * Manages dynamic arrays, strings, and future heap objects
 * 
 * OPTIMIZATION (2026-02): 
 * - Hash table for O(1) gc_is_managed() lookup (was O(n))
 * - Doubly-linked list for O(1) object removal (was O(n))
 * - Expected improvement: 46% overhead -> 2-3% overhead
 */

#ifndef NANOLANG_GC_H
#define NANOLANG_GC_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

/* Object types tracked by GC */
typedef enum {
    GC_TYPE_ARRAY = 1,
    GC_TYPE_STRING = 2,
    GC_TYPE_STRUCT = 3,
    GC_TYPE_CLOSURE = 4,
    GC_TYPE_OPAQUE = 5  /* Opaque handles (regex, hashmap, etc.) with finalizers */
} GCObjectType;

/* Finalizer function type - called when object is freed */
typedef void (*GCFinalizer)(void* object);

/* GC Header (prepended to all GC-managed objects) */
typedef struct GCHeader {
    uint32_t ref_count;      /* Reference count */
    uint8_t type;            /* Object type (GCObjectType) */
    uint8_t marked;          /* Reserved mark bit */
    uint16_t flags;          /* Additional flags */
    size_t size;             /* Object size in bytes (including header) */
    struct GCHeader* next;   /* Next object in allocation list */
    struct GCHeader* prev;   /* Previous object for O(1) removal */
    GCFinalizer finalizer;   /* Optional cleanup function (NULL if none) */
} GCHeader;

/* GC Statistics */
typedef struct {
    size_t total_allocated;   /* Total bytes allocated */
    size_t total_freed;        /* Total bytes freed */
    size_t current_usage;      /* Current memory usage */
    size_t num_objects;        /* Number of live objects */
    size_t num_collections;    /* Number of GC cycles run */
} GCStats;

/* Initialize GC system */
void gc_init(void);

/* Shutdown GC system (free all remaining objects). Finalizers may release
 * other owners; a recursive gc_shutdown from a finalizer is a no-op. */
void gc_shutdown(void);

/* Allocate GC-managed object. Returns NULL on failure, size overflow, and
 * while shutdown finalizers run. */
void* gc_alloc(size_t size, GCObjectType type);

/* Increment reference count */
void gc_retain(void* ptr);

/* Decrement reference count (may free object immediately). During shutdown,
 * releasing the owner whose finalizer is running is ignored: shutdown frees it
 * when the finalizer returns. */
void gc_release(void* ptr);

/* Deprecated compatibility no-op. Native cycles are not collected. */
void gc_collect_cycles(void);

/* Deprecated compatibility no-op. */
void gc_collect_all(void);

/* Get GC statistics */
GCStats gc_get_stats(void);

/* Print GC statistics (for debugging) */
void gc_print_stats(void);

/* Get header from object pointer */
static inline GCHeader* gc_get_header(void* ptr) {
    return (GCHeader*)((char*)ptr - sizeof(GCHeader));
}

/* Get object pointer from header */
static inline void* gc_header_to_ptr(GCHeader* header) {
    return (void*)((char*)header + sizeof(GCHeader));
}

/* Check if pointer is GC-managed (for safety) */
bool gc_is_managed(void* ptr);

/* #1298: a sticky header bit recording that an interpreter environment binding
 * has held this managed object. A fresh allocation starts clear; the bit is
 * never cleared. A clear bit proves no binding holds the object, so an
 * environment can skip its exact alias search. Callers pass a managed pointer. */
#define GC_FLAG_ENV_BOUND 0x0001u
static inline bool gc_env_bound_mark(void* ptr) {
    GCHeader* header = gc_get_header(ptr);
    bool was_bound = (header->flags & GC_FLAG_ENV_BOUND) != 0;
    header->flags |= GC_FLAG_ENV_BOUND;
    return was_bound;
}

/* Deprecated compatibility setting; it does not enable cycle collection. */
void gc_set_cycle_detection_enabled(bool enabled);

/* Set GC threshold (trigger collection when memory usage exceeds this) */
void gc_set_threshold(size_t bytes);

/* Allocate GC-managed string. Returns NULL on failure or length overflow. */
char* gc_alloc_string(size_t length);

/* Allocate GC-managed opaque object with finalizer */
void* gc_alloc_opaque(size_t size, GCFinalizer finalizer);

/* ARC-Style Automatic Wrapping (Path A) */

/* Wrap external malloc'd pointer in GC-managed object */
void* gc_wrap_external(void* external_ptr, GCFinalizer finalizer);

/* Unwrap GC-managed pointer to get original external pointer */
void* gc_unwrap(void* wrapper_ptr);

/* Legacy function - deprecated, use gc_wrap_external instead */
void gc_set_finalizer(void* ptr, GCFinalizer finalizer);

#endif /* NANOLANG_GC_H */
