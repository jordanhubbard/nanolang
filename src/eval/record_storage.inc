/* I pool private binding buffers; public headers and exports stay ordinary. */
#include <stddef.h>
#define NANO_PRIVATE_RECORD_STORAGE 1
#if defined(__SANITIZE_ADDRESS__)
#define NANO_RECORD_STORAGE_ASAN 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define NANO_RECORD_STORAGE_ASAN 1
#endif
#endif
#ifdef NANO_RECORD_STORAGE_ASAN
#include <sanitizer/asan_interface.h>
#define RECORD_POISON(p, n) __asan_poison_memory_region((p), (n))
#define RECORD_UNPOISON(p, n) __asan_unpoison_memory_region((p), (n))
#else
#define RECORD_POISON(p, n) ((void)(p), (void)(n))
#define RECORD_UNPOISON(p, n) ((void)(p), (void)(n))
#endif
#define RECORD_STORAGE_QUANTUM 64u
#define RECORD_STORAGE_MAX 16384u
#define RECORD_STORAGE_CLASSES (RECORD_STORAGE_MAX / RECORD_STORAGE_QUANTUM)
typedef struct RecordStorageArena RecordStorageArena;
typedef struct RecordStoragePage RecordStoragePage;
typedef union RecordStorageBlock RecordStorageBlock;
union RecordStorageBlock {
    struct { RecordStoragePage *page; RecordStorageBlock *next; size_t requested; } state;
    Value value_alignment;
    long double scalar_alignment;
    void *pointer_alignment;
};
typedef char RecordStorageAlignmentFits[(RECORD_STORAGE_QUANTUM % sizeof(RecordStorageBlock) == 0) ? 1 : -1];
typedef char RecordStoragePointerAlignment[(sizeof(Value) % sizeof(char *) == 0) ? 1 : -1];
struct RecordStoragePage {
    RecordStoragePage *all_next, *available_next;
    RecordStorageArena *owner;
    RecordStorageBlock *free_slots;
    size_t stride, used, live, capacity;
    bool available;
    RecordStorageBlock slots[];
};
struct RecordStorageArena {
    RecordStoragePage *all, *classes[RECORD_STORAGE_CLASSES];
};
static bool record_storage_fits(size_t bytes) {
    return bytes <= RECORD_STORAGE_MAX - sizeof(RecordStorageBlock);
}
static RecordStorageBlock *record_storage_acquire(RecordStorageArena **owner, size_t bytes) {
    if (!bytes || !record_storage_fits(bytes)) journal_failure();
    size_t stride = (bytes + sizeof(RecordStorageBlock) + RECORD_STORAGE_QUANTUM - 1) /
        RECORD_STORAGE_QUANTUM * RECORD_STORAGE_QUANTUM;
    size_t index = stride / RECORD_STORAGE_QUANTUM - 1;
    if (!*owner) { *owner = calloc(1, sizeof **owner); if (!*owner) journal_failure(); }
    RecordStorageArena *arena = *owner;
    RecordStoragePage *page = arena->classes[index];
    if (!page) {
        size_t capacity = 65536u / stride;
        if (!capacity || capacity > (SIZE_MAX - offsetof(RecordStoragePage, slots)) / stride) journal_failure();
        page = malloc(offsetof(RecordStoragePage, slots) + capacity * stride);
        if (!page) journal_failure();
        page->owner = arena; page->all_next = arena->all; arena->all = page;
        page->available_next = NULL; page->available = true;
        page->free_slots = NULL; page->used = page->live = 0;
        page->stride = stride; page->capacity = capacity;
        arena->classes[index] = page;
        RECORD_POISON(page->slots, capacity * stride);
    }
    RecordStorageBlock *block;
    if (page->free_slots) { block = page->free_slots; page->free_slots = block->state.next; }
    else {
        if (page->used == page->capacity) journal_failure();
        block = (void *)((unsigned char *)page->slots + page->used++ * stride);
    }
    RECORD_UNPOISON(block, sizeof *block + bytes);
    block->state.page = page; block->state.next = NULL; block->state.requested = bytes;
    ++page->live;
    if (!page->free_slots && page->used == page->capacity) {
        arena->classes[index] = page->available_next;
        page->available_next = NULL; page->available = false;
    }
    return block;
}
static void record_storage_release(RecordStorageBlock *block) {
    RecordStoragePage *page = block->state.page;
    if (!page || !page->live) journal_failure();
    RECORD_POISON(block + 1, page->stride - sizeof *block);
    --page->live;
    if (!page->owner) { if (!page->live) free(page); return; }
    block->state.next = page->free_slots; page->free_slots = block;
    if (!page->available) {
        size_t index = page->stride / RECORD_STORAGE_QUANTUM - 1;
        page->available_next = page->owner->classes[index];
        page->owner->classes[index] = page; page->available = true;
    }
}
static void record_storage_detach(RecordStorageArena *arena) {
    if (!arena) return;
    memset(arena->classes, 0, sizeof arena->classes);
    RecordStoragePage *page = arena->all; arena->all = NULL;
    while (page) {
        RecordStoragePage *next = page->all_next;
        page->all_next = page->available_next = NULL; page->available = false; page->owner = NULL;
        if (!page->live) free(page);
        page = next;
    }
    free(arena);
}
