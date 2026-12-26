/*
 * NanoVM Heap - reference counting GC and heap object implementations
 */

#include "heap.h"
#include "record_map_heap_private.h"
#include "../binary64_format.h"
#include "../utf8.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <assert.h>

/* ========================================================================
 * Heap Init / Destroy
 * ======================================================================== */

#define VM_INTERN_INITIAL_BUCKETS 256u

void vm_heap_init(VmHeap *heap) {
    memset(heap, 0, sizeof(*heap));
    heap->intern_bucket_count = VM_INTERN_INITIAL_BUCKETS;
    heap->intern_count = 0;
    heap->intern_buckets = calloc(heap->intern_bucket_count, sizeof(VmString *));
    if (!heap->intern_buckets) heap->intern_bucket_count = 0;
}

void vm_heap_destroy(VmHeap *heap) {
    /* Releasing a deferred parent can buffer its children for the next pass.
     * Drain those candidates while the string table is still available. */
    while (heap->cycle_count > 0) {
        vm_gc_collect_cycles(heap);
    }
    vm_gc_cycle_buffer_free(heap);
    /* Release all interned strings by walking each bucket chain. */
    for (uint32_t b = 0; b < heap->intern_bucket_count; b++) {
        VmString *s = heap->intern_buckets ? heap->intern_buckets[b] : NULL;
        while (s) {
            VmString *next = s->intern_next;
            /* Force free regardless of ref_count */
            free(s);
            s = next;
        }
    }
    free(heap->intern_buckets);
    heap->intern_buckets = NULL;
    heap->intern_bucket_count = 0;
    heap->intern_count = 0;
}

/* ========================================================================
 * String Hashing
 * ======================================================================== */

static uint32_t fnv1a(const char *data, uint32_t len) {
    uint32_t hash = 2166136261u;
    for (uint32_t i = 0; i < len; i++) {
        hash ^= (uint8_t)data[i];
        hash *= 16777619u;
    }
    return hash;
}

/* ========================================================================
 * String Interning Table (chained hash buckets)
 * ======================================================================== */

/* Load factor threshold above which the bucket array is doubled. */
#define VM_INTERN_MAX_LOAD_NUM 3u
#define VM_INTERN_MAX_LOAD_DEN 4u

/* Grow the bucket array (doubling) and rehash existing strings. No-op on
 * allocation failure: the table stays correct, only denser. */
static void vm_intern_maybe_grow(VmHeap *heap) {
    if ((uint64_t)heap->intern_count * VM_INTERN_MAX_LOAD_DEN <
        (uint64_t)heap->intern_bucket_count * VM_INTERN_MAX_LOAD_NUM) {
        return;
    }
    if (heap->intern_bucket_count > UINT32_MAX / 2) return;
    uint32_t new_count = heap->intern_bucket_count ? heap->intern_bucket_count * 2 : 256;
    VmString **new_buckets = calloc(new_count, sizeof(VmString *));
    if (!new_buckets) return;
    for (uint32_t b = 0; b < heap->intern_bucket_count; b++) {
        VmString *s = heap->intern_buckets[b];
        while (s) {
            VmString *next = s->intern_next;
            uint32_t idx = s->hash & (new_count - 1);
            s->intern_next = new_buckets[idx];
            new_buckets[idx] = s;
            s = next;
        }
    }
    free(heap->intern_buckets);
    heap->intern_buckets = new_buckets;
    heap->intern_bucket_count = new_count;
}

/* Look up an existing interned string with matching hash/length/content. */
static VmString *vm_intern_lookup(VmHeap *heap, uint32_t hash,
                                  const char *data, uint32_t length) {
    if (heap->intern_bucket_count == 0) return NULL;
    uint32_t idx = hash & (heap->intern_bucket_count - 1);
    for (VmString *s = heap->intern_buckets[idx]; s; s = s->intern_next) {
        if (s->hash == hash && s->length == length &&
            memcmp(s->data, data, length) == 0) {
            return s;
        }
    }
    return NULL;
}

/* Insert a freshly allocated string into its bucket chain. */
static bool vm_intern_insert(VmHeap *heap, VmString *s) {
    vm_intern_maybe_grow(heap);
    if (!heap->intern_bucket_count) return false;
    uint32_t idx = s->hash & (heap->intern_bucket_count - 1);
    s->intern_next = heap->intern_buckets[idx];
    heap->intern_buckets[idx] = s;
    heap->intern_count++;
    return true;
}

/* Remove a string from its bucket chain in O(1) expected time. */
static void vm_intern_unlink(VmHeap *heap, VmString *s) {
    if (heap->intern_bucket_count == 0) return;
    uint32_t idx = s->hash & (heap->intern_bucket_count - 1);
    VmString **link = &heap->intern_buckets[idx];
    while (*link) {
        if (*link == s) {
            *link = s->intern_next;
            s->intern_next = NULL;
            heap->intern_count--;
            return;
        }
        link = &(*link)->intern_next;
    }
}

/* ========================================================================
 * Reference Counting
 * ======================================================================== */

void vm_retain(VmHeap *heap, NanoValue v) {
    if (!val_is_heap_obj(v)) return;
    void *ptr = v.as.obj;
    if (!ptr) return;
    VmHeapHeader *hdr = (VmHeapHeader *)ptr;
    if (heap) heap->stats.retain_calls++;
    hdr->ref_count++;
}

static void release_array(VmHeap *heap, VmArray *a);
static void release_struct(VmHeap *heap, VmStruct *s);
static void release_union(VmHeap *heap, VmUnion *u);
static void release_tuple(VmHeap *heap, VmTuple *t);
static void release_closure(VmHeap *heap, VmClosure *c);
static void release_hashmap(VmHeap *heap, VmHashMap *m);

#ifdef NANO_RECORD_ARRAY_PRIVATE_RUNTIME
/* Exact runtime layout/bounded-element checks make this graph a nominal DAG.
 * I keep each dead parent allocated until all its edges have been released.
 * Strings are freed inline and never push this stack; at most256 record
 * parents plus three array parents use259 entries, including nested STRING.
 * This walk does not call vm_release and cannot allocate or run a collector. */
static void vm_private_dag_release(VmHeap *heap,NanoValue value) {
    uint32_t depth=0;
    for(;;) {
        if(val_is_heap_obj(value) && value.as.obj) {
            VmHeapHeader *h=value.as.obj;
            heap->stats.release_calls++;
            assert(h->ref_count && !h->buffered);
            if(--h->ref_count==0) {
                if(value.tag==TAG_STRING) {
                    VmString *s=value.as.string;
                    heap->stats.freed+=sizeof *s+s->length+1;
                    heap->stats.num_objects--;
                    vm_intern_unlink(heap,s);free(s);
                }
#ifdef NANO_RECORD_MAP_PRIVATE_HEAP
                else if(value.tag==TAG_HASHMAP && value.as.hashmap->val_type==TAG_STRING) {
                    /* Two stored STRING edges retire inline; alias occurrences
                     * each own a reference. No extra release-stack frame. */
                    VmHashMap *m=value.as.hashmap;
                    assert(m->key_type==TAG_STRING && m->count<=m->bucket_count &&
                           m->tombstone_count<=m->bucket_count-m->count);
                    for(uint32_t i=0;i<m->bucket_count;i++) {
                        VmHMEntry *entry=&m->entries[i];
                        if(entry->state!=1) {
                            assert(entry->state<=2 && entry->key.tag==TAG_VOID && entry->value.tag==TAG_VOID);
                            continue;
                        }
                        assert(entry->key.tag==TAG_STRING && entry->value.tag==TAG_STRING);
                        NanoValue edges[2]={entry->key,entry->value};
                        entry->key=val_void();entry->value=val_void();entry->state=0;
                        for(unsigned edge=0;edge<2;edge++) {
                            VmString *string=edges[edge].as.string;
                            assert(string && string->header.obj_type==TAG_STRING &&
                                   string->header.ref_count && !string->header.buffered);
                            heap->stats.release_calls++;
                            if(--string->header.ref_count==0) {
                                heap->stats.freed+=sizeof *string+string->length+1;
                                heap->stats.num_objects--;
                                vm_intern_unlink(heap,string);free(string);
                            }
                        }
                    }
                    heap->stats.freed+=sizeof *m+(size_t)m->bucket_count*sizeof(VmHMEntry);
                    heap->stats.num_objects--;free(m->entries);free(m);
                }
                else if(value.tag==TAG_HASHMAP) {
                    /* Exact STRING->INT maps add no parent frame. Each stored
                     * key edge is retired inline, never via recursive release. */
                    VmHashMap *m=value.as.hashmap;
                    assert(m->key_type==TAG_STRING && m->val_type==TAG_INT &&
                           m->count<=m->bucket_count && m->tombstone_count<=m->bucket_count-m->count);
                    for(uint32_t i=0;i<m->bucket_count;i++) {
                        VmHMEntry *entry=&m->entries[i];
                        if(!entry->state)continue;
                        if(entry->state==2) {
                            assert(entry->key.tag==TAG_VOID && entry->value.tag==TAG_VOID);
                            continue;
                        }
                        assert(entry->state==1 && entry->key.tag==TAG_STRING && entry->value.tag==TAG_INT);
                        VmString *key=entry->key.as.string;
                        assert(key && key->header.obj_type==TAG_STRING && key->header.ref_count && !key->header.buffered);
                        entry->key=val_void();entry->value=val_void();entry->state=0;
                        heap->stats.release_calls++;
                        if(--key->header.ref_count==0) {
                            heap->stats.freed+=sizeof *key+key->length+1;
                            heap->stats.num_objects--;
                            vm_intern_unlink(heap,key);free(key);
                        }
                    }
                    heap->stats.freed+=sizeof *m+(size_t)m->bucket_count*sizeof(VmHMEntry);
                    heap->stats.num_objects--;free(m->entries);free(m);
                }
#endif
                else {
                    assert(value.tag==TAG_ARRAY || value.tag==TAG_STRUCT);
                    assert(depth<sizeof heap->private_release/sizeof heap->private_release[0]);
                    heap->private_release[depth].value=value;
                    heap->private_release[depth++].child=0;
                }
            }
        }
        for(;;) {
            if(!depth)return;
            NanoValue parent=heap->private_release[depth-1].value;
            uint32_t index=heap->private_release[depth-1].child;
            if(parent.tag==TAG_ARRAY) {
                VmArray *a=parent.as.array;
                if(!a->unboxed && index<a->length) {
                    value=a->elements[index];a->elements[index]=val_void();
                    heap->private_release[depth-1].child++;break;
                }
                heap->stats.freed+=sizeof *a+(size_t)a->capacity*
                    (a->unboxed?vm_array_elem_size(a->elem_type):sizeof(NanoValue));
                heap->stats.num_objects--;
                if(a->unboxed)free(a->packed);else free(a->elements);
                free(a);
            } else {
                VmStruct *s=parent.as.sval;
                /* This private route never installs reflective field names. */
                assert(!s->field_names);
                if(index<s->field_count) {
                    value=s->fields[index];s->fields[index]=val_void();
                    heap->private_release[depth-1].child++;break;
                }
                heap->stats.freed+=sizeof *s+(size_t)s->field_count*sizeof(NanoValue);
                heap->stats.num_objects--;
                free(s->fields);free(s);
            }
            heap->private_release[--depth].value=val_void();
        }
    }
}
#endif

void vm_release(VmHeap *heap, NanoValue v) {
#ifdef NANO_RECORD_ARRAY_PRIVATE_RUNTIME
    if(heap && heap->private_record_dag){vm_private_dag_release(heap,v);return;}
#endif
    if (!val_is_heap_obj(v)) return;
    void *ptr = v.as.obj;
    if (!ptr) return;
    if (heap) heap->stats.release_calls++;
    VmHeapHeader *hdr = (VmHeapHeader *)ptr;
    if (hdr->ref_count == 0) return; /* already freed or static */
    hdr->ref_count--;
    if (hdr->ref_count > 0) {
        /* Still referenced -- but possibly only from inside a cycle, which
         * refcounting alone can never resolve. Remember it as a candidate;
         * vm_gc_collect_cycles decides. */
        if (heap) vm_gc_note_suspect(heap, v);
        return;
    }

    /* Reached zero while sitting on the suspect buffer. The buffer holds a
     * bare pointer, so freeing now leaves it dangling and the next collection
     * reads a freed header -- which is what AddressSanitizer caught. The
     * collector frees it instead, on the pass that finds it at zero. */
    if (heap && hdr->buffered) {
        hdr->colour = VM_GC_BLACK;
        return;
    }

    /* ref_count reached 0 - free the object */
    switch (v.tag) {
        case TAG_STRING: {
            VmString *s = v.as.string;
            heap->stats.freed += sizeof(VmString) + s->length + 1;
            heap->stats.num_objects--;
            /* Remove from intern table (O(1): unlink from its bucket chain). */
            vm_intern_unlink(heap, s);
            free(s);
            break;
        }
        case TAG_BSTRING: {
            VmBString *b = v.as.bstring;
            heap->stats.freed += sizeof(VmBString) + b->length + 1;
            heap->stats.num_objects--;
            free(b);
            break;
        }
        case TAG_ARRAY:
            release_array(heap, v.as.array);
            break;
        case TAG_STRUCT:
            release_struct(heap, v.as.sval);
            break;
        case TAG_UNION:
            release_union(heap, v.as.uval);
            break;
        case TAG_TUPLE:
            release_tuple(heap, v.as.tuple);
            break;
        case TAG_HASHMAP:
            release_hashmap(heap, v.as.hashmap);
            break;
        case TAG_CLOSURE:
            release_closure(heap, v.as.closure);
            break;
        default:
            break;
    }
}

static void release_array(VmHeap *heap, VmArray *a) {
    if (a->unboxed) {
        /* Unboxed elements are plain payloads with no owned references. */
        heap->stats.freed += sizeof(VmArray) +
            (size_t)a->capacity * vm_array_elem_size(a->elem_type);
        heap->stats.num_objects--;
        free(a->packed);
        free(a);
        return;
    }
    for (uint32_t i = 0; i < a->length; i++) {
        vm_release(heap, a->elements[i]);
    }
    heap->stats.freed += sizeof(VmArray) + a->capacity * sizeof(NanoValue);
    heap->stats.num_objects--;
    free(a->elements);
    free(a);
}

static void release_struct(VmHeap *heap, VmStruct *s) {
    for (uint32_t i = 0; i < s->field_count; i++) {
        vm_release(heap, s->fields[i]);
    }
    if (s->field_names) {
        for (uint32_t i = 0; i < s->field_count; i++) {
            if (s->field_names[i]) {
                NanoValue sv = val_string(s->field_names[i]);
                vm_release(heap, sv);
            }
        }
        free(s->field_names);
    }
    heap->stats.freed += sizeof(VmStruct) + s->field_count * sizeof(NanoValue);
    heap->stats.num_objects--;
    free(s->fields);
    free(s);
}

static void release_union(VmHeap *heap, VmUnion *u) {
    for (uint32_t i = 0; i < u->field_count; i++) {
        vm_release(heap, u->fields[i]);
    }
    heap->stats.freed += sizeof(VmUnion) + u->field_count * sizeof(NanoValue);
    heap->stats.num_objects--;
    free(u->fields);
    free(u);
}

static void release_tuple(VmHeap *heap, VmTuple *t) {
    for (uint32_t i = 0; i < t->count; i++) {
        vm_release(heap, t->elements[i]);
    }
    size_t sz = sizeof(VmTuple) + t->count * sizeof(NanoValue);
    heap->stats.freed += sz;
    heap->stats.num_objects--;
    free(t);
}

static void release_closure(VmHeap *heap, VmClosure *c) {
    for (uint16_t i = 0; i < c->capture_count; i++) {
        vm_release(heap, c->captures[i]);
    }
    size_t sz = sizeof(VmClosure) + c->capture_count * sizeof(NanoValue);
    heap->stats.freed += sz;
    heap->stats.num_objects--;
    free(c);
}

static void release_hashmap(VmHeap *heap, VmHashMap *m) {
    for (uint32_t i = 0; i < m->bucket_count; i++) {
        VmHMEntry *entry = &m->entries[i];
        if (entry->state == 1) {
            vm_release(heap, entry->key);
            vm_release(heap, entry->value);
        }
    }
    heap->stats.freed += sizeof(VmHashMap) + m->bucket_count * sizeof(VmHMEntry);
    heap->stats.num_objects--;
    free(m->entries);
    free(m);
}

/* ========================================================================
 * String Allocation
 * ======================================================================== */

VmString *vm_string_new(VmHeap *heap, const char *data, uint32_t length) {
    if ((uint64_t)length + sizeof(VmString) + 1 > SIZE_MAX || (!data && length))
        return NULL;
    if (!data) data = "";
    uint32_t hash = fnv1a(data, length);

    /* Check intern table for dedup (O(1) expected via bucket chain). */
    VmString *existing = vm_intern_lookup(heap, hash, data, length);
    if (existing) {
        if (existing->header.ref_count == UINT32_MAX) return NULL;
        existing->header.ref_count++;
        return existing;
    }

    /* Allocate new string */
    size_t sz = sizeof(VmString) + length + 1;
    VmString *s = malloc(sz);
    if (!s) return NULL;
    s->header.ref_count = 1;
    s->header.obj_type = TAG_STRING;
    s->header.colour = VM_GC_BLACK;
    s->header.buffered = 0;
    s->length = length;
    s->hash = hash;
    s->intern_next = NULL;
    memcpy(s->data, data, length);
    s->data[length] = '\0';

    /* A failed initial table allocation must not publish an untracked string. */
    if (!vm_intern_insert(heap, s)) {
        free(s);
        return NULL;
    }
    heap->stats.allocated += sz;
    heap->stats.allocation_calls++;
    heap->stats.num_objects++;

    return s;
}

VmString *vm_string_concat(VmHeap *heap, VmString *a, VmString *b) {
    if (!a || !b) return NULL;
    uint64_t length = (uint64_t)a->length + b->length;
    if (length > UINT32_MAX || length + sizeof(VmString) + 1 > SIZE_MAX)
        return NULL;
    uint32_t new_len = (uint32_t)length;
    if (!new_len) return vm_string_new(heap, "", 0);
    char *buf = malloc(new_len);
    if (!buf) return NULL;
    memcpy(buf, a->data, a->length);
    memcpy(buf + a->length, b->data, b->length);
    VmString *result = vm_string_new(heap, buf, new_len);
    free(buf);
    return result;
}

VmString *vm_string_substr(VmHeap *heap, VmString *s, uint32_t start, uint32_t len) {
    if (start >= s->length) return vm_string_new(heap, "", 0);
    uint32_t remaining = s->length - start;
    if (len > remaining) len = remaining;
    return vm_string_new(heap, s->data + start, len);
}

/* String operations */

const char *vmstring_cstr(VmString *s) {
    return s ? s->data : "";
}

uint32_t vmstring_len(VmString *s) {
    return s ? s->length : 0;
}

bool vmstring_equal(VmString *a, VmString *b) {
    if (a == b) return true;
    if (a->length != b->length) return false;
    if (a->hash != b->hash) return false;
    return memcmp(a->data, b->data, a->length) == 0;
}

int vmstring_compare(VmString *a, VmString *b) {
    uint32_t min_len = a->length < b->length ? a->length : b->length;
    int cmp = memcmp(a->data, b->data, min_len);
    if (cmp != 0) return cmp;
    if (a->length < b->length) return -1;
    if (a->length > b->length) return 1;
    return 0;
}

/* Length-aware substring search. Unlike strstr(), this honors the stored
 * lengths of both strings and therefore matches correctly across embedded
 * zero bytes in the haystack or needle. */
int64_t vmstring_find(VmString *haystack, VmString *needle) {
    uint32_t nlen = needle->length;
    if (nlen == 0) return 0;
    uint32_t hlen = haystack->length;
    if (nlen > hlen) return -1;
    const char *hay = haystack->data;
    const char *nee = needle->data;
    uint32_t last = hlen - nlen;
    for (uint32_t i = 0; i <= last; i++) {
        if (memcmp(hay + i, nee, nlen) == 0) return (int64_t)i;
    }
    return -1;
}

bool vmstring_contains(VmString *haystack, VmString *needle) {
    return vmstring_find(haystack, needle) >= 0;
}

VmString *vmstring_char_at(VmHeap *heap, VmString *s, uint32_t index) {
    if (index >= s->length) return vm_string_new(heap, "", 0);
    return vm_string_new(heap, &s->data[index], 1);
}

bool vm_string_replacement_length(uint32_t source_length, uint32_t needle_length,
                                  uint32_t replacement_length, uint64_t count,
                                  uint32_t *out) {
    if (!out) return false;
    if (!needle_length) {
        if (count) return false;
        *out = source_length;
        return true;
    }
    if (count > source_length / needle_length) return false;
    uint32_t remaining = source_length - (uint32_t)count * needle_length;
    if (replacement_length && count > (UINT32_MAX - remaining) / replacement_length)
        return false;
    *out = remaining + (uint32_t)count * replacement_length;
    return true;
}

VmString *vm_string_from_int(VmHeap *heap, int64_t v) {
    char buf[32];
    int len = snprintf(buf, sizeof(buf), "%lld", (long long)v);
    if (len < 0 || (size_t)len >= sizeof(buf)) return NULL;
    return vm_string_new(heap, buf, (uint32_t)len);
}

/* ========================================================================
 * Binary String Allocation & Operations (length-aware, NUL-preserving)
 * ======================================================================== */

static int vm_bstr_utf8_seq_len(uint8_t first_byte) {
    if ((first_byte & 0x80u) == 0) return 1;
    if ((first_byte & 0xE0u) == 0xC0u) return 2;
    if ((first_byte & 0xF0u) == 0xE0u) return 3;
    if ((first_byte & 0xF8u) == 0xF0u) return 4;
    return 0;
}

VmBString *vm_bstring_new(VmHeap *heap, const uint8_t *data, uint32_t length) {
    if (!heap || (uint64_t)length + sizeof(VmBString) + 1 > SIZE_MAX || (!data && length))
        return NULL;
    size_t sz = sizeof(VmBString) + (size_t)length + 1;
    VmBString *b = malloc(sz);
    if (!b) return NULL;
    b->header.ref_count = 1;
    b->header.obj_type = TAG_BSTRING;
    b->header.colour = VM_GC_BLACK;
    b->header.buffered = 0;
    b->length = length;
    b->is_utf8 = false;
    if (length > 0) memcpy(b->data, data, length);
    b->data[length] = 0;
    heap->stats.allocated += sz;
    heap->stats.allocation_calls++;
    heap->stats.num_objects++;
    return b;
}

VmBString *vm_bstring_concat(VmHeap *heap, const VmBString *a, const VmBString *b) {
    if (!heap || !a || !b) return NULL;
    uint64_t total = (uint64_t)a->length + (uint64_t)b->length;
    if (total > UINT32_MAX || total + sizeof(VmBString) + 1 > SIZE_MAX) return NULL;
    uint32_t new_len = (uint32_t)total;
    size_t sz = sizeof(VmBString) + (size_t)new_len + 1;
    VmBString *out = malloc(sz);
    if (!out) return NULL;
    out->header.ref_count = 1;
    out->header.obj_type = TAG_BSTRING;
    out->header.colour = VM_GC_BLACK;
    out->header.buffered = 0;
    out->length = new_len;
    out->is_utf8 = a->is_utf8 && b->is_utf8;
    if (a->length > 0) memcpy(out->data, a->data, a->length);
    if (b->length > 0) memcpy(out->data + a->length, b->data, b->length);
    out->data[new_len] = 0;
    heap->stats.allocated += sz;
    heap->stats.allocation_calls++;
    heap->stats.num_objects++;
    return out;
}

VmBString *vm_bstring_substr(VmHeap *heap, const VmBString *s, int64_t start, int64_t len) {
    if (!heap || !s) return NULL;
    if (start < 0 || len < 0) return vm_bstring_new(heap, (const uint8_t *)"", 0);
    if ((uint64_t)start >= (uint64_t)s->length) {
        VmBString *empty = vm_bstring_new(heap, (const uint8_t *)"", 0);
        if (empty) empty->is_utf8 = true;
        return empty;
    }
    uint32_t ustart = (uint32_t)start;
    uint32_t remaining = s->length - ustart;
    uint32_t ulen = (uint64_t)len > (uint64_t)remaining ? remaining : (uint32_t)len;
    VmBString *out = vm_bstring_new(heap, s->data + ustart, ulen);
    if (out && s->is_utf8) {
        vm_bstring_validate_utf8(out);
    }
    return out;
}

bool vm_bstring_equal(const VmBString *a, const VmBString *b) {
    if (a == b) return true;
    if (!a || !b) return false;
    if (a->length != b->length) return false;
    return a->length == 0 || memcmp(a->data, b->data, a->length) == 0;
}

bool vm_bstring_validate_utf8(VmBString *s) {
    if (!s) return false;
    bool valid = nl_utf8_validate((const char *)s->data, s->length, NULL);
    s->is_utf8 = valid;
    return valid;
}

int64_t vm_bstring_utf8_length(const VmBString *s) {
    if (!s || !s->is_utf8) return -1;
    int64_t count = 0;
    uint32_t i = 0;
    while (i < s->length) {
        int seq = vm_bstr_utf8_seq_len(s->data[i]);
        if (seq <= 0 || (uint32_t)seq > s->length - i) return -1;
        i += (uint32_t)seq;
        count++;
    }
    return count;
}

int64_t vm_bstring_utf8_char_at(const VmBString *s, int64_t char_index) {
    if (!s || !s->is_utf8 || char_index < 0) return -1;
    int64_t current = 0;
    uint32_t i = 0;
    while (i < s->length) {
        uint8_t byte = s->data[i];
        int seq = vm_bstr_utf8_seq_len(byte);
        if (seq <= 0 || (uint32_t)seq > s->length - i) return -1;
        if (current == char_index) {
            if (seq == 1) return byte;
            if (seq == 2) return ((int64_t)(byte & 0x1Fu) << 6) | (s->data[i + 1] & 0x3Fu);
            if (seq == 3) return ((int64_t)(byte & 0x0Fu) << 12) | ((int64_t)(s->data[i + 1] & 0x3Fu) << 6) | (s->data[i + 2] & 0x3Fu);
            if (seq == 4) return ((int64_t)(byte & 0x07u) << 18) | ((int64_t)(s->data[i + 1] & 0x3Fu) << 12) | ((int64_t)(s->data[i + 2] & 0x3Fu) << 6) | (s->data[i + 3] & 0x3Fu);
            return -1;
        }
        i += (uint32_t)seq;
        current++;
    }
    return -1;
}

VmString *vm_string_from_float(VmHeap *heap, double v) {
    char buf[64];
    int len = nano_rt_f64_format(buf, sizeof(buf), v);
    if (len < 0 || (size_t)len >= sizeof(buf)) return NULL;
    return vm_string_new(heap, buf, (uint32_t)len);
}

VmString *vm_string_from_bool(VmHeap *heap, bool v) {
    return v ? vm_string_new(heap, "true", 4) : vm_string_new(heap, "false", 5);
}

/* ========================================================================
 * Array Allocation
 * ======================================================================== */

bool vm_array_type_unboxable(uint8_t elem_type) {
    return elem_type == TAG_INT || elem_type == TAG_FLOAT ||
           elem_type == TAG_BOOL || elem_type == TAG_U8;
}

/* Size in bytes of one unboxed element for a given element type. Returns 0
 * for boxed types (callers must not use packed storage for those). */
size_t vm_array_elem_size(uint8_t elem_type) {
    switch (elem_type) {
        case TAG_INT:   return sizeof(int64_t);
        case TAG_FLOAT: return sizeof(double);
        case TAG_BOOL:  return sizeof(uint8_t);
        case TAG_U8:    return sizeof(uint8_t);
        default:        return 0;
    }
}

/* Read the unboxed element at `index` and materialize it as a NanoValue. */
static NanoValue packed_load(const VmArray *a, uint32_t index) {
    switch (a->elem_type) {
        case TAG_INT:   return val_int(((const int64_t *)a->packed)[index]);
        case TAG_FLOAT: return val_float(((const double *)a->packed)[index]);
        case TAG_BOOL:  return val_bool(((const uint8_t *)a->packed)[index] != 0);
        case TAG_U8:    return val_u8(((const uint8_t *)a->packed)[index]);
        default:        return val_void();
    }
}

/* Store a NanoValue into unboxed slot `index`. Values whose tag does not match
 * the array element type are coerced where it is lossless (int<->u8) and
 * otherwise stored as their raw payload; callers are expected to push matching
 * types. */
static void packed_store(VmArray *a, uint32_t index, NanoValue v) {
    switch (a->elem_type) {
        case TAG_INT:
            ((int64_t *)a->packed)[index] =
                (v.tag == TAG_U8) ? (int64_t)v.as.u8 : v.as.i64;
            break;
        case TAG_FLOAT:
            ((double *)a->packed)[index] =
                (v.tag == TAG_INT) ? (double)v.as.i64 : v.as.f64;
            break;
        case TAG_BOOL:
            ((uint8_t *)a->packed)[index] = v.as.boolean ? 1u : 0u;
            break;
        case TAG_U8:
            ((uint8_t *)a->packed)[index] =
                (v.tag == TAG_INT) ? (uint8_t)v.as.i64 : v.as.u8;
            break;
        default:
            break;
    }
}

VmArray *vm_array_new(VmHeap *heap, uint8_t elem_type, uint32_t initial_capacity) {
    if (initial_capacity < 8) initial_capacity = 8;
    VmArray *a = malloc(sizeof(VmArray));
    if (!a) return NULL;
    a->header.ref_count = 1;
    a->header.obj_type = TAG_ARRAY;
    a->header.colour = VM_GC_BLACK;
    a->header.buffered = 0;
    a->elem_type = elem_type;
    a->unboxed = vm_array_type_unboxable(elem_type) ? 1u : 0u;
    a->list_reservation = 0;
    a->length = 0;
    a->capacity = initial_capacity;
    a->elements = NULL;
    a->packed = NULL;
    if (a->unboxed) {
        size_t esz = vm_array_elem_size(elem_type);
        a->packed = calloc(initial_capacity, esz);
        if (!a->packed) { free(a); return NULL; }
        heap->stats.allocated += sizeof(VmArray) + (size_t)initial_capacity * esz;
    } else {
        a->elements = calloc(initial_capacity, sizeof(NanoValue));
        if (!a->elements) { free(a); return NULL; }
        heap->stats.allocated += sizeof(VmArray) + initial_capacity * sizeof(NanoValue);
    }
    heap->stats.allocation_calls++;
    heap->stats.num_objects++;
    return a;
}

bool vm_array_reserve_empty(VmHeap *heap, VmArray *array, uint32_t capacity) {
    if (!heap || !array || array->header.obj_type != TAG_ARRAY || array->length ||
        array->elem_type >= TAG_COUNT ||
        array->unboxed != vm_array_type_unboxable(array->elem_type)) return false;
    size_t width = array->unboxed ? vm_array_elem_size(array->elem_type) : sizeof(NanoValue);
    if (!width || capacity > UINT32_MAX / width || capacity > SIZE_MAX / width) return false;
    if (capacity == array->capacity) { array->list_reservation = 1; return true; }
    void *replacement = capacity ? calloc(capacity, width) : NULL;
    if (capacity && !replacement) return false;
    size_t previous_bytes = (size_t)array->capacity * width;
    if (array->unboxed) { free(array->packed); array->packed = replacement; }
    else { free(array->elements); array->elements = replacement; }
    array->capacity = capacity;
    array->list_reservation = 1;
    heap->stats.freed += previous_bytes;
    heap->stats.allocated += (size_t)capacity * width;
    if (capacity) heap->stats.allocation_calls++;
    return true;
}

/* Returns true on success, false if the array could not grow (overflow or
 * OOM). Callers MUST NOT write past a->length when this returns false. */
static bool array_grow(VmHeap *heap, VmArray *a) {
    uint32_t new_cap = a->capacity ? a->capacity * 2 : (a->list_reservation ? 8 : 4);
    size_t esz = a->unboxed ? vm_array_elem_size(a->elem_type) : sizeof(NanoValue);
    /* capacity*2 wraps to 0 for a 2^31-element array; reject rather than
     * realloc(0) and then write out of bounds. */
    if (new_cap <= a->capacity || new_cap > (UINT32_MAX / esz)) {
        return false;
    }
    if (a->unboxed) {
        void *new_buf = realloc(a->packed, (size_t)new_cap * esz);
        if (!new_buf) return false;
        a->packed = new_buf;
    } else {
        NanoValue *new_elems = realloc(a->elements, new_cap * sizeof(NanoValue));
        if (!new_elems) return false;
        a->elements = new_elems;
    }
    heap->stats.allocated += (size_t)(new_cap - a->capacity) * esz;
    a->capacity = new_cap;
    return true;
}

void vm_array_swap_scalar_storage(VmArray *a, VmArray *b) {
    assert(a && b && a->elem_type == b->elem_type && a->unboxed == b->unboxed);
    assert(vm_array_type_unboxable(a->elem_type) || a->elem_type == TAG_STRING);
    uint32_t length = a->length, capacity = a->capacity;
    NanoValue *elements = a->elements;
    void *packed = a->packed;
    a->length = b->length; a->capacity = b->capacity;
    a->elements = b->elements; a->packed = b->packed;
    b->length = length; b->capacity = capacity;
    b->elements = elements; b->packed = packed;
}

bool vm_array_push(VmHeap *heap, VmArray *a, NanoValue v) {
    if (!a) return false;
#ifdef NANO_RECORD_ARRAY_PRIVATE_RUNTIME
    if(heap->private_record_dag && (v.tag!=a->elem_type ||
       (val_is_heap_obj(v) && (!v.as.obj || ((VmHeapHeader *)v.as.obj)->ref_count==UINT32_MAX))))return false;
#endif
    if (a->length >= a->capacity) {
        if (!array_grow(heap, a)) return false;
    }
    if (a->unboxed) {
        packed_store(a, a->length, v);
        a->length++;
        /* Unboxed payloads own no references; nothing to retain. */
        return true;
    }
    a->elements[a->length++] = v;
    vm_retain(heap, v);
    return true;
}

NanoValue vm_array_pop(VmArray *a) {
    if (a->length == 0) return val_void();
    a->length--;
    if (a->unboxed) {
        return packed_load(a, a->length);
    }
    NanoValue v = a->elements[a->length];
    /* Don't release - caller takes ownership */
    return v;
}

NanoValue vm_array_get(VmArray *a, uint32_t index) {
    if (index >= a->length) return val_void();
    if (a->unboxed) return packed_load(a, index);
    return a->elements[index];
}

void vm_array_set(VmArray *a, uint32_t index, NanoValue v) {
    if (index >= a->length) return;
    if (a->unboxed) {
        packed_store(a, index, v);
        return;
    }
    a->elements[index] = v;
}

VmArray *vm_array_slice(VmHeap *heap, VmArray *a, uint32_t start, uint32_t end) {
    if (start >= a->length) start = a->length;
    if (end > a->length) end = a->length;
    if (end <= start) return vm_array_new(heap, a->elem_type, 8);

    uint32_t new_len = end - start;
    VmArray *result = vm_array_new(heap, a->elem_type, new_len);
    if (!result) return NULL;
    if (a->unboxed) {
        size_t esz = vm_array_elem_size(a->elem_type);
        memcpy(result->packed,
               (const char *)a->packed + (size_t)start * esz,
               (size_t)new_len * esz);
        result->length = new_len;
        return result;
    }
    for (uint32_t i = 0; i < new_len; i++) {
#ifdef NANO_RECORD_ARRAY_PRIVATE_RUNTIME
        if(heap->private_record_dag) {
            NanoValue child=a->elements[start+i];
            if(child.tag!=a->elem_type || (val_is_heap_obj(child) &&
               (!child.as.obj || ((VmHeapHeader *)child.as.obj)->ref_count==UINT32_MAX))) {
                result->length=i;vm_release(heap,val_array(result));return NULL;
            }
        }
#endif
        result->elements[i] = a->elements[start + i];
        vm_retain(heap, result->elements[i]);
    }
    result->length = new_len;
    return result;
}

void vm_array_remove(VmHeap *heap, VmArray *a, uint32_t index) {
    if (index >= a->length) return;
    if (a->unboxed) {
        size_t esz = vm_array_elem_size(a->elem_type);
        char *base = (char *)a->packed;
        memmove(base + (size_t)index * esz,
                base + (size_t)(index + 1) * esz,
                (size_t)(a->length - 1 - index) * esz);
        a->length--;
        return;
    }
    /* The array owned a reference to the element being dropped; nothing else
     * will decrement it, so this is the only place it can happen. */
    NanoValue previous = a->elements[index];
    /* I remove the edge before release can collect cycles. */
    /* Shift elements left */
    for (uint32_t i = index; i < a->length - 1; i++) {
        a->elements[i] = a->elements[i + 1];
    }
    a->length--;
    a->elements[a->length] = val_void();
    vm_release(heap, previous);
}

/* ========================================================================
 * Struct Allocation
 * ======================================================================== */

VmStruct *vm_struct_new(VmHeap *heap, uint32_t def_idx, uint32_t field_count) {
    VmStruct *s = malloc(sizeof(VmStruct));
    if (!s) return NULL;
    s->header.ref_count = 1;
    s->header.obj_type = TAG_STRUCT;
    s->header.colour = VM_GC_BLACK;
    s->header.buffered = 0;
    s->def_idx = def_idx;
    s->field_count = field_count;
    s->field_names = NULL;
    s->fields = calloc(field_count, sizeof(NanoValue));
    if (field_count && !s->fields) {
        free(s);
        return NULL;
    }
    heap->stats.allocated += sizeof(VmStruct) + field_count * sizeof(NanoValue);
    heap->stats.allocation_calls++;
    heap->stats.num_objects++;
    return s;
}

/* ========================================================================
 * Union Allocation
 * ======================================================================== */

VmUnion *vm_union_new(VmHeap *heap, uint32_t def_idx, uint16_t variant, uint16_t field_count) {
    VmUnion *u = malloc(sizeof(VmUnion));
    if (!u) return NULL;
    u->header.ref_count = 1;
    u->header.obj_type = TAG_UNION;
    u->header.colour = VM_GC_BLACK;
    u->header.buffered = 0;
    u->def_idx = def_idx;
    u->variant = variant;
    u->field_count = field_count;
    u->fields = calloc(field_count, sizeof(NanoValue));
    if (field_count && !u->fields) {
        free(u);
        return NULL;
    }
    heap->stats.allocated += sizeof(VmUnion) + field_count * sizeof(NanoValue);
    heap->stats.allocation_calls++;
    heap->stats.num_objects++;
    return u;
}

/* ========================================================================
 * Tuple Allocation
 * ======================================================================== */

VmTuple *vm_tuple_new(VmHeap *heap, uint32_t count) {
    size_t sz = sizeof(VmTuple) + count * sizeof(NanoValue);
    VmTuple *t = calloc(1, sz);
    if (!t) return NULL;
    t->header.ref_count = 1;
    t->header.obj_type = TAG_TUPLE;
    t->header.colour = VM_GC_BLACK;
    t->header.buffered = 0;
    t->count = count;
    heap->stats.allocated += sz;
    heap->stats.allocation_calls++;
    heap->stats.num_objects++;
    return t;
}

/* ========================================================================
 * Closure Allocation
 * ======================================================================== */

VmClosure *vm_closure_new(VmHeap *heap, uint32_t fn_idx, uint16_t capture_count) {
    size_t sz = sizeof(VmClosure) + capture_count * sizeof(NanoValue);
    VmClosure *c = calloc(1, sz);
    if (!c) return NULL;
    c->header.ref_count = 1;
    c->header.obj_type = TAG_CLOSURE;
    c->header.colour = VM_GC_BLACK;
    c->header.buffered = 0;
    c->fn_idx = fn_idx;
    c->callable_module = 1;
    c->capture_count = capture_count;
    heap->stats.allocated += sz;
    heap->stats.allocation_calls++;
    heap->stats.num_objects++;
    return c;
}

/* ========================================================================
 * HashMap
 * ======================================================================== */

#define HM_INITIAL_BUCKETS 16
#define HM_LOAD_FACTOR 0.75

static uint32_t hash_value(NanoValue v) {
    switch (v.tag) {
        case TAG_INT:    return (uint32_t)(v.as.i64 ^ (v.as.i64 >> 32));
        case TAG_STRING: return v.as.string ? v.as.string->hash : 0;
        case TAG_BOOL:   return v.as.boolean ? 1 : 0;
        case TAG_ENUM:   return (uint32_t)v.as.enum_val;
        default:         return 0;
    }
}

VmHashMap *vm_hashmap_new(VmHeap *heap, uint8_t key_type, uint8_t val_type) {
    VmHashMap *m = malloc(sizeof(VmHashMap));
    if (!m) return NULL;
    m->header.ref_count = 1;
    m->header.obj_type = TAG_HASHMAP;
    m->header.colour = VM_GC_BLACK;
    m->header.buffered = 0;
    m->key_type = key_type;
    m->val_type = val_type;
    m->count = 0;
    m->tombstone_count = 0;
    m->bucket_count = HM_INITIAL_BUCKETS;
    m->entries = calloc(HM_INITIAL_BUCKETS, sizeof(VmHMEntry));
    if (!m->entries) {
        free(m);
        return NULL;
    }
    heap->stats.allocated += sizeof(VmHashMap) + HM_INITIAL_BUCKETS * sizeof(VmHMEntry);
    heap->stats.allocation_calls++;
    heap->stats.num_objects++;
    return m;
}

static bool hm_find_slot(const VmHashMap *m, NanoValue key, uint32_t *slot, bool *found) {
    uint32_t idx = hash_value(key) % m->bucket_count;
    uint32_t first_tombstone = UINT32_MAX;
    for (uint32_t probes = 0; probes < m->bucket_count; probes++) {
        VmHMEntry *entry = &m->entries[idx];
        if (entry->state == 0) {
            *slot = first_tombstone != UINT32_MAX ? first_tombstone : idx;
            *found = false;
            return true;
        }
        if (entry->state == 2) {
            if (first_tombstone == UINT32_MAX) first_tombstone = idx;
        } else if (val_equal(entry->key, key)) {
            *slot = idx;
            *found = true;
            return true;
        }
        idx = (idx + 1) % m->bucket_count;
    }
    if (first_tombstone != UINT32_MAX) {
        *slot = first_tombstone;
        *found = false;
        return true;
    }
    return false;
}

static bool hm_resize(VmHeap *heap, VmHashMap *m, uint32_t new_count) {
    VmHMEntry *old_entries = m->entries;
    uint32_t old_count = m->bucket_count;
    if (!new_count || sizeof(VmHMEntry) > SIZE_MAX / (size_t)new_count) return false;
    VmHMEntry *new_entries = calloc(new_count, sizeof(VmHMEntry));
    if (!new_entries) return false;

    VmHashMap replacement = *m;
    replacement.entries = new_entries;
    replacement.bucket_count = new_count;
    replacement.count = 0;
    replacement.tombstone_count = 0;
    for (uint32_t i = 0; i < old_count; i++) {
        if (old_entries[i].state == 1) {
            uint32_t slot;
            bool found;
            if (!hm_find_slot(&replacement, old_entries[i].key, &slot, &found)) {
                free(new_entries);
                return false;
            }
            replacement.entries[slot] = old_entries[i];
            replacement.entries[slot].state = 1;
            replacement.count++;
        }
    }
    *m = replacement;
    /* All current callers grow by doubling. Match array_grow's net retained
     * capacity accounting; failed replacement never changes these counters. */
    if (heap) heap->stats.allocated += (size_t)(new_count - old_count) * sizeof(VmHMEntry);
    free(old_entries);
    return true;
}

#include "record_map_heap.inc"

NanoValue vm_hashmap_get(VmHashMap *m, NanoValue key) {
    uint32_t slot;
    bool found;
    if (hm_find_slot(m, key, &slot, &found) && found) return m->entries[slot].value;
    return val_void();
}

bool vm_hashmap_set(VmHeap *heap, VmHashMap *m, NanoValue key, NanoValue value) {
    uint32_t slot;
    bool found;
    if (!hm_find_slot(m, key, &slot, &found)) return false;
    if (found) {
        VmHMEntry *entry = &m->entries[slot];
        NanoValue previous = entry->value;
        vm_retain(heap, value);
        entry->value = value;
        vm_release(heap, previous);
        return true;
    }
    uint64_t occupied = (uint64_t)m->count + m->tombstone_count + 1;
    if ((double)occupied / (double)m->bucket_count > HM_LOAD_FACTOR) {
        if (m->bucket_count > UINT32_MAX / 2 || !hm_resize(heap, m, m->bucket_count * 2)) return false;
        if (!hm_find_slot(m, key, &slot, &found)) return false;
    }
    VmHMEntry *entry = &m->entries[slot];
    if (entry->state == 2) m->tombstone_count--;
    entry->state = 1;
    entry->key = key;
    entry->value = value;
    vm_retain(heap, key);
    vm_retain(heap, value);
    m->count++;
    return true;
}

bool vm_hashmap_has(VmHashMap *m, NanoValue key) {
    uint32_t slot;
    bool found;
    return hm_find_slot(m, key, &slot, &found) && found;
}

void vm_hashmap_delete(VmHeap *heap, VmHashMap *m, NanoValue key) {
    uint32_t slot;
    bool found;
    if (!hm_find_slot(m, key, &slot, &found) || !found) return;
    VmHMEntry *entry = &m->entries[slot];
    NanoValue previous_key = entry->key, previous_value = entry->value;
    entry->key = val_void();
    entry->value = val_void();
    entry->state = 2;
    m->count--;
    m->tombstone_count++;
    vm_release(heap, previous_key);
    vm_release(heap, previous_value);
}

VmArray *vm_hashmap_keys(VmHeap *heap, VmHashMap *m) {
    VmArray *result = vm_array_new(heap, m->key_type, m->count > 0 ? m->count : 8);
    if (!result) return NULL;
    for (uint32_t i = 0; i < m->bucket_count; i++) {
        VmHMEntry *entry = &m->entries[i];
        if (entry->state == 1 && !vm_array_push(heap, result, entry->key)) {
            vm_release(heap, val_array(result));
            return NULL;
        }
    }
    return result;
}

VmArray *vm_hashmap_values(VmHeap *heap, VmHashMap *m) {
    VmArray *result = vm_array_new(heap, m->val_type, m->count > 0 ? m->count : 8);
    if (!result) return NULL;
    for (uint32_t i = 0; i < m->bucket_count; i++) {
        VmHMEntry *entry = &m->entries[i];
        if (entry->state == 1 && !vm_array_push(heap, result, entry->value)) {
            vm_release(heap, val_array(result));
            return NULL;
        }
    }
    return result;
}
