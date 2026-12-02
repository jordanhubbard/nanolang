"""I generate a source-pinned diagnostic overlay; I change no allocator policy."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

PRODUCT = '1154eb21e70f6af78114aca5b7d5002bb1eac83d'
STORAGE = 'src/eval/record_storage.inc'
PHASES = 'src/runtime/shadow_observation.h'

COUNTERS = r'''
/* I count nominal allocation, not RSS, faults, cache misses or elapsed cost. */
#include <unistd.h>
typedef struct {
    unsigned long long pages_created, pages_freed, capacity_created;
    unsigned long long fresh, reused, acquisitions, releases, requested_total;
    unsigned long long live_requested, peak_requested, page_bytes, peak_page_bytes;
    unsigned long long pages, capacity, used_slots, live_slots;
    unsigned long long retired_capacity, retired_used, retired_le_1_64;
    unsigned long long retired_le_1_16, retired_le_1_4, retired_gt_1_4;
    unsigned long long detached, detached_freed;
} RecordStorageCensus;
static RecordStorageCensus record_census[RECORD_STORAGE_CLASSES];
static unsigned long long census_arenas_created, census_arenas_freed, census_arenas;
static RecordStorageCensus *census_for(RecordStoragePage *page) {
    return &record_census[page->stride / RECORD_STORAGE_QUANTUM - 1];
}
static void census_free_page(RecordStoragePage *page) {
    RecordStorageCensus *c = census_for(page);
    ++c->pages_freed; --c->pages;
    c->page_bytes -= offsetof(RecordStoragePage, slots) + page->capacity * page->stride;
    c->capacity -= page->capacity; c->used_slots -= page->used;
    c->retired_capacity += page->capacity; c->retired_used += page->used;
    if (page->used * 64 <= page->capacity) ++c->retired_le_1_64;
    else if (page->used * 16 <= page->capacity) ++c->retired_le_1_16;
    else if (page->used * 4 <= page->capacity) ++c->retired_le_1_4;
    else ++c->retired_gt_1_4;
}
void nl_record_storage_census_phase(const char *phase) {
    fprintf(stderr, "\n{\"event\":\"record-storage-census-arenas\",\"phase\":\"%s\","
            "\"pid\":%ld,\"created\":%llu,\"freed\":%llu,\"live\":%llu,\"arena_bytes\":%zu}\n",
            phase, (long)getpid(), census_arenas_created, census_arenas_freed,
            census_arenas, sizeof(RecordStorageArena));
    for (size_t i = 0; i < RECORD_STORAGE_CLASSES; ++i) {
        RecordStorageCensus *c = &record_census[i];
        if (!c->pages_created) continue;
        fprintf(stderr, "{\"event\":\"record-storage-census-class\",\"phase\":\"%s\","
                "\"pid\":%ld,\"stride\":%zu", phase, (long)getpid(), (i + 1) * RECORD_STORAGE_QUANTUM);
#define CENSUS_FIELD(name) fprintf(stderr, ",\"" #name "\":%llu", c->name)
        CENSUS_FIELD(pages_created); CENSUS_FIELD(pages_freed); CENSUS_FIELD(capacity_created);
        CENSUS_FIELD(fresh); CENSUS_FIELD(reused); CENSUS_FIELD(acquisitions);
        CENSUS_FIELD(releases); CENSUS_FIELD(requested_total);
        CENSUS_FIELD(live_requested); CENSUS_FIELD(peak_requested);
        CENSUS_FIELD(page_bytes); CENSUS_FIELD(peak_page_bytes);
        CENSUS_FIELD(pages); CENSUS_FIELD(capacity); CENSUS_FIELD(used_slots);
        CENSUS_FIELD(live_slots); CENSUS_FIELD(retired_capacity); CENSUS_FIELD(retired_used);
        CENSUS_FIELD(retired_le_1_64); CENSUS_FIELD(retired_le_1_16);
        CENSUS_FIELD(retired_le_1_4); CENSUS_FIELD(retired_gt_1_4);
        CENSUS_FIELD(detached); CENSUS_FIELD(detached_freed);
#undef CENSUS_FIELD
        fputs("}\n", stderr);
    }
    fflush(stderr);
}
'''

CONTROL = r'''
#include "nanolang.h"
#include <assert.h>
#include <unistd.h>
static void journal_failure(void) { abort(); }
#include "eval/record_storage.inc"
int main(void) {
    RecordStorageArena *arena = NULL;
    RecordStorageBlock *a = record_storage_acquire(&arena, 64);
    RecordStorageBlock *b = record_storage_acquire(&arena, 64);
    RecordStoragePage *page = a->state.page;
    RecordStorageCensus *c = census_for(page);
    size_t capacity = page->capacity, bytes = offsetof(RecordStoragePage, slots) + capacity * page->stride;
    assert(b->state.page == page && c->pages_created == 1 && c->capacity == capacity);
    assert(c->fresh == 2 && c->reused == 0 && c->live_requested == 128);
    assert(c->page_bytes == bytes && c->peak_page_bytes == bytes && c->used_slots == 2);
    record_storage_release(a);
    assert(c->live_requested == 64 && c->live_slots == 1 && c->releases == 1);
    RecordStorageBlock *again = record_storage_acquire(&arena, 64);
    assert(again == a && c->fresh == 2 && c->reused == 1 && c->acquisitions == 3);
    record_storage_detach(arena); arena = NULL;
    assert(census_arenas == 0 && census_arenas_created == 1 && census_arenas_freed == 1);
    assert(c->detached == 1 && c->pages_freed == 0 && c->live_slots == 2);
    record_storage_release(again);
    assert(c->pages_freed == 0 && c->live_requested == 64);
    record_storage_release(b);
    assert(c->pages_freed == 1 && c->detached_freed == 1 && c->retired_capacity == capacity);
    assert(c->retired_used == 2 && c->page_bytes == 0 && c->live_slots == 0);
    assert(c->used_slots == 0 && c->capacity == 0 && c->live_requested == 0);
    assert(c->requested_total == 192 && c->peak_requested == 128 && c->releases == 3);
    assert(c->retired_le_1_64 + c->retired_le_1_16 + c->retired_le_1_4 + c->retired_gt_1_4 == 1);
    a = record_storage_acquire(&arena, 64);
    record_storage_release(a);
    record_storage_detach(arena);
    assert(census_arenas_created == 2 && census_arenas_freed == 2 && census_arenas == 0);
    assert(c->pages_created == 2 && c->pages_freed == 2 && c->pages == 0);
    assert(c->detached == 1 && c->detached_freed == 1 && c->retired_used == 3);
    assert(c->acquisitions == 4 && c->releases == 4 && c->requested_total == 256);
    nl_record_storage_census_phase("control-complete");
    puts("I pass private-buffer census allocation/reuse/detach/final-release controls.");
    return 0;
}
'''


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError('I refuse a changed diagnostic anchor: ' + old)
    return text.replace(old, new)


def overlay(original):
    s = replace_once(original, 'static bool record_storage_fits', COUNTERS + '\nstatic bool record_storage_fits')
    s = replace_once(s, 'if (!*owner) journal_failure(); }',
                     'if (!*owner) journal_failure(); ++census_arenas_created; ++census_arenas; }')
    s = replace_once(s, '        RECORD_POISON(page->slots, capacity * stride);', '''        RecordStorageCensus *c = census_for(page);
        ++c->pages_created; ++c->pages; c->capacity_created += capacity; c->capacity += capacity;
        c->page_bytes += offsetof(RecordStoragePage, slots) + capacity * stride;
        if (c->page_bytes > c->peak_page_bytes) c->peak_page_bytes = c->page_bytes;
        RECORD_POISON(page->slots, capacity * stride);''')
    s = replace_once(s, '    RecordStorageBlock *block;\n',
                     '    RecordStorageCensus *c = census_for(page);\n    RecordStorageBlock *block;\n')
    s = replace_once(s, 'block = page->free_slots; page->free_slots = block->state.next;',
                     'block = page->free_slots; page->free_slots = block->state.next; ++c->reused;')
    s = replace_once(s, 'page->used++ * stride);', 'page->used++ * stride);\n        ++c->fresh; ++c->used_slots;')
    s = replace_once(s, '    ++page->live;', '''    ++page->live; ++c->live_slots; ++c->acquisitions;
    c->requested_total += bytes; c->live_requested += bytes;
    if (c->live_requested > c->peak_requested) c->peak_requested = c->live_requested;''')
    s = replace_once(s, '    RECORD_POISON(block + 1, page->stride - sizeof *block);', '''    RecordStorageCensus *c = census_for(page);
    ++c->releases; --c->live_slots; c->live_requested -= block->state.requested;
    RECORD_POISON(block + 1, page->stride - sizeof *block);''')
    s = replace_once(s, 'if (!page->owner) { if (!page->live) free(page); return; }',
                     'if (!page->owner) { if (!page->live) { ++c->detached_freed; census_free_page(page); free(page); } return; }')
    s = replace_once(s, '        if (!page->live) free(page);',
                     '        if (!page->live) { census_free_page(page); free(page); }\n        else ++census_for(page)->detached;')
    return replace_once(s, '    free(arena);', '    --census_arenas; ++census_arenas_freed;\n    free(arena);')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path.cwd())
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--apply', action='store_true')
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    sha = lambda data: hashlib.sha256(data).hexdigest()
    changes = {}
    for name in [STORAGE, PHASES]:
        source = subprocess.check_output(['git', 'show', PRODUCT + ':' + name], cwd=a.root)
        if (a.root / name).read_bytes() != source:
            raise RuntimeError('I refuse source drift: ' + name)
        text = source.decode()
        if name == STORAGE:
            result = overlay(text)
        else:
            result = text
            # Only the phase writer has a phase parameter; the status writer stays byte-identical.
            anchor = '    fflush(stderr);\n    errno = saved_errno;\n}\n\nstatic inline void nl_shadow_observe_status'
            result = replace_once(result, anchor, anchor.replace('    errno = saved_errno;', '    nl_record_storage_census_phase(phase);\n    errno = saved_errno;'))
            result = replace_once(result, 'static inline bool nl_shadow_observation_enabled',
                                  'void nl_record_storage_census_phase(const char *phase);\n\nstatic inline bool nl_shadow_observation_enabled')
        data = result.encode()
        target = a.out / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        changes[name] = dict(source_sha256=sha(source), overlay_sha256=sha(data))
        if a.apply:
            (a.root / name).write_bytes(data)
    (a.out / 'control.c').write_text(CONTROL)
    (a.out / 'overlay.json').write_text(json.dumps(dict(product_revision=PRODUCT, qualification=False,
        changes=changes, limits='I count instrumented nominal allocation, including inherited fork state. I establish no RSS, faults, cache misses, timing improvement or original10 acceptance.'), indent=2) + '\n')


if __name__ == '__main__':
    main()
