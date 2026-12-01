Initial static review, superseded where corrected by the adjacent follow-up and final source/partition receipts. Only the review result text is published; raw JSON account/session metadata is omitted.

**Short answer:** the evidence doesn't justify a repair yet. Your classification needs one correction before publication. The reorder option is unsupported, and the duplicate `gc_release` search is not shown. The next step is a counts-and-control diagnostic. This is a static read only; I ran nothing.

## 1. The classification is mis-nested
In the raw rows, `journal_retire_entry+0x47` has `cfree` directly beneath it. That is the `value_journal.inc:399` `else free(resource.pointer)` call.

`gc_is_managed` appears under `gc_release`, which sits under `journal_retire_entry+0xf3`. That is the line 396 `gc_release` call (rows at `cleanup-analysis.json:50129-50147`). A handful of rows sit at `+0x64`.

So `gc_is_managed` (33 samples, 22.838%) is not part of the 100-sample `+0x47` subset. These are disjoint children of `journal_retire_entry`, which is 94.4% inclusive:

| Child | Share of cleanup period |
|---|---|
| `cfree` subtree | 71.3% inclusive |
| `malloc_consolidate` (inside the `cfree` subtree) | 36.2% |
| `unlink_chunk` (inside the `cfree` subtree) | 18.2% |
| `gc_release` | 25.5% |
| `gc_is_managed` (inside `gc_release`) | 22.8% |

- I confirmed the offset-to-line mapping only from the frame adjacency. Publish the `addr2line` or `objdump` evidence for both return addresses.
- Line 399 is a catch-all. It covers the record, the field-values array, the packed-names storage and function names. A sample can't say which of those it freed.

## 2. Reordering the three mallocs: unsupported
The premise about order is correct. `env_journal_record` registers the record, then `fields`, then `field_names` (`value_journal.inc:257-269`). `allocate_struct_carrier` allocates the record, then the storage, then the values (`env.c:2125-2127`). So the journal frees them as record, values, storage.

Nothing measured ties cost to that adjacency. The `free` cost is glibc size-class and consolidation behavior: `malloc_consolidate` plus `unlink_chunk`. Between records, other allocations interleave, including per-string GC headers, hash entries and resource arrays. No data shows chunk sizes or which role triggers consolidation.

This is heap-layout steering that depends on glibc internals. It is the same family the owner forbids, and I'd treat it as gaming allocator behavior. It would also be unmeasurable in principle from this profile.

## 3. Duplicate `gc_release` search: not shown
`gc_release` does one `gc_is_managed` lookup (`gc.c:323`). A second chain walk, `gc_hash_remove`, happens only when the refcount reaches zero.

Inclusive `gc_release` is 2.375e9 against 2.126e9 for `gc_is_managed`, a gap of about 2.7%. Little free or remove work is visible under it. The cost is the single lookup.

One hypothesis needs counts, not assumption. `GC_HASH_SIZE` is capped at 1,048,576 buckets, and each entry is a separately malloc'd 16-byte node (`gc.c:22-29,99-111`). The phase run journals 1,615,171 entries, so live objects may exceed the bucket count. That would mean longer chains and scattered cache misses.

Any change there is a global GC structure change, not a narrow one. It would also have to keep exact membership semantics.

## 4. Gap arithmetic
In the subphases run:
- Cleanup took 3.146 s. Journal retire took 3.017 s, about 1.87 µs per entry. Journal free took 0.036 s.
- The supervisor timestamps give about 13.10 s total (253911.94 to 253925.04).

That is a roughly 3.1 s gap to the original 10 s gate. It is about the same size as the whole cleanup. I derived the 13.10 s from the timestamps, and the gate was not rerun.

Even removing all of the `gc_is_managed` cost would save about 0.7 s. No single narrow repair closes the gap on this evidence.

## 5. Provenance and reconciliation gaps before publishing
- **Review artifact:** `review.json` is empty.
- **Denominator:** only 591 of 2058 samples are the child. The 1467 others are unaccounted for in the analysis. Cleanup is 31.2% of child cycles but about 7% of all samples. Label the figure "share of child sampled cycles" and identify the other pid or thread.
- **Inline vs physical:** `no-inline-producer.json` shows the same 2058 samples, but nothing keys the two outputs per sample, by pid, time and period. A same-event equality check is still missing.
- **Control weakness:** `calibration/control.json` is a plain busy loop with no nested frames. It doesn't validate DWARF unwinding through libc at an 8192-byte stack. It doesn't validate the `compile_file+0x1fdf` classifier either.
- **Product identity:** `product-identity.json` has uids, capabilities and argv, not the ELF hash. I did not verify `39dca83e`.

A meaningful control is a synthetic program with known `free` and `gc_release` callsites, run with identical perf arguments. The profile should recover the known split.

## 6. Next action
Run one authorized diagnostic with no behavior change, using the same 60 s authorization. It collects:
- **Line 399:** calls by resource role (record, values, storage, function name), plus a `malloc_usable_size` histogram.
- **Line 396:** call count, `gc_is_managed` hits versus misses, and refcount before decrement (greater than 1 versus reaching 0).
- **Hash:** `num_objects` and `hash_bucket_count` at cleanup start, and chain steps per lookup.

Run the known-answer control first. Choose a repair only from those counts, and have the owner review it if it touches `gc.c`.
