# Review of the whole-child CPU diagnostic (`origin-whole-child-cpu60-1298-20261201`)

This is read-only, and I executed nothing. I read `run.py`, `analyze.py`, `analysis.json`, `guard.json`, `invocation.json`, `calibration/control.json` and `result.json`, then checked them against `gc.c` and `value_journal.inc`. Nothing here is a speedup or acceptance claim.

## Attribution: sound for leaves, biased for upper inclusive frames

- **Child selection is correct.** `analyze.py` takes the child pid from `supervisor-status` and asserts it equals the `dispatch-start` pid and the parent pid from `result.json` (`:8-9`). `run.py` confirms every product process runs as uid 1000 (`:61-62`, `analyze.py:10`). It also asserts inline and physical sample identities are equal (`:25`) and that the sample count matches `record.json`. The child has 594 of 4579 samples (about 29.4e9 cycle periods); most other samples are the parent and compile subprocesses.
- **Inputs and tooling were stable.** 5,652 hashed inputs are equal before and after. The calibration busy-loop control is valid, with identical compiler, source and binary hashes (71 samples). Neither says anything about symbol attribution on deep recursion.
- **Limits I would add beyond the listed ones.**
  1. **Stack truncation.** Sampling used `--call-graph dwarf,8192`, and the evaluator recurses deeply. The inclusive table shows `compile_file` at 28.6%, almost exactly the cleanup share (`env_clear_variables` 27.9%), while the evaluator frames total 71.6%. So the evaluation stacks are not unwinding up to `compile_file` and `main`. Leaf attribution is unaffected, but inclusive percentages for outer frames are not reliable.
  2. **Precision at 594 samples.** The leaf shares `gc_is_managed` 8.80% (45 samples), `gc_alloc` 8.74% (55) and `journal_new_handle` 8.25% (54) are statistically indistinguishable, roughly ±1 percentage point each. Do not rank them.
  3. **Scope of the event.** It is user-only cycles (`cycles/u`), so page faults and exit teardown are excluded. The PMU may omit other core types. Sampling changed timing (the supervisor shows about 12.6 s to reap).
  4. **glibc only.** `malloc_consolidate` and `unlink_chunk` are glibc behavior. This profile cannot support Darwin conclusions, where the hosted reporting phase alone was 16.4 s.
- **Consistency checks pass.** Journal retire inclusive (26.2%) and `env_clear_variables` (27.9%) match the earlier wall-clock phase split (cleanup about 26.6%, retire 94% of it). So the profile and the phase observation agree on cleanup.

## Bounded conclusions

The profile identifies clusters, not a cause or a sufficient repair. Self time is largest in `eval_expression_impl` (17.2%). After it come the GC and journal cluster (about 26% across `gc_is_managed`, `gc_alloc`, `journal_new_handle`), a name-lookup cluster (`strcmp` plus `symbol_lookup`, about 12%) and glibc free and consolidate paths (about 15%). No single hotspot is large enough to close a roughly 14% Linux gap or the larger Darwin one.

## Next hypothesis

**Primary: make journal slot probing avoid dereferencing `values[]` per probe.**
- **Source evidence.** `journal_slot` reads `journal->values[slot_index − 1].value` for every probe (`value_journal.inc:78-83`). Entries are 120 bytes, so about 184 MB at 1.5M entries, versus roughly 32 MB of slots. A new key is always an unsuccessful search, about 2.5 probes at the 50% load the table keeps, and each probe is a random dependent load. The rehash loop calls the same function for every existing entry (`:153-168`).
- **Why it is plausible.** `journal_new_handle` is about 89% of `env_journal_record`'s inclusive time (8.41% of 9.51%), so its own time dominates.
- **The change.** A private index-layout change only. Pack a 32-bit key tag next to the 32-bit entry index in the existing 8-byte slot. Compare tags first, and dereference `values[]` only to confirm a tag match. The probe order, the reuse rule, the post-rehash selection of an existing entry, the 120-byte `JournalValue`, owners, generations and all payload ownership stay unchanged. Memory does not grow.
- **What the samples do not show.** They do not separate probing from rehash from vector growth inside `journal_new_handle`. The existing `perf.data` can be annotated offline to see whether time concentrates on the `values[]` load, and the leaf-caller table can be recomputed from the retained physical stacks, both without another product run.
- **Controls before implementing.**
  - A randomized differential test against the current index: same slot choice, reuse decision, found entry and history selection across insert, retire, reuse, shared handles and rehash boundaries.
  - The original `test_journal_resource_storage` and `test_eval_value_journal` suites.
  - Allocation-failure behavior unchanged.

**Why not the other two as the main step.**
- **`gc_is_managed`.** `gc_release` re-checks membership and then walks the hash again to remove (`gc.c:323`, `349`). Some call sites also check before calling (`eval.c:5453`, `7730`). That double walk is exactly what your private single-lookup experiment already targeted; it did not pass the gate and was not integrated. Any new variant needs the caller attribution above first.
- **A GC hash-layout change** (intrusive chain nodes, or a larger bucket cap than `GC_HASH_SIZE` 1,048,576, `gc.c:22`) has a wide blast radius. It changes header size and usage accounting, and my own pinned row values (such as the 20,462-byte survivor figure) would change. It is a second candidate only.

Allocator steering and the glibc consolidation cost are outside what you allow.