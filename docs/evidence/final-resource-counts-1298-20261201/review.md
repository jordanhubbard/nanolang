Actual Claude static review, session `6f58b962-5540-416e-8a16-b13a72c3e48f`. No executed qualification is implied.

**Verdict:** I found no concrete blocker to running the single full `tests/selfhost_shadow_emitter.nano` diagnostic once the controls pass. The instrumentation does not change the order of releases, allocation, ownership or destructors. The findings below are about how far the evidence can be trusted, not about run safety.

This was static review only: no commands and no edits. I read the five artifacts, the `src/env.c` lines the diff touches (by grep), `value_journal.inc`, `gc.c`/`gc.h`, `main.c:586-627` and `shadow_observation.h`. I did not read `env-observer-base.c` or `prior-postread.py`. I did not read the body of `eval_hm_free_entry`. I have no control results.

## What holds up
- **Release order is preserved.** `observer_count_entry` runs before the release loop and only reads metadata. It never dereferences resource pointers, so the `(void*)1/3/5/7` metadata-only control is valid.
- **Release dispatch is unchanged.** The clone keeps the `!owned → continue` skip and the same STRING/SIGNATURE/HASHMAP/free dispatch. Pooled-slot return, `free(record_children)` and the field resets are in the same order as `value_journal.inc:390-407`.
- **GC counting is safe.** `gc_hash_contains` only compares pointers, so null, stale, stack and `(void*)1` never reach `gc_get_header`. Header refs are read only after a managed hit. The original `gc_release` still runs unconditionally. The control's expected counts (7 calls, 2 hits, 5 misses including 1 null, `ref_one` 1, `ref_many` 1) match the code. The `total_freed` delta equals `GCHeader.size`, and `gc_release` frees `header->size`.
- **Tag and overflow checks are consistent.** Index math is at most `((3*4+3)*2+1) = 31`, which fits the 32-slot arrays. The overflow (`SIZE_MAX + 1`) and invalid-tag refusals both abort through the one message path, and the control asserts that message exactly. `errno` is saved and restored in the report.
- **Instrumentation scope.** The report is emitted only from `env_cleanup_observe_final`, which runs only when `observe` is set and `callback_status == 0`. Nothing touches the ordinary `env_clear_variables` path.

## Defects and constraints, most important first
1. **`source-proof.json` overstates two claims.**
   - `journal_include_unchanged: true` is a hard-coded literal in `instrument.py`.
   - `ordinary_retire_in_include_unchanged` compares `ordinary` to `function(journal, …)` on the same text, so it is always true.
   - Only `env_clear_variables` and `env_reclaim_static_arrays` are compared to `faeddf`, so "ordinary journal include remains exact" is unproven by the file.
   - Don't cite those two fields. Compare the `value_journal.inc` blob hash to `faeddf` instead. Also run the normalization on the function text extracted back out of the written `env.c`, not the in-memory clone.
2. **The counts row can be lost entirely.** Counters are reported once, at the end of cleanup.
   - The row is lost if the child aborts, hits the 60 s `alarm` (SIGALRM is `SIG_DFL`), is killed at the outer 300 s, or never reaches cleanup.
   - A `ref_zero` hit also loses it, because the original `gc_release` asserts on a zero count (or wraps under `NDEBUG`). Of these, only the invalid-tag and overflow aborts are `observer_count_failure` paths, and that function prints its message.
   - Record "no row" as a result rather than rerunning. The phase-trace progress lines don't carry counters.
3. **Parse by substring, not by whole line.** The row has no leading `\n`. `dup2(STDERR→STDOUT)` means partial buffered stdout can precede it on the same line. It is also written as about 75 separate `fprintf` calls to unbuffered stderr, so a kill mid-row leaves a truncated row. Require the `"event":"cseed-shadow-resource-counts"` marker and a closing `}`.
4. **Timing is perturbed.** Each journal STRING release now does a second `gc_is_managed` hash lookup. If hash-chain cost is part of the suspected gap, this inflates it. Publish the counts as the result and treat any timing from this run as non-comparable to the calibrated CPU evidence.
5. **GC delta attribution is conditional.** The `journal_start`→`journal_end` delta covers every GC release in that phase. It equals the counted string releases only if `free_function_signature` and `eval_hm_free` never call `gc_release`. Grep shows no `gc_release` in `env.c` around the signature code, but I did not read `eval_hm_free_entry`.
6. **Control gaps (cheap to add, not blockers).**
   - No observed-retire test for an unowned JOURNAL_STRING whose pointer is live and managed. It should keep its refcount and leave `string_calls` at 0. Only the textual normalization covers this.
   - No end-to-end test that an owned JOURNAL_STRING reaches the counted release. `gc_boundaries` calls `observer_counted_gc_release` directly.
   - The release order test uses JOURNAL_FREE only, so SIGNATURE/HASHMAP/STRING ordering rests on the textual equality.
   - The `ref_zero` branch and an invalid `part` tag are untested.
7. **Counting is stricter than the original for tags.** It aborts on an invalid tag even for unowned resources, which the original skips without looking. Constructors only write valid enums, so this should only fail a diagnostic run, not corrupt anything.
8. **Provenance.**
   - `source-base.json` hashes only `env.c` and `main.c`.
   - The source is a copy based on `cbcac86`, not the worktree HEAD `f4138eff`.
   - Record a full-tree diff against `cbcac86`, the built binary's sha256, the build flags (including whether `NDEBUG` is set, which decides the `ref_zero` behavior) and the 60/300 s settings.
   - An abort could write a core dump of the child on the nearly full volume. Setting `ulimit -c 0` is the operator's call, since the controls only do that in their forked child.

Puck's `module_builder.c` is untouched by anything I read.
