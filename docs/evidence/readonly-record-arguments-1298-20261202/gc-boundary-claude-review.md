**Verdict:** this corrects a test boundary. It does not conceal a demonstrated ownership defect. The repair is weaker than it looks, though, and should be described that way.

## Proven (from the source shown)

- `create_string` (`src/env.c:2067`) allocates through `gc_alloc_string`. Nothing in the shown code frees an individual string.
- `gc_shutdown` (`gc.c:226`) is the only place the shown code reclaims everything. It destroys every object on `all_objects`, adds `current_usage` to `total_freed`, and zeroes `current_usage` and `num_objects`. Its comment says it accounts for every shutdown reclaim. The 256MB threshold comment also says compilers are batch processes.
- The failing assertion (`census.c:89`) sits before `gc_shutdown`. It is new, and no earlier contract or product test requires `num_objects==0` at that point. `test_eval_fresh_record_arguments.c` ends each case with `gc_shutdown()` and makes no such assertion.
- The first failure is one control case with 18 objects left. Passing the ownership and selector controls and returning `calls=1 eligible=1` shows the census itself behaved correctly.

## Hypothesized, not proven

**That the 18 are all strings.** No source shown classifies the 18 objects by type. The fixture does give an arithmetic match:

- Each `run_shadow_tests` pass calls `census_make` four times. The shadows of `census_make`, `census_other`, `census_subject` and `census_driver` each trigger one call. `main` triggers none.
- The census runs two passes, plus the final `call_function("census_driver")`. That is 9 calls.
- 9 calls × 2 literals ("stored", "nested") = 18.

The match is consistent with the hypothesis but is not proof. It assumes:

- `run_program` runs no shadows.
- Each call yields exactly two GC objects.
- Arrays, structs and `census_legacy` are not GC-tracked here. If the `[3,7]` array were, the total would be 27.
- Nothing is deduplicated or freed.

**That retention until shutdown is acceptable policy.** The comments suggest it is intentional. That is a design choice, not a verified-correct one. Nothing here shows a defect either.

## Weakness in the proposed repair

Both post-shutdown checks are true by construction. `gc_shutdown` unconditionally sets `num_objects=0` and `current_usage=0`. It also does `total_freed += current_usage` and never touches `total_allocated`. So these assertions test `gc_shutdown`'s bookkeeping, not ownership. They are fine as cheap regression guards, but don't present them as evidence that the census leaks nothing. The real leak evidence is the native ASan/LSan run, which stays required.

## Recommended smallest next action

1. Move the two zero assertions below `gc_shutdown`, or drop them. Print the before and after stats, as proposed. Label the checks "shutdown accounting", not "no leak".
2. Check the 18 cheaply instead of asserting it:
   - Print `num_objects` before and after one `call_function("census_make")` on a warm environment. If it goes up by 2, the per-call part of the hypothesis is confirmed.
   - Optionally print the same pre-shutdown stats in the existing fresh-record test on the original tree. That shows the retention predates the census.
3. Do not assert `num_objects == 2 * calls`. That would invent a new contract on a brand-new assertion.
4. Run the native sanitizer qualification before any optimization.
5. File a follow-up issue only if step 2 or the sanitizer shows something unexpected, such as non-string objects, growth that isn't per-call, or a real leak. A bare "temporaries live until shutdown" observation is not a defect by itself.
