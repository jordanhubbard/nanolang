Actual Claude static review, session `b1dccb61-6f55-44e9-b98e-2f02d84d7616`. No execution claim follows from static review.

# Review of the nested-escape controls

I read `nested-escape-control.c` and `nested-escape-control.mk` against the retained V4 source and the interpreter code. **They close most of the nested C-escape and refcount gap, and recursive release does preserve borrowed array custody. I found no logic blocker in the C file.** There is one build-recipe hazard that matters for the SAN profile. Nothing here is an execution claim.

## What the new control adds

- **Nested escape through the candidate path.**
  - `escape_box` (`:27`) returns `(nested "escaped-box" items)`. The public `call_function` runs `escape_box`, and that evaluates `nested` through the eval_call path. `nested` has a top-level `Box` literal return, so the candidate fast path fires.
  - In the baseline the same call goes through the copy path, so the two builds are genuinely different here.
  - The host receives a `Box` with a child record and a host-created array (`:62-64`).
- **Independent string and callable fields.** The child's text and callable are read after releasing `escaped` and `second`, and after `run_ctx_free` (`:67-79`). The inner `(leaf …)` record is retired at close, so reading the child afterwards is only valid if the child holds its own copies.
- **Managed-string refcounts.**
  - The child text is asserted managed with `ref_count == 1` unconditionally (`:78`).
  - The flat records assert refcount 1 only `if(managed)` (`:70`, `:75`). That is vacuous for the baseline, where those strings are raw, and live for the candidate.
  - There is existing precedent for refcount-1-after-close in `test_eval_value_journal.c:97`.
- **Shared array identity.** `items` is the same pointer before and after close (`:64`, `:80`). A write through the host array is visible through the record (`:81`).

## Does recursive release preserve borrowed array custody?

Yes, in this control.
- `release_record` (`:31-40`) recurses into `VAL_STRUCT` fields and has no `VAL_ARRAY` branch, so it never frees the array. The host frees it exactly once at `:82`, after the release.
- The interpreter side follows `call_function`'s stated rule that unregistered caller inputs stay borrowed (`eval.c:7778-7779`).
- A host `create_array` is not registered: `env_register_shadow_array` is only reached from interpreter-constructed arrays (`env.c:650`), and `env_shadow_array_disown` is a no-op for a missing entry (`env.c:644-645`).
- Both carrier-tracking sites in `env.c` (`:1475`, `:1799`) are struct-only, so the carrier never adopts the host array.
- In carrier export, an unowned `int` array is skipped as validated caller storage (`carrier_values.c:309-314`).
- Don't substitute `release_cross_value` from `test_eval_cross_environment.c`. It frees arrays and would break this.

## Gaps that remain

1. **No direct ownership assertions on the child or the array.** The control only asserts `!env_journal_owns` on the `Box` root (`:63`). If the child export were missed, the failure would show up only as a refcount or use-after-free read, which is unreliable without a sanitizer. Adding `!env_journal_owns(ctx.env, <child>)` and `!env_owns_shadow_array(ctx.env, <items>)` before `run_ctx_free` would check this directly. Both are vacuous in carrier mode.
2. **Child callable and string pointers are never compared against the other escaped roots.** Independence is shown only indirectly, by the post-close reads, the refcount and the balanced metadata.
3. **Spread, union and an `if`-nested literal are still not covered.**
4. **The final zero-GC assertion is still vacuous**, because `gc_shutdown()` runs first (`:88-89`). The printed survivor counts remain the real signal.

## Concrete build hazard (`nested-escape-control.mk`)

`__fresh_nested_controls` has no prerequisites (`:3`) and only links.
- It silently reuses `carrier-values-metadata.o`, `baseline-eval.o`, the `obj/` objects and the runtime objects from the earlier `__fresh_controls` build.
- For the normal profile that works only if those objects still exist and are current. A running or finished bootstrap that cleans or rebuilds `obj/` could change that. Check before building.
- **For a strict-SAN profile this is the blocker.** The reused objects would be non-sanitizer builds. The link may succeed with a mixed binary or fail, and neither would be a meaningful SAN result.
- The fixed output names (`nested-control-baseline`, `-candidate`, `carrier-values-metadata.o`, `baseline-eval.o`) are shared between profiles, so a second profile would overwrite the first.

A safe arrangement:
- Make the nested target depend on `__fresh_controls`, so the same `CFLAGS` rebuild everything.
- Give each profile its own copy of the control directory and its own `OBJ_DIR`.
- Run the profiles sequentially, with a source and binary hash check around each.

## Risks to expect on the first run

- **Baseline first.** If `escape_box` fails to type-check (passing a parameter array on to `nested`) or the interpreter copies the array, `:64` fails identically in both builds. That is a harness assumption, not a candidate finding. Run the baseline binary first and read its result before the candidate.
- **SAN triage.** A sanitizer report in an original path (including the known `#1213` store, which the carrier lane blanks) is a finding to triage. It should not be retried until it passes.
- **Counts differ from V4.** The new fixture adds records, so the printed counts are not comparable to the V4 numbers. Compare only the new baseline and candidate binaries.

The control source, original tests, assertions and deadlines are untouched, and `#1213` stays open.
