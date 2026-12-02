I reviewed this from the text only: nothing was run, and I don't have the `eval.c`, `gc.c` or `main.c` sources. Everything marked "verify" depends on code I can't see.

## Likely defects (fix before running)

1. **Unguarded `node->as.call.args[i]`.** The new code dereferences `node` and `args[i]` before any of the original guards (`origins`, `checked_function_name`). The `origins &&` test suggests this function has callers where `origins` is NULL. Those may be builtin callbacks, higher-order calls or shadow dispatch, where `node` may be NULL, not `AST_CALL`, or have fewer args than `param_count`. Add `node && node->type == AST_CALL && i < node->as.call.arg_count` before the access. Without it the diagnostic can crash or misread the union, which would break the "semantics unchanged" claim.

2. **The `managed_allocations >= string_parameters` assertion is not an invariant.** `env_define_string_copy` may skip allocation for empty or unmanaged strings. The assertion runs before `literal-census.json` is saved, so a spurious failure discards the result. Keep only `eligible <= literal <= string_params`, and record `managed` without asserting on it.

3. **Census line parsing is fragile.** Phase events are found with `find` plus `raw_decode`. The census line uses `splitlines()` with `startswith`. If any stderr output before it lacks a trailing newline, the census is glued onto that line and `len(census)==1` fails. Parse it the same way as the phase events.

4. **A zero or low result can't be interpreted.** `eligible_literals` is a conjunction of about ten guards. If literals are interned or not GC-managed, or `ref_count != 1`, the count is 0, and that could wrongly justify skipping the optimization. Add per-guard reject counters: not managed, refcount ≠ 1, ENV_STRING_BOUND set, carrier on, owner mismatch, `func_expr`, extern, async. Also record how many literal parameters have `ref_count == 1` at all.

## Population and phase boundary

- **Window:** reset at `dispatch-start` and emit at `report-start` covers only the pre-report window. If the 1139 selected tests execute inside the report call (`report-start` to `report-returned`), the census misses most evaluation. If #1298's expensive "setup" ends before `report-start`, this window is right. State that in the output field names, for example `window: dispatch-start..report-start`, and don't call it the whole run.
- **`maximum_managed_allocation_fraction_saved`:** this is a ratio of allocation counts across all object kinds (arrays, structs and so on). It says nothing about bytes or time. Rename it to something like `eligible_copy_fraction_of_window_allocations`.
- **Other allocators:** `gc.c` has one anchor, "Return pointer to object". Verify that `gc_alloc_*`, `gc_strdup`, realloc and array paths all go through it. Verify the `++` sits after any registry-insert or failure return. Otherwise the denominator is undercounted.
- **Threads:** the counters are plain `unsigned long long`. That's fine if the child is single-threaded. Async functions are excluded from the eligible count but not from `string_parameters`.

## Linkage and build

- **Linkage:** the symbols are consistent. `nano_diag_gc_allocations` is defined once in `gc.c` as a non-static global, `eval.c` declares it `extern`, and the block-scope extern in `main.c` is fine. Two things to verify:
  - No other target links `eval.c` without `gc.c`.
  - The extra `gc.c` global doesn't leak into the runtime archives. Only `bin/nanoc_c` is rebuilt, so the archives should stay original.
- **Headers in `eval.c`:** a syntax-only pass may not prove that `GCHeader`, `gc_get_header`, `GC_FLAG_ENV_STRING_BOUND` and `getpid` (`<unistd.h>`) resolve in the real build. Make the build log or a `-fsyntax-only` run with the real flags the evidence. The workflow already tees `observer-build.log`.
- **Rebuild side effects:** `make bin/nanoc_c` could regenerate other providers. The `PYPROVIDERS` check catches that, but only after the build. That is acceptable, since it fails closed.
- **Timing perturbation:** `gc_is_managed` is likely a hash lookup per literal parameter. That's fine for counting, but `elapsed_seconds` and the phase intervals from this binary must not be compared with the original binary's timings. The workflow's wording already says so.

## Source guards and scripting (mostly sound)

- **Guards that hold:**
  - The pre-edit sha256 check on all three files.
  - The `count == 1` anchors.
  - The reverse-normalization equality.
  - `git diff --name-only` equals the three files.
  - The distinct seed digest versus the retained seed.
  - The provider digests for everything except `nanoc_c`.
- **Not behavioral evidence:** the retained seed is only hash-compared, never run. "Restored for comparison" is therefore provenance, not behavioral comparison. Say so in the README.
- **Artifact upload:** `if: always()` with `if-no-files-found: error` will fail the upload step noisily if an early step aborts before `bin/` is populated. That's cosmetic.
- **`run.py` observe step:** it is consistent with the stated constraints.
  - `NANO_SHADOW_TIMEOUT_SECONDS=60` is injected only into the child environment.
  - The 10-second pre-assertion is on the ambient value.
  - Identity hashes are checked before and after.
  - The 10-minute step timeout exceeds the 300-second command bound.

## Recommendation

Fix #1 first, since it's the only item that threatens the "semantics unchanged" claim. Fixes #2 to #4 take a few lines each. Then run it.

I add an explicit AST_CALL/argument bound check before the diagnostic inspects the literal, retain six first-rejection counters and require their sum plus eligible to equal literal parameters. I parse the census with the same raw JSON scan as the phase events, drop the cross-population string-parameter versus all-GC assertion, and name the fraction/window explicitly as a count ratio. Source inspection confirms reset occurs immediately before dispatch, shadow execution loops before report-start, successful gc_alloc increments only after its registry and accounting, and create_string calls gc_alloc_string/gc_alloc even for empty text. The count is not a byte or CPU fraction. The distinct source clone is syntax-checked with Werror, reverse-normalized to the exact originals, and never executed locally. Provider images are rechecked after the hosted rebuild.
