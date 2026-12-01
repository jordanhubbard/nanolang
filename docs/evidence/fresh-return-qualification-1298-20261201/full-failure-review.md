Actual Claude static review, session `b1dccb61-6f55-44e9-b98e-2f02d84d7616`. No execution claim follows from static review.

# Assessment: publishing only to draft PR #1297 as an investigation

**I found no concrete source or correctness blocker to publishing this source only to draft PR #1297 for unchanged Linux/Darwin CI, provided the failure is kept on the record and nothing claims `#1298` is fixed.** The local original gate failed, and that stays a failure. What follows is read-only analysis of the files you named plus `tests/test_native_shadow_emitter.py` and the `main.c` message site.

## What the evidence says

- **The original emitter gate failed, and it stands.**
  - `qualification-state.json` shows `original-native-suites` with exit 2 and `failed_phase: original-native-suites`.
  - The 36 native tests passed (`Ran 36 tests in 40.240s`, `OK`).
  - `test-native-shadow-emitter` then errored in `setUpClass` with `nanoc_c exited 1 … I stopped shadow execution after 10 seconds.`, and `Ran 0 tests in 72.753s`.
  - The 12 methods never ran. That is not a pass and not an infrastructure excuse.
  - `bootstrap3` passed in 1467.9 s, and the C seed hash `b8b23836…` is unchanged across all three commands.
- **`setUpClass` compiles two emitters.** It loops over `nanoc_c` and `nanoc_stage2` (`test_native_shadow_emitter.py:20-26`). It failed on the first, so the `nanoc_stage2` emitter setup has never run for this candidate.
- **The diagnostic is a different state, not a rerun of the gate.**
  - It completed in 23.13 s whole-command, with 1139 shadows finishing in 5.688 s (5.87455 s to reap) under a 60 s cap.
  - It ran on the same image with the cache unchanged, and `guard.json` confirms `identity_count` 4823 and `cache_files` 2240 before and after.
  - `invocation.json` records `cache_context: "Existing retained profile source cache, not cold"`, 1 run, the 10 s release value only as `original_release_shadow_seconds`, and a pre-run load average of 9.5/14.9/16.9.
  - The failing `nanoc_c` invocation took about 72.7 s wall by itself, roughly three times the diagnostic's whole command. That suggests the whole pipeline was slower in that run, not only the shadow phase. This is an inference, because `qualification-state.json` records neither cache state nor load for the failing run.
- **Margin.** 5.69 s against the 10 s cap is about 1.76 times. That is a single warm-cache sample on one host. It does not show compliance, and it does not support further optimization work.
- **Your environment comparison.** Identical Make child environments mean there is no demonstrated configuration cause, so I would not propose one.

## Why this is not a source blocker

- **The eval diff itself:** my earlier review found no ownership or lifetime defect. The ownership suites passed under strict SAN, the nested controls passed in normal and strict SAN, and the 36 native tests and `bootstrap3` pass.
- **The failure mode:** it is a deadline miss on a shadow phase that completed later on the same image. The candidate reduces allocations and I see no mechanism for it to slow the shadow phase. I also have no same-state baseline measurement, so I cannot claim it is neutral either.
- **CI is the proportionate next evidence.** The hosted workflow will exercise a cold checkout, which is the condition the local warm-cache sample does not cover. Its admission rule (20 GiB plus 10 percent, never run on this candidate) is a separate resource question, not a source one.

## Missing bounded evidence

None of this blocks publishing; it is what would let the CI result be read properly.
1. **Cache state during the failed run.** The mtimes of `obj/module_cache` entries relative to the failed command window would show whether that run was populating a cold cache. This is a read-only check on retained artifacts.
2. **Load during the failed run.** Nothing in the retained records captures it.
3. **A paired baseline in CI.** Record the emitter-setup seconds for the PR's prior head and for the candidate in the same workflow. That is the only way to read an improvement or regression from a single hosted run.
4. **`nanoc_stage2` emitter setup.** It has not run locally, so CI must be the first to show it passes.

## Conditions on the publication itself

- **Pre-image check.** Confirm the PR branch's pre-image `src/eval.c` and `Makefile.gnu` equal faeddf, and that the post-apply hashes match the binding (`604ef187…`, `fb2e22fb…`, `ac67e39b…`). Otherwise the exact-source claim fails.
- **PR text.**
  - State that the local original gate failed (10 s, 0 of 12 methods).
  - State that `#1298` stays open and the 5.69 s sample is diagnostic only.
  - State that the affected eval and carrier siblings, such as `test-eval-carrier-active-roots` whose fixture has top-level literal returns, are pending local work with no claims made.
- **Pending siblings.** If CI is the first to run them and one fails, treat that as a correctness finding to triage, not something to retry until green.
- **Acceptance.** Require every unchanged CI job to pass before any acceptance claim. Nothing here closes `#1298`, `#1213`, or a SAN, platform or release gate.
