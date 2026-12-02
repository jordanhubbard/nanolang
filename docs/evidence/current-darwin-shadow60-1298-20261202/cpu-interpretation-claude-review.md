# Review: CPU evidence interpretation and `read-currentcpu.py`

This is a read-only review of the code and readback you pasted. I ran nothing. Numbers I derive below come from your readback.

## Verdict

The narrow claim holds: two interior live-child CPU windows, plus Apple stack samples, from a run whose original validation and job both stay FAILED. I found no unsafe silent deletion. The six rows are named, preserved, and tied to checks that look sound. The defects are mainly over-readable output fields, a post-hoc acceptance rule that should be labelled as such, and a few missing assertions.

## Interpretation: what is solid

- **The projection cannot change the window numbers.** Every excluded row has `before_ns >= flush-end`, which is after `dispatch-returned`. Window membership needs `after_ns <= end`, so those rows could never have entered either interval. You can state this as a result. Better, assert it: compute the windows from the raw rows with failed rows merely skipped, and require equality with the validator's output.
- **The exit evidence is strong.** All six rows share `exit_absolute = 12210663965`, with the same `start_absolute` and constant user/system totals.
- **The exit lands right after the child finishes.** Using the constant offset between `before_absolute` and `before_ns` (about 909,048,6xx ns, stable to under 1 µs across a good row and a bad row), the exit falls about 112 µs after `dispatch-returned`. That is roughly 24 µs after `flush-end`. It is also about 3.2 ms after the last good read finished.
- **Your reader doesn't use that cross-clock check.** It would be the best corroboration. Add it with an explicit uncertainty bound.

## Defects and overclaims

1. **Post-hoc criterion.** The original validator deliberately rejects a failed read that precedes the kqueue exit row in file order. Your reader replaces that rule with `exit_absolute <= before_absolute`, a rule chosen after seeing the failure. Say so in the output, for example `acceptance_rule: "post-hoc, defined after original validation failed"`. Also report the file positions of the excluded rows versus the `process-event` and `end` rows.
2. **Unexplained kqueue lag.** The failed reads run about 81 ms past the kernel exit time before the collector records its exit event. Nothing in the reader explains why. Print the `process-event` row and its timing. Don't hide this behind the rusage field.
3. **Missing assertion that every accepted read was live.** The "live-child" claim needs `exit_absolute == 0` and `zombie == false` on all 2044 good rows. Neither your reader nor `validate` asserts it. The first and last rows happen to satisfy it.
4. **Other missing tail assertions:**
   - `exit_absolute > max(good.after_absolute)`.
   - Bad rows' user and system times are constant and at least the last good row's.
   - Bad rows are in file order and contiguous at the end of the sample rows.
5. **Misleading counts in `cpu_readback`.**
   - `samples: 2044` and `usable_samples: 2044` describe the projection, not the raw file. Add `raw_samples: 2050`, `excluded: 6`, and a `projection_rule` string inside `cpu_readback`, so the extracted JSON qualifies itself.
   - `aggregate_success: True` is hard-coded. It sits next to a failed job and will be misread. Derive it from exit 0 plus report value 1139, or rename it to `command_exit0_and_report_1139`.
6. **Stack-window coverage.** `sample 8 10` covers only the first 8 s of the 15.8 s window and the first 8 s of the 10.1 s window. The Apple stacks are partial coverage, not whole-window coverage. Record the requested and actual coverage, and check that the sample text shows it completed. The current check is only a header and call-graph regex.
7. **Cadence gaps.** The reader checks no maximum inter-sample gap inside the windows. A stall between samples would be invisible in the CPU deltas. Report the maximum gap. About 12.7 ms average cadence is expected.
8. **Descendants.** `descendants_cpu_included is False` is a declared limit, not a measurement. Window CPU is therefore a lower bound on work attributable to the step.
9. **Tautological check.** The tick-to-seconds assertion in `read()` reuses the validator's own formula. It only confirms consistency, not independent correctness.
10. **Helper stderr and stdout not inspected.** Check that `cpu-helper.stderr` is empty and that the helper's stdout is as expected.
11. **Reader exit code.** A zero exit code reads as success next to a failed job. Add a top-level `accepted_scope` list and a `not_accepted` list (whole job, original 10 s, native, platform, release).
12. **Pinning is incomplete.** The reader, the three API JSON files, and the ROADMAP change are untracked or modified in the worktree. "Pinned" means nothing until they are committed. Commit them, record the reader's blob hash, and keep any ROADMAP edit from ticking items.

## Acceptable as designed

- Executing only `save` and `validate`, extracted by AST from the observer commit's adapter, and confirming the artifact copy is byte-identical.
- Doing the projection in a temporary directory, leaving the original raw files untouched.
- Hard-failing if `bad` is empty, so the reader can't be reused to wave through other runs.
- Preserving the exact original validation error as an equality check.

## Acceptance wording I'd endorse

> Accepted only: for run 46844944025, child pid 13580, two contained windows (dispatch-start→report-start, report-returned→dispatch-returned) have child-only cumulative CPU deltas from 2044 live bracketed reads, plus 8-second Apple samples at the start of each window. Excluded: six post-exit BSD-ESRCH rows, retained raw. The original validator and the job remain FAILED.

Nothing beyond that (original-10, native, platform, release, descendants, full-window stacks) is accepted.
