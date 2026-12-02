**Verdict:** the no-go follows from the numbers. The receipt supports a narrower claim than "borrowing has little opportunity", and a few gaps affect how far it can be read.

## What holds

- The arithmetic is consistent. 95,655 + 447,186 (body_shape) + 52,965 (expression) = 595,806. The cell fraction is 7,651,630 / 45,201,829 = 16.93%.
- The rule is an AND of two conditions. The binding count passes (≥1000) and the cell fraction fails (<25%), so the result is no-go.
- Reaching 25% would need about 11.30M eligible cells, roughly 3.65M (+48%) more than counted. A small counting error cannot flip the result.
- The reader parses the raw `command.stderr` events rather than trusting only the summary. It also checks the pid and parent relationships, monotonic clocks, the deadline, the single census event, and the per-row sums.
- It cross-checks the control matrix: 34 unique rows, which is (9 positive + 8 negative) × 2 carriers.

## Flaws that affect interpretation

1. **The deciding metric has no control.** The threshold is on direct field cells, but the reader asserts only `calls` and `eligible` per control. Nothing checks per-control `cells` or `eligible_cells`. What counts as a "direct field cell" is unvalidated for the number that decides the outcome. If the control rows carry cell counts, assert them.

2. **The controls do not show which refusal reason fired.** Negative controls check only `eligible == 0`. Positive controls cover single-call, tiny shapes, carrier 0 only.
   - `body_shape` accounts for 75% of bindings (447,186 / 595,806), and no control proves it refuses for the right reason.
   - Seven of nine refusal counters are exactly 0 over 595,806 bindings. Either the workload never triggers them or they are not wired. The sum identity cannot tell these cases apart, and misattribution into `body_shape` would pass it.
   - The no-go is therefore "this exact eligibility selector admits 16.9% of cells in this workload". It is not a claim about read-only parameters in general.

3. **The controls are not tied to the measured binaries.** Control rows carry no image hash or pid, and `controls.log` is only checked structurally. The readback does not prove those 34 rows came from the same `nanoc_c`/`nano_vm` images that produced the census.

4. **Binary-to-source provenance is only asserted.** The ELF hashes are compared to the artifact's own `identities-before/after.json`, which the artifact supplies itself. Sources are verified against git, but nothing links the binaries to those sources.
   - The reader takes `source_names` from the artifact's own manifest and silently drops anything outside `cwd`. It never checks that the manifest covers what was executed.
   - Your noted limit, that external tool bytes are not retained, is part of this same gap.

5. **The population is not audited.** The reader asserts `1139` at `report-start` and hard-codes it in the output. It never compares 1139 against the repo's shadow inventory, nor checks that all 1139 completed and passed. Only `dispatch-returned == 1` and exit 0 are checked.
   - Without that, "selected" could mean a biased subset.
   - The run used a 60s deadline against the original 10s. You disclosed this, but it also means the census describes the shadow workload only.

6. **The threshold is not bound by the receipt.** `>=1000` and `.25` are hard-coded in the reader. Nothing shows the threshold commit or issue comment predates the run's `created_at`. Without a link to that artifact, "prospective" is not verifiable from the receipt.

7. **The reader's own negative controls are weak.** There are three, all reporting a bare `AssertionError`.
   - They don't show which assertion fired. A missing file would pass the same way.
   - Missing controls: tampered `go_to_implementation`, a changed threshold fraction, a modified ELF byte, a source-blob mismatch, and a dropped control row.

8. **Earlier failures are not yet preserved in git.** `second-controls.log` and `third-controls.log` are untracked. Commit them, and ideally reference their hashes in the receipt, before claiming the failures are preserved.

9. **Minor.**
   - `eligible_fraction` in the readback is the cell fraction. The binding fraction is 16.05%. Rename the field to avoid confusion.
   - The reader does not assert the refusal key set equals the expected nine.

## Claims to state

- The measured eligible cell fraction is 16.93% against a prospective 25% threshold, so this candidate stops.
- This applies to the selector as implemented, on the 1139-shadow workload at 60s.
- No speedup, original-10s, sanitizer, Darwin or release claim is made.

Fixing items 1, 3 and 8 would tighten the receipt most. None of them changes the no-go.

I reviewed only the pasted files and the git status. I did not open the artifact or rerun the reader.
