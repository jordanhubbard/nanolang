**Audit result: the headline numbers and the bounded four-profile comparison hold up, with a few overclaims and reader blockers to fix before adoption.** I read the files only. I ran nothing and there is no new runtime claim. I had no shell, so I could not run `git diff` to check the "1e8 differs from 24a only in retained evidence" statement.

## What checks out
- **Totals:** archive bytes sum to 10,044,094 + 18,787,450 + 22,183,072 + 13,579,024 = 64,593,640. Members are 46 + 47 + 47 + 46 = 186. Source guards are 17,097 × 4 = 68,388.
- **Archive identity:** each readback `archive_sha256` and size equals the digest and `size_in_bytes` in `fixture-artifacts-api.json`. All four artifacts are not expired and belong to run 46945511128 at head 24a.
- **Jobs:** all four jobs in `fixture-jobs-api.json` have `run_id` 46945511128, head 24a, and conclusion success. The run conclusion is success.
- **Commands and bounds:** each archive has 9 commands (3 roles × build-control, control, original-components), which gives 36. They all exit 0 and use `-j2`, with timeouts of 600, 60 and 600 seconds. Each original-components row carries the same 21 targets, and the `CC=` and sanitizer flags match the profile.
- **Allocation counts:** every profile reports 3032 for baseline and disabled and 1095 for candidate. The doc calls this a hooked malloc count and says it is not CPU time or speedup, so that is honest. The `elapsed_seconds` fields are still in the readbacks, and candidate control runs longer (0.87 s against 0.26 s on gcc-san).

## Concrete overclaims and blockers
1. **"Preserves original assertions" is a hard-coded flag.** `scripts/qualify_private_record_storage.py:85-86` sets `original_assertions_preserved=True` as a literal. The reader only re-asserts that flag and checks `git diff --numstat` shows 0 deleted lines for `tests/test_eval.c`. Zero deletions shows no line was removed. It does not show the added parent assertions leave the original control flow, the 512-byte capture, or the exit/read/truncation checks intact. The doc should say "no original line deleted", or a reviewer should diff the added hunks.
2. **"Strict sanitizer settings stay intact" is not reader-verified.** `commands.json` rows have no environment field, so `ASAN_OPTIONS`/`UBSAN_OPTIONS` are not archived. Only the compile flags are visible, and they include `-fno-sanitize-recover=all`.
3. **Runtime control rows are over-described.** The reader parses only these:
   - the `storage_case` count
   - the allocation refusals
   - `full_page_reentry`
   - the two partial-detach orders
   - the poison control
   - the completion sentinel
   - the `use-after-poison` text in the san candidate's expected-poison stderr

   Public constructors, empty/large fallback, copy independence, shared clear orders, C export survival, nested STRING/callable history and carrier exclusion are asserted only inside the fixture. The reader does not check them, so the phrase "parsed runtime control rows" covers less than the doc implies. Likewise, only `test-eval` is checked for its "All eval tests passed!" line; the other 20 targets rest on `make` exit 0.
4. **"Independent" is partly circular.** The 21 targets are checked against `TARGETS` in the candidate's own qualifier script. They are not checked against the original workflow or Makefile cohort. `sources-before.json` is also written by the workflow itself, and the same 17,097 files are re-hashed in each of the four archives. That makes 68,388 comparisons, not 68k distinct files.
5. **"Baseline" and "original" mean the PR base, not main.** The base is 2332535 on `work/5.1-fresh-call-arguments-1298-20261202`. The baseline role also receives the overlaid `test_eval.c` and the new control fixture. The doc says the overlay is not an unchanged-test claim, but it never says the baseline is the stacked parent tip.
6. **Role asymmetry is unstated.** Candidate builds in the live checkout (`.../nanolang`). Baseline and disabled build in `.test_output/private-storage-*` copies. Only the candidate archive carries `preparation-objects-candidate`. This is fine for the claims made, but a reader will wonder.
7. **Image checks are weak in places.** The reader checks `__asan_init` presence or absence. The poison symbols are checked only for the san candidate. Normal-profile absence would pass vacuously on a stripped image. Image-level difference between baseline and candidate relies on the runtime `private` field, not on symbols.
8. **Artifact listing mismatch.** `fixture-artifacts-api.json` has `total_count` 8, which is four private-record archives plus four `capture-assembler-storage-*` artifacts. The doc says "all four" without explaining the other four.
9. **Artifact-to-run binding is manual.** `read-component.py` checks `workflow_run.head_sha` and the head embedded in the artifact name. It never checks the artifact's run id, so run 46945511128 is bound only by the API records and the prose.
10. **Wording and scope:**
    - "Strict SAN" should be defined.
    - Everything is Linux x86-64 only. Darwin is pending, but the first paragraph does not say so.
    - Source reviews 3e5c1d14 and ac5f5bcf are cited with no retained artifact in what I read.

## Pending platform run
`original-platform-run-api.json` shows run 46946908782 as `in_progress`. In `original-platform-jobs-api.json` the xcode-27 bootstrap job is mid-step at "Install Darwin dependencies" with later steps pending, and the other three jobs are present. "Confirmed live" is only a point-in-time snapshot, and `QUALIFIED-COMPONENT.md` should carry that timestamp so it does not go stale. This is not acceptance and the doc correctly says so.

## Verdict
The component comparison is supported as "four Linux profiles, source-bound, selected 21-target cohort, allocation-hook counts only". Items 1–3 should be reworded before adoption, and 5, 6 and 8 should be added as reader notes.
