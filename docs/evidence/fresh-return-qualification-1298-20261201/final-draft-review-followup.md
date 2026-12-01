Actual Claude static review, session `b1dccb61-6f55-44e9-b98e-2f02d84d7616`. I preserve the initial missing-input refusal and the completed review separately.

# Review of the final 4-file draft patch

**No concrete blocker to first draft-source CI publication.** I read `final-draft.patch`, `final-draft-binding.json` and the current worktree copy of `.github/workflows/parser-ownership.yml`. I did not run anything, and this is not a merge or release acceptance. The local full emitter-setup failure (10 s, 0 of 12) stays on record and `#1298` stays open.

## The `eval.c` and test hunks

- **`eval.c`.** The hunk is unchanged from the reviewed candidate (sha256 `604ef187…`). The enclosing function is `eval_evaluated_call` (the earlier diff header didn't name it). The patch is git-format, with preimage blob `fb53006971e` and postimage `c9a8f991206`.
- **Test file.** The patch adds the same 101-line test as before. The only change is the header comment, which now reads "this carrier lane excludes string-field replacement". That is accurate for the blanked stores, and `#1213` is still named.

## The `Makefile.gnu` hunk

- **New object rule.** It adds `src/eval/carrier_values.h` and `src/eval/carrier_heap.h` as prerequisites, so edits to those headers rebuild the carrier destructor object. I did not check that both headers exist; make would stop with "No rule to make target" if one were missing. You report the public target passes, which implies they do.
- **Target and link line.** The target and link line are the same as in the earlier proposal.

## The workflow step (`.github/workflows/parser-ownership.yml:161-169`)

- **Placement and command.** It is a separate step after the storage step and before verification. The command and `set -o pipefail` match the sibling steps, so a failing make fails the step through the `tee` pipeline. `timeout-minutes: 10` is the same as the others.
- **Triggers.** The existing path filters already cover the new files: `tests/test_eval*.c` (`:11`, `:27`), `src/eval.c` and `Makefile.gnu`. The PR event will run it. The checkout pins `github.event.pull_request.head.sha` (`:61`), so CI tests the PR head source and not the merge ref.
- **Verification.**
  - The new check (`:193-196`) parses the `{"carrier":` rows and asserts `[0,1]`. The printed rows are valid JSON, so `json.loads` works.
  - It also asserts that no ASan or UBSan message appears in the log.
  - It is a lighter check than the other steps' content assertions. It does not look for the per-lane completion lines or `escaped_string_managed`. The test's own `ASSERT`s plus the exit status carry the correctness checking. I would leave it as is rather than change source that has already passed locally.
- **Images and retention.**
  - `obj/test_eval_fresh_record_returns` is added to the image loop (`:202`) with the same ASan/UBSan marker assertion, and to the artifact paths (`:227`).
  - Artifact upload is `if: always()` with `if-no-files-found: error`, so a failed step still uploads its log.
  - The `.log` path exists because the first step creates the directory (`:78`).
- **Unchanged parts.** The matrix (`:49-53`), the original execution steps (`:120-160`) and their timeouts are untouched, matching your parsed-YAML comparison.

## Binding file

It records post-apply sha256 for all four files: `eval.c`, `Makefile.gnu` (`fa8701f3…`), the test (`822e7884…`) and the workflow (`ce818a4f…`). It flags `draft_only` true, `release_accepted` false and the local failure true. It has no patch hash and no preimage hashes, and `production_worktree_edited` is absent, which fits your correction that the worktree is edited.

## Things to know before and after pushing

These are not blockers.
1. **The patch is a record, not the publication source.** The last file's section has no `diff --git` header (`:101`), so it is mixed-format. Publish from the worktree and confirm the committed content hashes match the binding.
2. **Workflow-file push mechanics.** Pushing a change under `.github/workflows` over token-based auth needs the `workflow` scope. Over SSH it does not apply. A rejection there is a mechanics issue, not a source one.
3. **The existing admission step can refuse before any test runs.** It requires at least 20 GiB and 10 percent free on three paths (`:87`) and `github-hosted`. It has never run this candidate, and a refusal at that step is infrastructure, not a test result. Don't alter it to get a green run.
4. **Never run locally:** clang and Apple clang compilation under `-Wall -Wextra -Werror` (the local compiler is `/usr/bin/cc`), and the `xcode-27` runner. Those jobs will be the first evidence, and their failures are real findings to triage.
5. **Unexamined repo hygiene scripts.** I did not check whether any other script enumerates Makefile test targets or workflow paths. CI will show it.
6. **PR text.** It should record the failed local emitter gate, `#1298` open, `#1213` unfixed, and no acceptance claim. Require every unchanged CI job to pass before any acceptance.
