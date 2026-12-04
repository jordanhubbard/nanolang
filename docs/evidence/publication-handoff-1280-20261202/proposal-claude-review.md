**Verdict:** The design is sound in outline and I would implement it with the changes below. As proposed, it contains one narrow waiver and one risk of presenting self-attestation as evidence. I reviewed only the pasted classifier and shell. I did not open `check_scope.py`, the repo, or the live state, and I executed nothing.

## What the design waives

- **The root exemption is a waiver.** It exempts #976 from the classifier for the publication action. That is what #1280 authorizes, so it's acceptable, but only if it is exactly scoped:
  - The exemption applies to one issue number, with title and body hashes bound in the handoff.
  - The issue must still be open. If #976 is already closed, refuse, since #1280 forbids early closure.
  - `blocks_release` stays unchanged. The entry point calls `blockers()` and requires the result to be exactly `[issue #976]`.
  - The entry point never closes the root and never accepts an ignore list.
- **Passed review fields are the same author's claim.** Your schema can't enforce reviewer independence. A `reviewed: passed` plus an "independent-review report" written by the implementing agent is a self-attestation. Name the field `reviewer_report`, not `independent`. Have the receipt say "evidence structurally consistent; semantic review attested, not verified".

## Make as much as possible machine-verified

Split the gates in the schema into two kinds.

- **`machine` gates.**
  - These cover platform, sanitizer, bootstrap, integration and CI, which are hosted.
  - Each maps to named check runs. The script verifies success on the candidate SHA and does not accept a claim.
- **`attested` gates.**
  - These cover corpus, documentation and presentation.
  - Their evidence is a file in the candidate tree. Read it with `git cat-file` at the candidate commit, never the working tree. Verify its sha256, reject `..` paths and symlinks, and mark it "attested" in the receipt.

Commitment IDs are compared as exact set equality against the IDs derived from the plan. Missing, extra and duplicate IDs all refuse.

**Circularity.** A commit can't contain a handoff that names its own hash. The handoff must be an external file, and evidence must already be in the candidate tree. Record the handoff digest in the receipt.

**Parsing.** Use `python3 -I`, a strict JSON loader that rejects duplicate keys, NaN, unknown keys and oversized input, and `type(x) is int` as you already do.

## CI completeness (most likely source of a wrong "green")

- **Required contexts.**
  - Derive them from both classic branch protection and the rulesets API, paginated.
  - If either is unreadable, refuse.
  - If the required set is empty, refuse. A vacuous pass is a waiver.
- **Required checks must run on the candidate.**
  - Required contexts are normally enforced on PR heads, not on the squash/merge commit.
  - The candidate main SHA may have no run for them, for example `pull_request`-only workflows or path filters.
  - Fail closed. The fix is to qualify via `workflow_dispatch` or push on the exact SHA, never to relax the check.
  - Surface this early, since it will otherwise tempt a bypass.
- **Check data on the exact SHA.**
  - Use check-runs, commit statuses and check-suites, all paginated, comparing retrieved count to `total_count`.
  - Take the latest run per (name, app) and handle reruns both ways. An old failure followed by a new success passes; an old success followed by a new failure refuses.
  - A suite that is queued or has zero runs counts as pending.
- **Conclusions.**
  - A required check passes only on `success`.
  - Non-required `skipped` should be decided explicitly and tested. Everything else non-success refuses.
- **Gate mapping.** Every `machine` gate's check names must be in the required set or explicitly listed as extra checks to verify. They must not be free text.

## Candidate identity and races

- **Identity.**
  - Use the full SHA.
  - Local HEAD must be an attached `main`, clean, and equal to a fresh remote main from `ls-remote` or the API, not a stale tracking ref.
  - Version must match `src/version.h`, `package.json` and CHANGELOG, read from the candidate blob. Accept a strict `X.Y.Z` only.
  - Resolve the repo from origin and compare it to `gh repo view` and the handoff. Scrub or refuse `GH_REPO`, `GH_HOST` and `GIT_*` environment overrides.
- **Revalidation.**
  - Do the full validation twice, once up front and again immediately before the tag push.
  - Compare issue/PR number sets plus body hashes, the main SHA, and check state.
  - A TOCTOU window remains and can't be closed. Post-publication verification should re-snapshot scope and record it in the receipt. Don't claim atomicity.
  - Also require the handoff's own PR to be merged. An open PR blocks.
- **Notes.**
  - Read the notes once, hash them, copy them to a `mktemp -d` file with mode 0600, and re-hash before `gh release create`.
  - Don't reuse the fixed `/tmp/release_notes.md` from the existing script.
  - Define byte comparison for the published body. GitHub normalizes some whitespace, so state which normalization you apply.

## Crash recovery

Treat recovery as a state machine over observable state.

| State | Action |
|---|---|
| no tag, no release | create the tag, then the release |
| local tag only, matching | push it |
| remote tag matching | skip to release |
| release matching | verify and emit receipt |

- **Matching tag.** It is annotated and its peeled commit equals the candidate. Don't recreate it. A re-created annotated tag has a different object hash, so match on the peeled target.
- **Matching release.** `tag_name`, target, name and normalized body are equal, and it is neither draft nor prerelease.
- **Refuse.** A lightweight tag, a tag at another commit, or a draft or mismatched release all refuse. Never edit or delete.
- **Absence.** Only a real 404 or an `ls-remote` clean empty means "absent". Any other API or network error refuses.
- **Commands.**
  - Tag with `git tag -a vX <full-sha>`.
  - Push the explicit refspec `refs/tags/vX:refs/tags/vX` with no force and no `+`.
  - Atomicity comes from the remote refusing a conflicting ref. A local lockfile does not protect against another fleet host.
- **Receipt.** Write it atomically. If the receipt write fails after publication, a rerun is idempotent and emits it.

## Shell hazards in the existing script

- `ARG=${1:-patch}` means `--publish-handoff` with a missing FILE, or a typo'd flag, falls into a real patch release. Dispatch before `check_prerequisites`. Treat the flag with a missing FILE, or combined with any bump argument, as a hard error.
- Keep the shell thin and `exec` a Python controller.
- Add a verify-only mode, `--verify-handoff FILE`, which shares the validation path and does nothing outward. It gives the release agent a safe replay and costs almost nothing.

## Test additions beyond your list

- Missing `--publish-handoff` FILE does not bump.
- The root is closed, or its body was edited.
- Duplicate or unknown JSON keys, an evidence path with `..`, a symlink, or a blob digest mismatch.
- Zero required contexts, or a required context missing on the SHA.
- A ruleset API 403.
- The rerun orderings above.
- A suite with no runs.
- Main moves between the first and second validation. A new issue appears between them. Notes bytes change on disk between validation and publish.
- A 404 versus a 500 from the fake `gh`.
- A local tag at the wrong commit, a lightweight remote tag, and a draft release.
- Fakes record argv and fail on any unexpected call. Assert no `--force`, `+refspec`, delete, or `release edit`. Run with PATH scoped to the fakes and no token in the environment.
- The current-candidate refusal should be a hermetic fixture. A live check can't run under mocks.

## Smallest design

1. External handoff file, strict schema, set-equal commitments, committed in-tree evidence verified by blob digest.
2. Machine-verified required checks on the candidate SHA. Attested gates labelled as such.
3. Classifier reuse with the exact-root remainder rule.
4. Double validation, a state-machine publish, and a receipt that distinguishes verified from attested.

Everything else in your proposal is fine and adds no waiver.
