# Corrected final recommendation

**Recommendation: the new snapshots don't change it.** I still recommend treating #1286 and #1287 as future non-gate formal obligations, but only if the owner explicitly approves that exact disposition. I am not approving scope. The one thing that could overturn the recommendation is something I can't see: the contents of `tests/differential/`.

## 1. Is #1286 a failing-gate repair? Not shown

`committed-context/scripts/test_differential.sh` contains no signed division or remainder assertion. It loops over `tests/differential/*.sexp` and `*.nano` pairs and compares normalized stdout from `nanocore-ref` and `nano_virt`. Whether any pair uses negative `/` or `%` depends on that corpus, which I wasn't given.

The script's own header says a mismatch may come from "the model, input pairing, parser/exporter, extraction, wrapper or production path". It does not call it a runtime defect.

Its failure handling matters here:
- A `.expected` file containing "KNOWN DIVERGENCE" turns a mismatch into XDIV, which counts as skipped.
- A reference interpreter error is also skipped.
- Only an unexplained mismatch or a VM error exits 1.

If a signed-division pair exists and fails today, it would be a current failing differential test. That would be a separate defect with its own tracking. If such a pair is marked KNOWN DIVERGENCE, #1286 is already a documented, non-failing divergence. I can't tell which from this snapshot.

Other committed files point the same way:
- `formal/README.md` says the two signed-division boundary cases "must refuse validation" and that production arithmetic is not changed here.
- `docs/FORMAL_TOOLING_DECISION.md` lists signed machine arithmetic as an explicit follow-on and says the bridge "waives no release requirement".
- The bridge review README says it "closes no independent 5.1 release gate".
- `RELEASE_DELIVERY_PLAN.md` says unknown or mixed failures stay in 5.1, and that only matching approved or live dispositions override old release mentions.

If the corpus does contain a failing signed-division pair, #1286 should be split. The failing pair becomes a 5.1 shipped-path issue, and the formal model work stays a follow-on.

## 2. Historical verifier constraints

`docs/evidence/delivery-split-20261128/verify.py` pins the following, and each limits how an approval can be added:
- `len(plan['github_assignments']) == 161`, and a separate count of 153 reviewed requests.
- 69 entries and 22 execution exits.
- `delivery is None` must be exactly `{1089, 1195}`. Adding #1286 or #1287 as null-delivery assignments would fail this.
- The archive manifest has a fixed SHA-256 and per-file byte hashes.
- If `docs/RELEASE_DELIVERY_PLAN.json` exists, it must be byte-identical to `approved-plan.json`.
- It replays the captured `scope.py` against the archived plan.
- `--live` fails if any open issue or PR is not registered in the plan. That already conflicts with any work opened after the plan.

**Consequence:** any approved addition cannot silently edit the canonical plan JSON, the archived plan, the manifest or the tracking requests. Doing so breaks the immutable receipt checks.

The addition needs a separate, explicitly named current verification extension that:
- adds its own supplement or successor record for #1286 and #1287;
- keeps the original receipt and checks passing unchanged;
- states which live classifier or plan input it reads.

I did not find a way for the live classifier to see a new exception without either changing the canonical plan or adding a supplement input. That is a design question for the owner, and I can't resolve it from here. In both cases the original verifier should be run against the original archive only.

## 3. Caveat 4, corrected

My earlier wording that only labels or milestones re-gate was wrong. Per my earlier read of `scope.py:69-71` and `82-86`, an exception is re-blocked by any of these:
- a `release/v5.1.0` label;
- a milestone set on the item;
- a title or body-hash change from the reviewed hash.

The same read also covers stale destinations, missing approval, unregistered work and GitHub query failure. I did not recompute the `reviewed_body_sha256` values. Any approval should re-verify them against the live issue bodies, and a later edit of either issue forces re-review.

## 4. Remaining caveats

1. The owner must approve the exact disposition. The existing "I agree with the suggestions" approval covers the audit #1276 split, not new exceptions.
2. State in the approval that it is non-gate only, makes no verification claim, and that any reproducible defect on a shipped 5.1 path goes to a new 5.1 issue.
3. Keep the other gates unchanged: sanitizer, platform, bootstrap, publication, #1280 and the `closeout-*` entries.
4. Add regression coverage, and implement the explicit current verification extension from section 2.
5. Confirm before approval that no `tests/differential` pair needs a signed-division repair.

## Source-only limitation

I read files only. I ran nothing and did not recompute hashes. I have not seen `tests/differential/*`, the `Makefile.gnu` target wiring, the current `scope.py` beyond my earlier read, or live GitHub state. I can't confirm whether `test-differential` is part of any release gate or whether any signed-division pair exists.
