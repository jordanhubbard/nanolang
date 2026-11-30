## Recommendation

**Treat #1286 and #1287 as new future formal-assurance obligations, not 5.1 requirements.** On the evidence I could read, the exact proposal can be adopted without waiving any 5.1 acceptance, but only with the owner's explicit approval and the caveats below. I'm recommending this, not approving it. `proposal.json` has `owner_approved: false`, and I treat that as correct and binding.

## Evidence that they are not required for 5.1

**1. Neither issue is in the approved plan.**
- `docs/RELEASE_DELIVERY_PLAN.json` has no match for `coq`, `formal`, `rocq`, `1284`, `1286`, `1287`, `1288`, `differential` or `nanocore`.
- All 55 required entries are about NanoISA, VM, C AOT, ownership, the loader and release gates (for example `10680`–`10688`, `closeout-1..3`). None names Coq or formal assurance.
- The only live `current_blockers` are #1253/#1265, #1252/#1053, and two entries under #976. None is formal.

**2. The issue text frames both as follow-ons.**
- #1286 says: "A mismatch is a model/implementation boundary, not by itself evidence that the shipped runtime is wrong."
- It also says: "I record this follow-on obligation rather than expanding the first closed-scalar validator… Existing 5.1 runtime correctness/sanitizer/platform/release gates remain mandatory."
- #1287 says: "This follow-on ledger item does not declare the whole compiler verified or waive any existing release gate."
- Both bodies are consistent with the proposal's rationale.

**3. The roadmap says the same.**
- `docs/ROADMAP.md:11` says: "broader 1286/1287 proofs remain open and no release acceptance follows."
- Line 9 says the bridge qualification pin "and broader #1286/#1287 proofs remain unchanged."
- Line 18 (done under #1284) already records the remaining integer, exporter, lowering and VM obligations as tracked, not shipped.

**4. The bridge scope was closed.** #1284/#1288 is merged with the review receipt at `ROADMAP.md:9`. That receipt covers a closed scalar fragment, 83 validator results, seven admission refusals and 19 gate controls. Its stated trust boundary (parser, exporter, extraction, runtime) is what #1287 would later reduce.

**5. The #1286 mismatch is not a demonstrated defect.**
- Coq `Z.div`/`Z.modulo` floor, while C truncates, so `(-7)/3` differs between the model and the runtime. The bridge deliberately refuses that case.
- That is a model-semantics gap. There is no wrong runtime result, failing test or sanitizer finding in the cited files.
- I did not find a 5.1 shipped-path failure that depends on #1286 or #1287.

## Does the exact proposal waive any acceptance?

I found no waiver in the proposal itself.
- It has no milestone, no label change and no change to any entry. It sets `delivery: null`, the same non-gate form as pre-existing #1195 and #1089 (`RELEASE_DELIVERY_PLAN.json:1987-2000`).
- `skills/releasing/lib/scope.py:14-23` still requires `test_selections_changed`, `assertions_changed`, `timeouts_changed` and `ruleset_changed` to be `False`. Nothing in the proposal touches those.
- `scope.py:42-49` still protects the current blockers, so they cannot be moved.
- `scope.py:69-71` means a `release/v5.1.0` label or a v5.1.0 milestone blocks regardless of any assignment.
- `scope.py:82-86` returns a block if the milestone is set or the title or body hash differs, so any edit to an exception re-blocks the release.
- Every existing entry keeps `shipped_5_1_correctness_waived: false`.

## Required caveats

1. The owner must approve the exact disposition before the plan or live classification changes. The existing approval, "I agree with the suggestions" on 2026-11-28, covers audit #1276's split. It does not cover two new exceptions. The plan's `approval` field should not be edited to imply it does.
2. Any approval record should state three things. It is non-gate only. It is not a verification claim (the model proves a bounded fragment, not the compiler or VM). Findings from the work must be handled by their real product scope.
3. If #1286 or #1287 turn up a reproducible defect on a shipped 5.1 path, that defect becomes a 5.1 blocker under the "unknown/mixed stays in 5.1" rule (`shipped_behavior.unknown`). It must be tracked in a new issue, and the existing release gates must not be relaxed.
4. A label or milestone is the only fail-closed re-gating mechanism. The title and body-hash check should be re-verified at approval time against the live issue bodies.
5. The change should come with regression tests. I could not inspect or run any.
6. The approval record should confirm the unchanged non-formal gates: sanitizer, platform, bootstrap and publication. These are #1253/#1265, #1252/#1053, #976, #1049/#1051/#1280 and the `closeout-*` entries.

## Uncertainties

- **Missing files.** Several files you listed are not in this checkout at ba3309: `docs/RELEASE_DELIVERY_PLAN.md`, `docs/FORMAL_TOOLING_DECISION.md`, `formal/README.md`, `docs/evidence/coq-bridge-review-20261129/` and `scripts/test_differential.sh`. The globs found nothing and the reads failed. I used `ROADMAP.md`, the plan JSON, `scope.py` and the issue JSON instead. The missing files could contain clauses that change this, so check them against the commit you meant.
- **Hashes.** I did not compute or verify the two `reviewed_body_sha256` values, because I cannot run commands. I also did not check the issue JSON against live GitHub.
- **Pre-existing differential gate.** `Makefile.gnu:1519` has `test-differential` (Coq-extracted reference against the VM). I did not inspect its script, since the path is missing here, and I did not confirm that it avoids negative division. If it already compares signed division, the mismatch would be a regression in an existing test, not a #1286 formal item.
- **Delivery verifier.** I did not read `docs/evidence/delivery-split-20261128/verify.py` or its `--live` check. The two new assignments may need to be reflected there. If the plan's counts or schema are checked, adding them may require a plan update.
- **Mentions of 5.1.** The #1286 body mentions "5.1" in prose. Under `scope.py` that does not matter for registered assignments, but it would block if the item were left unregistered.
