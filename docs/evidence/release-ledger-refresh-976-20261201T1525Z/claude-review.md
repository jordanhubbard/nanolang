# Review of the two pending receipts

I read both READMEs, both `verify.py` scripts, `verification.json`, `summary.json` and the ledger `manifest.json`. I executed nothing, did not open any `.gz` archive or `provider-check.json` content, and did not read `classification.json` values. I ran only line counts for 64-hex strings (below). Everything about GitHub or provider state is taken from the receipts, not checked live by me.

## Ledger refresh receipt (#976 / PR #1168)

**The reader is meaningful and the claims are scoped to what it checks.**
- **What it verifies.** Every manifest file hash, plus the pinned `skills/releasing/lib/scope.py` hash (`manifest.json:17`). For each root it checks the exact header, `after.endswith(before)` for the old body, and that every field other than `body` and `updatedAt` is equal (`verify.py:11-14`). It pins the plan and supplement hashes (`:26`), checks 141 issues and 20 PRs both before and after, and requires the 142 classifier results to be identical in both phases (`:28-30`).
- **The six controls are specific.** Each fails with its own assertion string (header, history, metadata), so none passes for the wrong reason. The README scopes them to wrong header, missing history and changed title, which is accurate.
- **No overclaims.** The README says 142 is not a completion percentage, `release_ready` is false, no release root is closed, and the compiler-fixture budget question stays pending.

**Gaps the reader does not cover, so the prose should not imply they are machine-checked:**
1. **The repaired summary text itself.** Nothing asserts what the new leading text says (the 1a1a03 / PR 1301 / 60-second statements). "Verified current state" rests on your readback process. A short regex check on the archived `after` bodies would pin it.
2. **Live-state sentences.** Remote `main` at `82c0f4f8097b`, the `17eb29a50bc` integration head, PR 1297 at `5be` and PR 1301 at `1a1a03` are not read by the verifier. Some could be checked from the archived PR lists, but are not.
3. **`verification.json` is unchecked.** It is hashed in the manifest, but the body hashes and the 28,027 and 32,554 byte counts are never compared to the archives.
4. **"Both readbacks match my prepared text."** The prepared text is not among the manifest files, so this cannot be reproduced offline.
5. **Preserved fields.** Labels, milestone, draft state, branch names and PR head are covered only if the captured JSON includes them. I could not confirm that without opening the archives.
6. **"33/20/1/1 allocation"** is prose about the plan contents; only the plan's hash is checked.

## GitGuardian historical-rows receipt (#1076)

**The claims are properly bounded, and the reader checks the key ones.**
- **Checked.** All 80 table rows against `classification.json` (incident, commit, path, line, `Triggered`, detector); each evidence blob's Git object identity and sha256; that the indicated line is a JSON `"key": "<64-hex>"` field; the 77/3 classification; exactly four incident IDs, each with a single digest value; and, for the three source rows, that the digest recomputes from exact Git source bytes. It prints counts only.
- **Honest limits.** No provider clearance, no 234-finding coverage, no object-byte recomputation, `provider_triage_completed` and `security_gate_passed` false, and the six-incident proof for PR 1299/1301 is explicitly a different set.

**Weak points to fix or reword before pushing:**
1. **"Do not reproduce flagged values" is not verified.** `summary.json` just states `flagged_values_reproduced: false`. My count found 80 lines with a 64-hex string in `classification.json` (consistent with one per-row source-blob hash, which is not a finding value) and one in `provider-check.json`, whose role I did not inspect. I do not know whether either holds a flagged digest. The verifier already computes each incident's value, so it could assert none appears in any retained text file or README.
2. **Numbers the reader does not check:** the provider's 234 findings and 250 commits, and the 29 distinct evidence files (neither is recomputed from the rows).
3. **"Three compiler objects / one named source file."** The reader only requires declared keys to end in `.o` (`:21`). It does not pin the three object names, nor that the recomputed source path equals the `.nano` file the README names. The sha256 equality does prove the value is that file's digest.
4. **"Provider status is still Triggered."** That is a live statement. The reader verifies only the retained historical check, so say "at readback" instead.
5. **The two command-artifact capsule check and "paths absent"** are not reproducible from the receipt. Mark them as dated local observations.
6. **Source false-positive inference** is sound for the one recomputed digest. The other three distinct digests are only declared metadata, which the README already says.

## Before pushing

Both are documentation-only, and neither README claims product, test, deadline or provider changes, nor answers the compiler-fixture question. I would fix the wording items above (live-state phrases, "still") and consider adding the cheap checks (no-value-reproduction, the 29-file and 234 counts, the object names, `verification.json` byte counts). Without them, the receipts remain honest as dated checkpoints, but the "do not reproduce values" and "repaired to verified state" sentences are assertions, not reader-verified results.
