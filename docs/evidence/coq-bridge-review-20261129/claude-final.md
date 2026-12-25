**No blocking findings.** The actionable findings from my earlier reviews are resolved, and I found no remaining concrete defect. This is a source-only review. I did not run anything, so the fresh hosted full execution remains the authoritative check.

**What I checked**

- **Sparse-checkout failure.** `.github/workflows/proofs.yml:40` now sparse-checks out `.github` for the `implementation-bridge` job, which resolves the `FileNotFoundError` from job 141546465585.
  - `.github/workflows/proofs.yml:21-24` (the first job) does not include `.github`.
  - That job only runs `tests/test_proof_gate.py` and `scripts/check_proofs_container.sh`, and neither is hashed by the generator, so I don't see a dependency.
  - `Makefile.gnu` is a root file and `tools/nanocore_ref` is covered by `tools`, both in the bridge sparse list. The retained log showed only the workflow file missing.
- **Hash inputs.** `scripts/formal_bridge_cases.py:26` adds `tests/test_proof_gate.py`, which is under `tests` in the bridge checkout. It is hashed before and after capture at lines 172-173.
- **Case count of 83.** I recounted it from the source:
  - 23 samples, each with a corrupt twin, give 46 rows.
  - 6 signed cases, each with a model and a captured-literal row, give 18, so 64.
  - 17 controls, `fuel_exhausted` and `legacy_cli` give 83.
  - The generator asserts 83 rows and 7 refusals at `scripts/formal_bridge_cases.py:169-170`. The runner enforces `-eq 83` at `scripts/run_formal_bridge_cases.sh:28`.
- **Derived counters** (`scripts/formal_bridge_cases.py:178-184`).
  - They evaluate to 23 production cases, 23 corrupted, 4 model boundaries and 2 signed agreements.
  - `arithmetic_witnesses` is now 6, not the old hardcoded 12. Nothing else in the tree consumes that key, and the README and ROADMAP wording matches.
- **Renamed `_captured_literal` rows.** The exact `after == (EInt production_value)` assertion at line 109 is what pins the C fold. The new rows only prove the literal parses and evaluates, and the README says so (`formal/README.md:340-343`). That is an accurate disclosure, not a defect.
- **Stray versioned MLI.**
  - `formal/check_extraction.sh:12` fails under `set -e` on any existing `*.mli`. An unmatched glob stays a literal path that doesn't exist, so a clean tree passes.
  - `tests/test_proof_gate.py:106-108` has identical `.ml` content on both sides, so only the new check can cause the failure. The existing test at line 99, with a fresh MLI only, still passes.
- **Post-fold diagnostic.** `tests/formal_constant_fold_bridge.c:81-84` now has its own stderr message. The README (lines 343-345) describes it as defensive, and the seven refusal fixtures exercise pre-fold admission.

**Remaining limitations (already disclosed, not defects)**

- The `_captured_literal` check does not prove C execution.
- The defensive post-fold path has no negative fixture.
- Hosted full execution at head 4df7e399 is still pending.
