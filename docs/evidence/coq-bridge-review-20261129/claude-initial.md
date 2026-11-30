**Verdict: no blocking defects demonstrated.** I read the diff and the relevant source but ran nothing, so I did not compile the Coq, build the OCaml or execute the corpus. Every "sound" below is from reading, not from a run.

## What I checked and found sound

- **Theorem.** `check_scalar_equiv_sound` and `check_scalar_equiv_preserves` (`formal/TranslationValidation.v:416-443`) follow from `eval_fn_sound` and `eval_deterministic`. `eval_deterministic` has the shape the proof uses: `v = v' /\ renv' = renv''` (`formal/Determinism.v:80-84`). Acceptance requires both runs to succeed with an empty output environment and an equal `VInt`, `VBool`, `VString` or `VUnit`, so non-scalar values fail closed. Fuel is the same on both sides.
- **Extraction.** The new `eval_fn` And/Or cases in `formal/extracted/EvalFn.ml` match the short-circuit definition in `formal/EvalFn.v:59-78`. They also match the relational rules `E_And_True`, `E_And_Short`, `E_Or_False` and `E_Or_Short` (`formal/Semantics.v:155-177`). The old versioned file evaluated both operands, so that refresh is real. The checked-in `TranslationValidation.ml` matches the Coq definitions, and `Stdlib.succ` is valid OCaml.
- **Make recipe.** `Makefile.gnu:46-47` sets `.SHELLFLAGS := -e -o pipefail -c`, so the `;`-chained `test-formal-bridge` recipe does abort on a python or container failure. I initially suspected it would not.
- **Assumption gate.** `formal/check_assumptions.sh` counts every `Print Assumptions` line as an expected closed report, so the 43 to 47 growth is enforced. `tests/test_proof_gate.py:65-70` tests the extended required-contract list.
- **Corpus counts.** 18 + 5 = 23 pairs, 23 corruptions, 2 boundaries, and 17 + 2 = 19 controls, which totals 67.
- **Harness.** `fold_constants` mutates nodes in place (`src/fold_constants.c:42-70`), so the `body` pointer captured before the fold in `tests/formal_constant_fold_bridge.c:1320-1323` is still valid afterwards. There is no use-after-free there.

## Findings, ordered by severity

All of these are unverified risks or evidence-quality gaps, not demonstrated false acceptances.

### 1. Evidence is bound to a different revision than the PR head (freshness)

- **Where.** `docs/evidence/coq-implementation-bridge-20261129/README.md:3` and `receipt.json:2` qualify `ae7d618cfb…`, not `a3ebbbd`. The same claims are repeated in `formal/README.md` (about lines 318-322) and `docs/ROADMAP.md:161`.
- **Gap in what is hashed.** `receipt.json:52-60` hashes only seven C and harness inputs, plus the `.v` and `.ml` files. It does not hash these gate-defining files:
  - `tools/nanocore_ref/main.ml`
  - `tools/nanocore_ref/Makefile`
  - `scripts/formal_bridge_cases.py`
  - `scripts/run_formal_bridge_cases.sh`
  - `scripts/check_proofs_container.sh`
  - `.github/workflows/proofs.yml`
  - `Makefile.gnu`
- **Impact.** Nothing in the repo or CI checks that the committed receipt matches the tree. Edits to the OCaml wrapper, case generator or runner after `ae7d618` would leave "67 checks pass" documentation looking current when it is not.
- **Repair.** Either re-qualify at the head, or add a CI step that hashes every gate file and compares to the receipt, failing on drift. Reword the docs to say "qualified at ae7d618; head covered by the CI run of this PR". I could not hash files, so I cannot say whether anything changed in between.

### 2. Boundary controls pin the exit status but not the reason (ineffective control)

- **Where.** `scripts/formal_bridge_cases.py:1162-1174`, with `scripts/run_formal_bridge_cases.sh:1242-1247`.
- **Trigger.** The `negative_division` and `negative_remainder` cases only require `REJECT` with exit 1. The validator emits the same output when evaluation is stuck, when the wrapper misparses, or when the values differ. They are meant to show Z.div/Z.modulo versus C truncation, but they would still pass if the model were changed to match C or if the export were broken.
- **Coverage.** Only a negative dividend with a positive divisor is tested. A positive dividend with a negative divisor (`7 / -3`) and `-7 % -3` are not.
- **Repair.** Add direct validator pairs that fix the cause:
  - `(EBinOp OpDiv (EInt -7) (EInt 3))` against `(EInt -3)` must ACCEPT.
  - The same expression against `(EInt -2)` must REJECT.
  - Add the same pairs for modulo and for a negative divisor.

### 3. Lossy exporter lets the validator accept pairs whose differences are invisible (undisclosed specifics, low to medium)

- **Where.** `src/nanocore_export.c:478-486, 340-343, 361-365`.
- **Trigger.** `AST_PRINT` and `AST_ASSERT` export as `(EUnit)`. `AST_LET` exports with a placeholder `(EUnit)` body. An `if` without an else gets `(EUnit)`. A fold that changed an assert or print condition would produce identical before and after exports, and `check_scalar_equiv` would accept at `VUnit`.
- **Why the current corpus is unaffected.** It exercises only `return <expr>` in `model_value`. The README names the exporter as trusted but does not state that it silently erases whole statement kinds, and the harness does not reject such inputs.
- **Repair.** In `tests/formal_constant_fold_bridge.c`, require that the exported body contains only exportable pure expression nodes, and fail otherwise. Alternatively add a strict mode to the exporter that returns `NULL` for the lossy constructs. At minimum, document the erasure.

### 4. The extraction freshness check is one-directional (low)

- **Where.** `scripts/check_proofs_container.sh:1068-1070`.
- **Gap.** It compares `extracted/*.ml` from the fresh run to `/source/extracted/*.ml`. A stale versioned file with no regenerated counterpart is never flagged, and `.mli` files are not compared at all.
- **Effect.** `tools/nanocore_ref/Makefile` outside the container links the versioned ML, which this gate does not fully vouch for.
- **Repair.** Use `diff -r` over both directories, `.ml` and `.mli`, in both directions.

### 5. Possible regression in the original no-argument path on older bash (unverified, low)

- **Where.** `scripts/check_proofs_container.sh:1028, 1046`.
- **Trigger.** `"${mounts[@]}"` expands an empty array under `set -u`. On bash older than 4.4 (macOS 3.2) this is an unbound-variable error, so the pre-existing `bash scripts/check_proofs_container.sh` would fail there.
- **Repair.** Use `${mounts[@]+"${mounts[@]}"}`.

### 6. The contract pins soundness only (design note)

- **Where.** `formal/Contracts.v:214-217`.
- **Gap.** A checker that always returns `false` satisfies `translation_validation_contract`. Usefulness rests entirely on the 23 positive corpus cases, which the gate does require, so this is acceptable. It is worth stating in the README.

### 7. Smaller points

- **Mutation controls.** The corruption in `scripts/formal_bridge_cases.py:1153-1157` is derived from the Python-computed `expected` as `expected + 1`. It is not derived from the producer's actual fold output. It always differs from the model value, but it only mutates the value and never the operator or the before-side.
- **Wrapper integer parsing.** `tools/nanocore_ref/main.ml:92` uses `Big_int_Z.big_int_of_string`, which on my reading of Zarith also accepts `0x`, `0b` and `0o` prefixes. The wrapper could read `(EInt 0x10)` as 16, which is outside the exporter's grammar. I did not verify the exact Zarith behaviour.
- **Workflow pinning.** `.github/workflows/proofs.yml:57` uses `actions/upload-artifact@v4` by tag, while checkout is SHA-pinned. This is inconsistent with the hardening on the checkout action.
- **Doc formatting.** The ROADMAP and README text has dropped spaces ("atae7d618cfb:47", "codeae7d618cfb"). This is cosmetic.

## Residual concerns

- **Out of scope per the brief.** These are not counted against the PR: machine versus model integers, parser/exporter/extraction/runtime trust, and whole-compiler or VM refinement. The docs disclose them accurately and track them in #1286 and #1287.
- **Not weakened.** I found no weakening of the five original contracts. They stay required in `formal/Makefile`, in `Assumptions.v` and in the tests. The README rewrites narrow the claims rather than widen them.
- **Not verified.** I have not seen the CI run at `a3ebbbd`. The in-tree evidence is for a different commit. The claim that the Coq files compile and that `Print Assumptions` is closed rests on that earlier run and on my reading.
