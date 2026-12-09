## Verdict

**One finding is likely to break CI and should block the revised head until fresh CI shows otherwise.** I found no blocking defect in the C whitelist, the signed-arithmetic table, the ML guard or the old-Bash fix. Everything below is from reading source at 50a57d3. I ran nothing: no Coq, no build, no corpus, no CI.

## Findings

### 1. High, probable blocker: the bridge job doesn't check out the gate files the generator now hashes
- **Lines:** `scripts/formal_bridge_cases.py:21-30` (also 167) and `.github/workflows/proofs.yml:39-50`.
- **Trigger:** `gate_files` includes `.github/workflows/proofs.yml`. `gate_snapshot()` calls `read_bytes()` on it at line 30, before any case is generated.
- The `implementation-bridge` sparse-checkout lists `formal scripts tests src src_nano std stdlib modules spec schema tools`. It does not list `.github`.
- `actions/checkout` sparse-checkout defaults to cone mode, which includes root files such as `Makefile.gnu` but not unlisted directories. So `.github/workflows/proofs.yml` should be absent in that job, and `prepare()` should raise `FileNotFoundError`, failing `make test-formal-bridge`.
- The a3ebbbd CI success can't cover this, because the hashing code is new.
- **Repair:** add `.github` to the bridge job's sparse-checkout list, or drop the workflow from `gate_files`. Don't just catch the exception. Confirm in fresh CI.

### 2. Low/medium: the six "production value witnesses" prove nothing
- **Lines:** `scripts/formal_bridge_cases.py:118-119`.
- **Trigger:** the case input is `after` followed by `(EInt production_value)`. `after` was already asserted to equal `(EInt production_value)` at line 108, so the input is `(EInt v)` twice. The validator accepts that for any model arithmetic, including a broken one.
- The model witness at line 116 is meaningful. The production witness adds nothing. The production value is checked only by the generator assert at line 108, not by the validator.
- The README and ROADMAP claim "independent successful model-value and production-value witnesses", which overstates this.
- **Repair:** reword the claim to say the production value is pinned by the generator's capture assertion. Alternatively, replace these cases with something that exercises the model on production data. In the four mismatch cases, `before` against `(EInt production_value)` is already the main REJECT case.

### 3. Low: the 83 count and the manifest counters are not enforced
- **Lines:** `scripts/formal_bridge_cases.py:174-175, 180` and `scripts/run_formal_bridge_cases.sh:28`.
- **Trigger:** `production_model_boundaries=4` and `arithmetic_witnesses=12` are hardcoded. The runner only requires `count > 0`. Deleting cases from the generator, or from `cases.tsv`, would still pass with no check against 83.
- I counted the rows myself: 46 pair and corruption cases, 18 signed cases, and 19 controls (17 plus fuel plus legacy). That makes 83, so the claim is arithmetically right today.
- **Repair:** derive the counters from `rows`. Add `assert len(rows) == 83`, or have the runner compare its count to the manifest.

### 4. Low: the post-fold admission path is silent and untested
- **Lines:** `tests/formal_constant_fold_bridge.c:81`.
- **Trigger:** if folding leaves a non-admitted body, the harness exits 2 with no message.
- None of the seven refusal fixtures reaches that line. All fail at line 74 against the exact stderr string, so the "before and after folding" claim is untested after folding.
- **Repair:** emit a distinct stderr message. Add a fixture if one is constructible, or state that the post-fold check is defensive only.

### 5. Low/informational
- **Gate hashes only prove same-run consistency.**
  - Lines: `scripts/formal_bridge_cases.py:30, 167`.
  - They are recorded in the manifest and compared only to a second snapshot in the same run. Nothing checks them against a committed receipt.
  - Non-`.v` formal inputs and `tests/test_proof_gate.py` are not hashed.
  - The docs say this accurately enough, but it isn't drift detection.
- **A stale versioned `.mli` is not flagged.**
  - Lines: `formal/check_extraction.sh:7-17` and `tools/nanocore_ref/Makefile:39,42`.
  - The Makefile compiles a versioned `.mli` if one exists, which matters for native builds outside the container. The gate never compares or rejects it.
  - Today no versioned `.mli` files exist. The 16 versioned `.ml` files match the Makefile's 16-module list.
  - Optional repair: fail if `$versioned/*.mli` exists.

## Items checked and found sound
- **Whitelist:** `tests/formal_constant_fold_bridge.c:14-42`. The token names (`TOKEN_NOT`, `TOKEN_AND`, `TOKEN_OR`, `TOKEN_PERCENT` and others) exist in `src/generated/compiler_schema.h`, and `stdbool.h` is included. It requires one `AST_RETURN`, with number, bool or whitelisted prefix-op nodes recursively. Float, string, call, let, if, print and assert are refused. Because `fold_constants` mutates nodes in place (`src/fold_constants.c:42-70`), the captured `body` pointer stays valid.
- **Signed table:** `scripts/formal_bridge_cases.py:91-96`. I recomputed the table by hand with C truncation against floor-style `Z.div`/`Z.modulo`: -7/3 gives -2 against -3, -7%3 gives -1 against 2, 7/-3 gives -2 against -3, 7%-3 gives 1 against -2, and both-negative gives 2/2 and -1/-1. That gives four mismatches and two agreements as claimed. This assumes the model uses `Z.div` and `Z.modulo`, which I did not re-read.
- **ML guard:** `formal/check_extraction.sh`. It is symmetric on `.ml` names and bytes, and it fails on empty extraction through the `test -f` on the unmatched glob. The five new tests cover the cases claimed.
- **Old-Bash form:** `scripts/check_proofs_container.sh:24`. `${mounts[@]+"${mounts[@]}"}` is the correct idiom. The check script is called with `bash` at line 44, so file mode is irrelevant.

## Limitations
- None of the following is established: the seven admission fixtures parse, typecheck and hit the refusal; the new cases pass in the extracted checker; production capture works; Coq executes; the CI sparse-checkout behaves as I expect.
- Finding 1 depends on `actions/checkout` cone-mode semantics, which I did not verify here.
- I did not re-read the Coq model's definition of division. The signed expectations depend on it.
