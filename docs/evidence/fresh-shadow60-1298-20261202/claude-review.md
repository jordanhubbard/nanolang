I could only read the workflow text. The repo isn't CodeGraph-indexed and I have no file or shell tools in this session, so nothing below was checked against the source or run.

## Likely execution blockers

1. **`bin/nano_aot_runtime.o` may not exist at the identity-hash step.** `run.py` hashes `bin/nano_aot_runtime.o` and `bin/nano_as_capture.so` unconditionally, so a missing file raises `FileNotFoundError` before the command runs. The support build only names `nvm2c-runtime` and the four `lib/libnano_*_runtime.a` targets. Check that one of them, or `setup-capture-assembler`, produces the `.o`. The upload step also lists it, and `if-no-files-found: error` only fires if all paths are missing, so it won't catch this.

2. **The final-cleanup ordering assertion may not match where cleanup actually runs.** `required[3:3]=[...]` puts the `cleanup-*` phases between `report-returned` and `dispatch-returned`. If the observer's `env_cleanup_observe_final` runs at process exit, after `completion-written` and `flush-end`, the `positions==sorted(positions)` check fails on a healthy run. That would be a false negative. Confirm the emission points in `ci_current_shadow_cleanup.instrument` and in `main.c` against that order.

3. **The provider-unchanged check can fail for the wrong reason.** In final-cleanup, `make bin/nanoc_c` runs after `src/env.c` and `src/main.c` are rewritten. If anything else under `bin/` (for example `nano_virt`) depends on those files, it relinks. Its hash then differs from the retained one and the `PYPROVIDERS` assertion fails. That looks like a source mismatch but is a build side effect. The same risk applies to the lib and `.o` hashes in `identities-before`, which are taken after the observer build, so they are internally consistent but no longer match the retained images.

4. **`assert before==after` sits inside `finally:`.** If it fails it replaces the original exception. A timeout or other failure then shows up as an identity assertion rather than as the real error. `result.json` is already saved, so evidence survives, but the failure message can mislead.

## Misleading-evidence risks

- **Event assertions pass on any clean run, not only on the intended one.** `events[-1]['phase']=='supervisor-status'` and `supervisor['deadline_seconds']==60` hold even when `report-start` has an unexpected value. The `value==1139` and `value==1` checks are real constraints, though they also fail hard if the field semantics differ. In production-phases mode the exact `labels==required` check is strict and good. In final-cleanup mode extra unexpected labels pass silently, because only the required labels are counted.

- **The production-phases `elapsed_seconds` is not comparable to the original 10-second gate.** The workflow sets `NANO_SHADOW_TIMEOUT_SECONDS=60` while `original_release_shadow_seconds=10`. `result.json` records this and `cache_context` disclaims the paired comparison, so I see no problem there.

- **The final-cleanup seed differs from the retained one.** It is rebuilt with `CC=gcc` and the default `Makefile.gnu` flags, which may not match the original build flags. You check that the hash differs but not that the build flags match. A timing difference between modes could therefore come from flags as well as the instrumentation. Your `cache_context` note covers part of this, but it doesn't mention build flags.

## Matrix and trigger

- The matrix conditionals look correct. `if: matrix.mode == 'final-cleanup'` is applied only on the clone step. The `observed-seed.sha256` versus `retained-seed.sha256` choice is also gated by mode, and `gc_rows` is expected to have 0 rows versus 1 row by mode.
- The push trigger is path-filtered to this file on that branch, so it fires on push. The checkout pins `ref` to 53f, so `github.sha` (the pushed commit) differs from the product revision. Artifact names use `github.sha`, which is fine and distinguishes the runs.
- `fail-fast: false` means each mode produces its own artifact even if the other fails. The upload runs under `if: always()`.

## Minor

- `git diff --name-only` after the instrument step depends on `bin/` and `.test_output/` being ignored or untracked. A tracked artifact modified by the build would break the equality.
- Hashing `git ls-files` under sparse checkout is safe because of the `is_file()` filter. The sparse patterns exclude most `docs/evidence`, so tracked files there are skipped.

My suggested fix order is 1, then 2, then 3.
