I found one hard blocker, three things that could produce a wrong result or false acceptance, and some smaller issues. This is a read of the diff only. I couldn't check the b73 tree, because this session has no shell or file tools and the repo isn't indexed by CodeGraph.

## Blockers

1. **The observation step never runs.**
   - The `Observe one original emitter setup…` step writes `run.py` with `cat > … <<'PY'` and stops at `PY`. There is no `python3 .test_output/shadow-completion-diagnostic/run.py` afterwards.
   - The job would finish green with no `result.json`, `phase-readback.json` or `command.stderr`.
   - The upload step wouldn't catch it, because `if-no-files-found: error` is satisfied by the other files.
   - Add `python3 .test_output/shadow-completion-diagnostic/run.py` after the heredoc.

2. **The instrumenter is probably absent from the pinned checkout.**
   - The job checks out `b73ba5f8…` and imports `scripts/ci_current_shadow_cleanup.py` from that tree.
   - The version you pasted has `audit_clones`, `GC_READER` and the census-wrapper removal. Unless b73 already contains that exact file, the job either hits an `ImportError`/`AttributeError` or runs an older instrumenter and fails the hash assertions.
   - The branch commit that holds the new script isn't checked out. `OBSERVER_REVISION: github.sha` already implies the observer comes from the branch.
   - Fix: add a second `actions/checkout` of `github.sha` into a separate path, copy only the instrumenter and its two imports (`ci_darwin_shadow_lifecycle`, `ci_shadow_cleanup_phases`) into `scripts/`, and hash them into `clone-proof.json`.

## Things that could give a wrong or misleading result

3. **`bin/nanoc_c` is rebuilt over a restored directory, and only `nanoc_c` is re-hashed.**
   - The other four providers (`nano_virt`, `nano_vm`, `nvm2c`, `nanoisa`) are restored and verified against `providers.sha256`. The two `make` invocations could still rebuild any of them if `Makefile.gnu` lists them as prerequisites of `bin/nanoc_c`.
   - `run.py` only compares `before` to `after` within the run, so a silently rebuilt provider would pass.
   - Re-check all five restored hashes against `providers.sha256` after the observer build.

4. **Nothing asserts that the added GC reader ran.**
   - `cseed-cleanup-gc` lines go to stderr but aren't parsed or required. If the instrumented path isn't reached, the readback can still pass.
   - Add `assert stderr.count('"event":"cseed-cleanup-gc"')==1` and record the parsed row.
   - Check that `main.c` removing `env_cleanup_observe_enable` still leaves the observed final-cleanup path active, because the 12 required phase labels depend on it.
   - If the observer is now unconditional, say so in `invocation.json`. The derivative then emits JSON to stderr for any environment teardown, not only the targeted one. That is acceptable for a diagnostic, but state it.

5. **`function_source` can silently pick the wrong function.**
   - `text.index(name + '(')` takes the first textual match, which may be a prototype or a call. The next `{` can then belong to a different function.
   - It also matches suffix substrings.
   - It fails closed on the clone comparison, but the original-versus-current check is vacuous in that case.
   - Anchor on a definition pattern, for example a line-start regex with an optional `static` and return type, followed by `name(…)` and `{`.
   - The line-strip of `observer_cleanup_phase(` also assumes each call sits on a single line.

## Smaller issues

- `bin/nano_aot_runtime.o`: `images` hashes it unconditionally. If the `make` targets don't produce it, `run.py` raises `FileNotFoundError`. Confirm it is built or drop it from the list.
- `assert before==after` runs inside `finally`, so it can mask the original exception. Move it after the `with` block, or catch and record it.
- `EXPECTED_DERIVATIVE` in the instrumenter is unused, and its `53ab…` env.c hash is stale. The workflow carries its own expected hashes. Delete it or enforce it, so two sources of truth don't drift. The docstring still says "Darwin".
- `aggregate_success=True` is hardcoded. It is justified by the asserts above it, but derive it from the exit code and event checks.
- The restore step hardcodes `/home/runner/work/nanolang/nanolang/bin/nanoc_c`. That is fine on hosted runners, but it breaks if the repo name or path changes.

## Checks that pass

- It does not claim qualification: `qualification=False` and `original_release_gate_passed=False` appear throughout.
- The 10s release gate is separate from the 60s diagnostic, and the assert on `NANO_SHADOW_TIMEOUT_SECONDS` at the top is sound.
- Pre-run versus post-run identity hashing is good practice.
- The clone-proof recording of the `env.c` and `main.c` before/after hashes matches your audit.
- The permissions are minimal and the action pins are exact.

Items 1 and 2 would make the run useless as written, so fix those first.
