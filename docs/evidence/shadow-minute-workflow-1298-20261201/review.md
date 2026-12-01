# Review of `shadow-completion-diagnostic.yml` and the new #1298 roadmap entry

This is read-only. I read the new workflow, the product observation code it parses (`shadow_observation.h`, `main.c`, `eval.c`), the Makefile targets it uses, and the roadmap entry at `docs/ROADMAP.md:69`. I did not run anything. **I found no accidental change to the release gate or its selection, and no blocker.** There are a few fragile checks that could turn a good diagnostic into a spurious failure after the single hosted run is spent.

## Scope: nothing in the release gate changes

- **Isolation.**
  - The workflow triggers only on a push to its own branch for its own file, or manual dispatch (`:3-7`).
  - It sets no product or `Makefile.gnu` source, and the 60 s value is placed only in the child environment (`:84`). Inherited `NANO_SHADOW_TIMEOUT_SECONDS` must be unset or 10, and `NANO_SHADOW_TRACE` must be absent (`:68-69`).
  - It does not touch any original workflow's triggers or paths.
  - The product is pinned to `5be26e74` by checkout ref and re-asserted twice (`:26`, `:33`, `:67`).
- **Cap preservation.**
  - The input is the same absolute `tests/selfhost_shadow_emitter.nano`, with the same pipes and `text=True` as the original factory.
  - It also keeps a private TMPDIR, `start_new_session=True` and `communicate(timeout=300)` (`:89-91`).
  - It runs one emitter (`nanoc_c`), which matches the first `setUpClass` iteration that fails.
- **Make-exported environment.** `Makefile.gnu:152` has `export NANO_BUILD_CACHE ?= …`, so running `run.py` under `make -f Makefile.gnu -f diagnostic.mk` (`:129`) receives it, and `run.py` fails closed if it is missing.
- **Images and names.** The six images in `run.py:70` and the upload list match the Makefile outputs: `bin/nanoisa` is built by `nanoisa_dump` (`Makefile.gnu:1142-1144`), `bin/nano_aot_runtime.o` by `nvm2c-runtime`, and `BOOTSTRAP_TOOL_BINARIES` lists the same set (`:4804`).

## Setup, errors, cleanup, reports

- **Parsing matches the product.** The eight phase names and order match `main.c:594-620` and `eval.c:7480-7482`. The supervisor fields (`parent_start_clock_ok`, `completed`, `reaped`, `parent_timeout`, `clock_failure`, `deadline_seconds`, `exit_code`, `signal`, `child_pid`) all exist in `shadow_observation.h:41-55`. `report-start` carries `test_count`. The leading `\n` on the supervisor line is handled by searching for the marker.
- **Failure handling is sound.**
  - Output files, `result.json` and the post-run identities are written in a `finally` before the success assertions, so artifacts survive a timeout or nonzero exit.
  - Non-timeout exceptions kill the process group and re-raise.
  - The upload step is `if: always()`, and the guards are retained.
  - Cache state is recorded, not asserted equal, which is right for a cold build.
- **`qualification=false`** appears in the invocation, status and readback, and `original_release_gate_passed=false` is written.
- **Eight steps.** Counting the YAML shows eight, so the validator's seven was the miscount you describe.

## Fragile points worth fixing before spending the run (non-blocking)

1. **`assert 0 <= times[0]` (`run.py:121`)** can fail spuriously. The child's `dispatch-start` may be stamped before the parent samples its own start clock after `fork` (`main.c:631` versus `:594`), so the offset can be a few microseconds negative. Allow a small negative epsilon or record the raw times without asserting. Because the assertion precedes `phase-readback.json` (`:123`), a spurious failure would withhold the report.
2. **The hard `1139` assertion (`:117`).** It makes a complete run with a different selected count (for example a platform difference on Darwin) report as failed. Record the count and compare it to the Linux observation in the report instead.
3. **The 6-minute step timeout (`:56`) is tight** if the product runs to the full 300 s: it must still kill the group and hash all identities and the cache within about 60 s. The identity set is every tracked file present after a non-cone checkout of `/*` minus `docs/evidence/` (`:27-30`, `:73-74`). Earlier work saw a full tree of 676,702 files versus 4060 in the sparse parser set, and I have not seen the count here. Check that the file count and hashing time fit, or raise the step timeout.
4. **Hard-coded ARM64 Mach-O check (`:122`).** It assumes an Apple Silicon runner. That matches the earlier readers' expectation for `xcode-27`, but it too fails after a good run if the runner differs.

## Things I could not verify

- **Equality with the original workflows.** The worktree's `.github/workflows` holds only this new file, so I could not diff the dependency list (`:46`) or the six-tool make line (`:53`) against the original native workflow. I rely on your statement that the blob hashes are equal.
- **The product execution itself** has not happened; the observed Darwin trace stops at 1104 of 1105, so the diagnostic may report a failure or a timeout, and the workflow would retain that evidence.
- **Whether `workflow_dispatch` is usable** for a workflow that exists only on a non-default branch. The push trigger on the unique branch is the reliable route.

## Roadmap entry (`docs/ROADMAP.md:69`)

It is accurate on scope: owner-approved 60 s cap, fresh hosted Darwin worker, pinned `5be26e74`, original tools and command bound, retained evidence, `qualification=false`, and no replacement of the original 10 s suite. Under the repo's ledger rules it still needs the matching `#1298` issue evidence comment. Its wording ("to finish the observed dispatch and cleanup") states an intention, so keep any result claim out of it until the run exists.