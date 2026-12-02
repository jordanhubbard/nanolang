I read the pasted workflow only. My Grep calls were rejected, so I could not check the repo or `scripts/ci_select_capture_clang.py`. Items that depend on repo facts are marked as needing verification.

## Likely blockers before dispatch

1. **`NANO_BUILD_CACHE` may not be set.** `run.py` does `os.environ['NANO_BUILD_CACHE']` with no default, and the job never sets it. It only works if `ci_select_capture_clang.py` writes it to `$GITHUB_ENV` or `Makefile.gnu` exports it to recipes. If neither does, the step dies with a `KeyError` after the 60-minute setup cost. It also leaves you unsure what cache the emitter actually used. Set it explicitly at job level (for example under `$RUNNER_TEMP`), create the directory, and assert it exists before the build. Record whether it is empty before the run. Otherwise the "fresh cache" claim in `invocation.json` is unverified.

2. **The exact seed may not contain the instrumentation the run expects.** The seed was built at `7eb2fba`, and `NANO_SHADOW_PHASE_TRACE` plus the `cseed-shadow-phase` events may have landed in later commits (your log mentions tracing repairs). If so, the seed emits no phase events. The emitter run can then succeed or time out and the job still fails at `[r['phase'] for r in events]==labels`. Add a preflight before the run that checks the retained seed bytes contain both `NANO_SHADOW_PHASE_TRACE` and `cseed-shadow-phase`. Do the same for `NANO_SHADOW_TIMEOUT_SECONDS`, because the 60-second override is meaningless if that seed ignores it. Fail fast, or mark the run explicitly as a non-phase observation.

3. **The event schema assertions are fragile.** `all(r['clock_ok'] for r in events)` includes the supervisor row, but that row is checked through `parent_start_clock_ok` and `clock_failure`, so it probably has no `clock_ok` key. `ns(r)` over all events needs `monotonic_*` on that row too. Either could raise `KeyError`. Confirm the schema, or exclude the supervisor row from those checks.

## Custody and evidence

4. **Parsed events are not saved before the assertions.** On a timeout or other failure, `result.json` and the raw stderr survive, but no parsed events are written. That is the most useful case for a diagnostic. Write `phase-events.json` immediately after parsing and before any assert.

5. **The hard-coded counts mean a run can pass and still fail.** The checks `events[1]['value']==1139`, exactly 8 events, and `Ran 0 tests` couple the pass condition to constants. If the count drifts, a successful emitter build reports a failed job. Record these values and compare them in a non-fatal check.

6. **`run.py` reimplements the original emitter setup, so "same as original" is an argument-vector claim only.** The target `__nano_observe_emitter_completion` has no prerequisites and just runs Python. Flags, environment and ordering that `Makefile.gnu` applies, such as `CFLAGS` and `LDFLAGS`, are captured only from the process environment. Say so in `cache_context`, or diff the real factory's command against yours.

7. **Hashed tools may be shims.** On macOS, `as` and `ld` resolve to `/usr/bin` xcrun shims, so hashing them does not identify the real toolchain. Add `xcrun --find` outputs and `xcodebuild -version` to the identities.

8. **Some expected image files may not exist.** The build step makes `nanoisa_dump` and `nvm2c-runtime`, but `images` and the upload list `bin/nanoisa` and `bin/nano_aot_runtime.o`. A missing file raises `FileNotFoundError` inside the pre-run hash. Confirm those paths exist after the build step.

9. **The cache may carry fresh-seed output.** The cold build uses the freshly built `nanoc_c`, and the exact seed is restored afterward. If that build populates the build cache, the exact seed may hit entries made by a different binary. Assert that the cache is empty before the run, or at least keep `cache-before.json` and document it.

## Workflow and runtime

10. **Pushing the file is effectively dispatching.** A push to the branch that touches the file triggers the run, and every amendment push triggers another. That is probably why the push trigger exists, since `workflow_dispatch` may not be usable until the file is on the default branch. Add a `concurrency` group so repeated pushes do not run in parallel. Treat the commit and push as the approval point.

11. **The step budgets exceed the job budget.** Step limits sum to 65 minutes against a 45-minute job limit. A job-level timeout can cut off the `if: always()` upload, losing the evidence. Raise the job limit, or lower the step limits so the upload always has time.

12. **The storage check is stale.** It runs before Homebrew and the build, so it does not measure headroom after those steps. The 20 GiB and 10% thresholds could also fail a hosted macOS image for no useful reason. Re-measure after the build and log it.

13. **A `finally` assertion can mask the real error.** `assert before==after` inside `finally` replaces a timeout or process exception with an `AssertionError`. Record the mismatch in `result.json` and raise it afterward.

14. **A timeout may not kill the shadow child.** `killpg` only works if the shadow child stays in the process group. If the supervisor calls `setsid` or `setpgid`, the child survives. The supervisor event suggests it reaps, so this is minor, but add a post-run `pgrep` check.

## Looks sound

- Pinned checkout and artifact metadata, size, digest and CRC checks are good.
- The archive is read in memory and never extracted.
- `GH_TOKEN` is limited to the one step.
- The `persist-credentials: false` setting is correct.
- The 10-second default assertion with the 60-second override is a clean separation.
- The `qualification=false` markers are consistent.

Items 1 to 3 and 8 are the ones I would fix before dispatch. The rest improve evidence quality.

I retain this actual source-only Claude review. The Makefile exports NANO_BUILD_CACHE and LDFLAGS at lines152/66, and I invoke the observer through its original Make context; I add the exact default cache-path check and preserve the full before/after cache inventory. The actual retained supervisor row already has clock_ok and monotonic fields, and the exact seed already emits these phase events; I retain those original assertions and add binary marker preflight. I retain1139 and every original phase/count/deadline assertion rather than make them nonfatal. I parse/save phase events before checking command success, explicitly request bin/nanoisa, record xcrun-selected tools and Xcode version, recheck the original storage floor before build/observation, and preserve all claimed source/image/tool guards. I use manual dispatch only on the existing workflow437036122, so pushing does not launch the target. Step budgets total41 within the unchanged45-minute job; original target remains300 and approved diagnostic shadow60. Fresh support/cache context is explicit. I retain any command exception plus raw streams and require final guards; no failed diagnostic is accepted from an earlier result flag. The original supervisor code runs its child in the owned process group; I add no unrelated-process scan. Full SDK and historical host/cache reproduction are not claimed.
