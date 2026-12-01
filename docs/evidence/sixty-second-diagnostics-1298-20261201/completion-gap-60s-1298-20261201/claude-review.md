**Blockers: none.** This is a static read of `run.py` and `authorization.json`, plus one grep of the source tree. I did not execute anything.

**Checks that hold**
- **Authorization match:** `authorization.json` and `run.py` agree: 60s diagnostic shadow, 300s command bound, 10s original gate recorded, 1 run, ref `faeddf3e…`. The script asserts `diagnostic_shadow_seconds==60`. The 60 is passed through `NANO_SHADOW_TIMEOUT_SECONDS`, and CONTRIBUTING documents the valid range as 1–300, so 60 is accepted.
- **Phase markers only:** the script sets `NANO_SHADOW_PHASE_TRACE=1` and does not set `NANO_SHADOW_TRACE`. The source tree treats these as separate variables (CI sets both only when it wants a per-shadow trace). `perf` is not used, and `invocation.json` records `per_shadow_trace:false`.
- **Source and tool identity:**
  - The binary `nanoc_c` is pinned to sha256 `39dca83e…`.
  - Every non-`docs/` blob in `git ls-tree faeddf…` is recomputed as a git SHA-1 against the retained source copy. This includes `tests/selfhost_shadow_emitter.nano`, so the full original selection, assertions and order are covered.
  - `bin/` and `lib/` (the whole `bin/` and `lib/` directories), `cc`, `ld`, libm, libcrypto, libffi and `run.py` are hashed before and after the run.
  - `assert before==after` fails the run if anything changed.
  - There is no rebuild step and no new runtime source or fixtures. The only files written are in the diagnostic directory.
- **Cache guard:** `obj/module_cache` is hashed (sha256 and size) before and after, and `cache_equal` is recorded. It is deliberately not asserted, since a retained cache may legitimately be written. The invocation records it as "not cold".
- **Environment:** the child runs as euid 1000, and the script asserts that all of Uid, CapEff, CapPrm and CapAmb are as expected. It runs with a minimal environment (`PATH=/usr/bin:/bin`), with the exports checked against `CC=cc`, `LDFLAGS` and `NANO_BUILD_CACHE`.
- **Subprocess scope:** a single `Popen` with `start_new_session`. On timeout the whole process group is killed with SIGKILL, and the command bound stays at 300s.
- **Result flags:** `qualification:false` and `original_release_gate_passed:false` are hardcoded, so `result.json` cannot be read as release acceptance.

**Non-blocking notes**
1. **Preconditions the script does not check:**
   - `worker.json` must exist with a current lease and at least 320s left.
   - `tmp/` and `output/` must already exist, because there is no `mkdir`.
   - If `output/emitter` is left over from an earlier run, `output_exists` and `output_sha256` would describe the stale file. Confirm it is absent before launch, or treat those two fields as unreliable.
2. **The 60s is not shown to be per-shadow or whole-run.** `result.json` has no shadow-timeout flag, so the shadow outcome has to be read from the stdout/stderr phase markers and the return code.
3. **No cleanup after a normal exit.** `killpg` is only called on timeout. Leftover `cc`/`ld` children would only matter if the compiler leaves them behind after exiting, which is unlikely.
4. **`make` pre-step:** the pre-run `make -f Makefile.gnu` observation runs inside the source tree. If it modified anything, the after-hash guard would fail the run and no `result.json` would be written. That is fail-closed, so the run would simply have to be repeated.
5. **No manual abort on SIGINT/SIGTERM:** the script has no signal handler, so a manual abort of the parent could skip the after-guards.

**What the result can establish**
- On the retained faeddf image and unchanged source, with a warm retained cache and one run on this host and load, the original emitter test compiles or does not compile within the 60s diagnostic shadow limit and the 300s command bound.
- The phase markers show where the time goes, which is the completion gap versus the 10s limit.
- The guards show whether the source, tools and cache were unchanged.

**What it cannot establish**
- Release acceptance, since the gate stays at 10s and the run is not a qualification.
- Cold-cache behavior, or variance across runs.
- Any claim about per-shadow behavior, because there is no per-shadow trace.
- Any effect of the cache having been written during this run on later runs.
