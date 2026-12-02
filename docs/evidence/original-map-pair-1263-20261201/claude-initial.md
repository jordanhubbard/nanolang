I reviewed only the pasted text of the three files, with no repo access and nothing executed. The pasted listing has no line numbers, so I cite function and statement instead. I could not see `owned_cleanup.py`, `binding.json`, the archived `qualify.py`, `Makefile.gnu` or the setup-capture-assembler action. Where a point depends on them, I say so.

## Blockers

These could let the runner report `paired_five_routes_accepted: true` without the original protocol actually being enforced.

1. **`ordinary10` is a label, not an enforced property.** `qualify()` sets `ordinary_seconds=10` in `state`, but nothing sets or observes the shadow timeout.
   - The only defence is `FORBIDDEN_ENV`, which is a denylist of seven names. `env = dict(os.environ, ...)` passes every other `NANO_*`, `LD_*`, `ASAN_OPTIONS` and `UBSAN_OPTIONS` value through. A skip-shadow or timeout knob outside that list would go undetected.
   - The consumer `nanoc_c` default is never checked to be 10. Only the retained Stage2 log shows "after 10 seconds".
   - **Fix:**
     - Build `env` from an allowlist (`PATH`, `HOME`, `CC`, `RUNNER_TEMP`, plus the two you set), or reject every `NANO_*` variable other than `NANOLANG_ROOT`.
     - Pin or forbid `ASAN_OPTIONS`, `UBSAN_OPTIONS`, `LD_PRELOAD` and `LD_LIBRARY_PATH`.
     - Either assert the shadow default (10) for the consumer from source and record it, or delete `ordinary_seconds` from `state`.

2. **The fixture and routes are not tied to the archived protocol.** The preparer reconstructs `original/qualify.py` and `binding.json`, but the runner never reads `qualify.py`.
   - `reconstruct` verifies only `baseline_file_sha256`, `candidate_file_sha256` and `harness_sha256`.
   - The runner assumes several things that nothing checks:
     - the fixture is `typecheck ‖ harness` by plain concatenation;
     - the fixture lives in `output/<role>/`, outside `NANOLANG_ROOT`, which matters if imports resolve relative to the source file;
     - controls are run with no argument, including `nano_vm module --`;
     - sanitizer flags are `-O1 -g ... -lm -ldl -Wl,--export-dynamic`.
   - **Fix:**
     - If `binding.json` carries fixture hashes, assert `digest(fixture)` against them per role.
     - Otherwise compare the argv, fixture layout and sanitizer flags against `original/qualify.py`, or state in `result.json` that they are re-derived.
     - Add `digest(root/'src_nano/typecheck.nano') == binding[role+'_file_sha256']`. It is cheap.

3. **Source identity is HEAD, but the hashed bytes are the working tree.**
   - `state['source_tree_sha256']` and `consumer_revision` come from `git ls-tree HEAD` and `rev-parse HEAD`. The guard hashes working-tree files.
   - No check ties them together. The `make` step runs before `qualify()`, and any tracked generated file it rewrites is silently baselined.
   - The workflow's `git diff --exit-code` runs only after the run, so it cannot make the pre-run claim true.
   - **Fix:** before the first `guard`, require `git diff --quiet HEAD` (sparse-safe), or compare `git ls-files -s` oids with `git hash-object` for each guarded source.

4. **`guard()` re-baselines silently and products are guarded late.**
   - `guarded[str(p)] = digest(p)` overwrites any earlier digest, so a re-guarded path that changed in between is accepted.
   - `module`, `source_module` and the native binaries are guarded only after all five builds. A later build step could rewrite an earlier product without detection.
   - **Fix:** guard each product immediately after the command that creates it. In `guard`, if the path is already present, require an equal digest.

5. **"Owned cleanup" may pass vacuously, and the timeout path can leave descendants.** This part depends on `owned_cleanup.py`, which I could not see.
   - `command()` calls `os.killpg` only `if p.poll() is None`. If the leader exits but a descendant holds the pipes, `communicate(timeout)` blocks until it expires. The survivor is then never killed, because the leader is already dead.
   - If `Popen` itself raises, `p` is unbound in `finally` and a `NameError` masks the real error.
   - The `remaining` and `records` checks are only as strong as the cleanup module's notion of "owned". Confirm it tracks processes through `start_new_session` children.
   - **Fix:**
     - Always `killpg(p.pid, SIGKILL)` and tolerate `ProcessLookupError`, then re-probe with `killpg(pgid, 0)` after every command and fail if the group is still alive.
     - Set `p = None` before the `try` and guard the `finally`.

## Likely fail-closed risks

These would not cause a false pass, but they may make the first CI run fail.

- **Stage2 shadow deadline.** The retained Stage2 originally failed at emitter10 on the 10-second shadow deadline, which is issue #1298. The two retained-Stage2 build commands (`nanolang-producer-build`) may hit the same boundary. That is consistent with the boundary you are preserving, but expect it.
- **Step budget.** Each role has 7 commands at the 600-second build limit (seed, c-producer, nanolang-producer, 2 translations, 2 sanitized builds), which sums to about 140 minutes for both roles at the worst case. The step has `timeout-minutes: 70`. A step timeout leaves `terminal: false` and no recorded cleanup. Add a runner-level total deadline that writes a terminal rejected `result.json`.
- **Provider targets.** `PROVIDERS` includes `nano_aot_runtime.o` and `nanoisa`, but the `make` target list names neither `bin/nano_aot_runtime.o` nor `nano_as_capture.so`. The latter presumably comes from the setup action. `guard` uses `resolve(strict=True)`, so a missing file fails closed. If `bin/nanoisa` is a directory, `digest()` raises `IsADirectoryError`.
- **Environment.** `admission()` raises `KeyError` without `RUNNER_TEMP`. The 20 GiB free-space gate is unverified for a hosted runner. The artifact (id 15491462118) can expire, though this would also fail closed.

## Optional hardening

- `admission()` writes the same `admission-worker.json` in all three workflow calls, so earlier evidence is overwritten. Pass a distinct label per step.
- Add `output` and `/` to the admission locations.
- Extend the tool guard beyond `cc`, `as`, `ld`, `make` and `python3` to cover `cc1`, `collect2` and the sanitizer runtime (`gcc -print-prog-name=cc1`, `-print-file-name=libasan.so`).
- Record `/etc/os-release` and the glibc version, because `ubuntu-latest` floats. Pin `upload-artifact` to a SHA like `checkout`.
- `LDFLAGS` is read in the sanitized link line while `NANO_LDFLAGS` is forbidden. Forbid or pin both.
- Snapshot the directory listing of each role's `source/` before and after, since the file guard cannot see new files.
- In the host check, `is_relative_to` is lexical, so reject `..` explicitly. It is low risk because the receipt hash pins the paths.
- Add a `retained_stage2_boundary` field to `result.json` ("passed17/native36, emitter10 failed"). A true `paired_five_routes_accepted` would then not be misread as producer acceptance. `producer_emitter_accepted`, `current_producer_accepted` and `release_accepted` are already false.
- Keep the `paired_five_routes_accepted` computation, the always-run `finally`, and the `inputs_after` comparison that counts a deleted file as a mismatch. Those are correct fail-closed designs.

## Preparer

I found no blocker in `prepare_original_map_pair.py`.

- ZIP size and sha, member safety, `testzip`, receipt hash, step logs, tool and artifact hashes, git blob comparison, generated-file boundary (`modules/index.json` only) and the 36-then-0 test log are all enforced. Nothing is executed.
- A source name containing a space would break `cat-file` parsing. That fails closed.
