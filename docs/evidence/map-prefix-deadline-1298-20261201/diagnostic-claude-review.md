**Verdict: I found no concrete blocker in the file as written.** The embedded Python parses logically. The heredoc nesting (`PY` and `PYRESTORE`, both quoted) is sound. The guard, verdict and accounting logic fails loudly rather than passing falsely. The limits are consistent: 60 s shadow, 300 s `communicate`, 10 min step. I could not read b73, so the items below are preconditions to confirm against it.

**Limits and accounting**
- The 60 s limit is injected only into the child env. The pre-check that `NANO_SHADOW_TIMEOUT_SECONDS` is unset or `10` and that `NANO_SHADOW_TRACE` is unset is correct.
- The supervisor asserts `deadline_seconds==60`, `not parent_timeout` and a reaped child.
- The 300 s timeout path kills the process group, then `finally` writes `result.json` and the identity and cache snapshots. The later `assert exit_code==0 and not timeout` fails the job, and `upload-artifact` runs under `if: always()`.
- `qualification=False` and `original_release_gate_passed=False` are hard-coded everywhere. Nothing waives the original default10 failure.
- The selected-test count comes from the `report-start` value, with no 1139 assumption and no filter. That matches your intent.

**Preconditions to confirm against b73 source**
1. **Phase tracing.** The pinned seed must already implement `NANO_SHADOW_PHASE_TRACE`, because the source is unchanged. It must emit compact JSON starting `{"event":"cseed-shadow-phase"` with no spaces. It must emit exactly these 8 events in this order, with `value` 60 / >0 / 1 / 1 / 1 as asserted and the `parent_start_*`, `child_pid` and `clock_ok` fields present. If the compile runs shadows more than once, or emits extra phases, the exact-label assertion fails on a run that was otherwise fine.
2. **Capture assembler action.** `./.github/actions/setup-capture-assembler` and `scripts/qualify_original_map_pair.py --admission-only --admission-label` must exist at b73. The action must not rebuild or overwrite `bin/nanoc_c`. If it does, the sha guard aborts the run, which is safe but wasteful. The action must also leave `bin/nano_as_capture.so` in place, since `run.py` hashes it unconditionally.
3. **Missing build outputs.** Only 5 binaries are restored. Confirm that compiling `tests/selfhost_shadow_emitter.nano` with `nanoc_c` needs no other build products. Examples would be `obj/` runtime objects or archives, or module `.build` outputs. If it needs them, the run fails rather than reporting a misleading pass.
4. **Cache path.** `cache_state()` watches `NANO_BUILD_CACHE`, or `obj/module_cache`, plus `modules/**/.build`. If b73's default cache lives elsewhere, writes to it would go unrecorded.
5. **Artifact layout.** The zip member names must be exactly `bin/<name>` and `.test_output/source-array-bounds-qualification/original-factory.{json,stderr}`. The `inputs_before` key assumes the same `/home/runner/work/nanolang/nanolang` path.

**Non-blocking hardening**
- Assert `not metadata['expired']`. An expired artifact currently surfaces as a `gh api` error, which is loud anyway.
- Assert from `before` that the retained run was the GCC job. Nothing currently checks that.
- Compare `nano_virt`, `nano_vm`, `nvm2c` and `nanoisa` against `inputs_before`, not just `nanoc_c`.
- Add an explicit `completion_within_original_10s` boolean to `phase-readback.json`. The raw times are recorded but the verdict is left implicit.
- Use `errors='replace'` on the `Popen` text pipes, so a stray non-UTF-8 byte doesn't turn into a decode exception.
- Pin `upload-artifact` by SHA, like checkout.
- `workflow_dispatch` is inert until the file exists on the default branch. The push trigger works from this branch.
- The 20 GiB and 10% free-space gate may be tight on hosted runners, but it mirrors the original gate and fails closed.
