## Blocking findings

**1. CPU units are wrong, so every reported CPU figure is invalid.**
- `ri_user_time` and `ri_system_time` in `rusage_info_v0` are Mach absolute-time ticks, not nanoseconds.
- `validate()` divides the deltas by `1e9`. On Apple Silicon the timebase is typically 125/3, so the results come out about 41.7× too small.
- The monotonic checks still pass, so the error would not be caught.
- Fix: read `numer` and `denom` from the helper's `clock` row in `cpu.jsonl`. Compute `ticks * numer // denom` and refuse the data if the row is missing. Keep the raw ticks in `cpu-readback.json` next to the converted values.
- Better still, also check that the CPU delta for an interval cannot exceed its wall delta by a large factor (a single-threaded child should not).

**2. The sampler lifecycle can kill the product run, or fail a valid one.**
- `time.monotonic()-started > 15` raises "stuck Apple sampler" from inside the drain loop. The `except` path then `killpg`s the shadow command, so slow `sample` symbolication ends the measured run.
  - `sample` takes 8 seconds to capture, then symbolicates a large Mach-O.
  - 15 seconds from launch is not a safe budget.
  - A slow sampler must never signal the product.
  - Fix: use a generous budget (60s or more), record the overrun, and stop only the sampler (SIGINT, then kill).
- The finalizer gives each worker 5 seconds before `kill()`. That cuts off `sample` while it is writing the report, and `forced_stop` then fails the run. Wait 30–60 seconds for samplers. Only the CPU helper needs the short wait.
- The boundary test requires `terminal_seen_ns < ns(end phase)`. That tests process termination, including symbolication, not the capture window. It fails whenever a phase interval is shorter than 8s plus attach plus symbolication.
- The second window runs from `report-returned` to `dispatch-returned`, a tail that is probably short. The child then exits mid-sample, so `sample` can return nonzero and fail `returncode == 0`.
- Corrections:
  - Test the nominal capture window, `launch + 8s + attach slack`, against the end phase. Or send SIGINT at the end phase and record the actual window.
  - Treat early target exit as expected for the tail window, and accept the report if it is complete.
  - Separate the capture-window failure from the symbolication-time failure.
- `terminal_seen_ns` is stamped by a loop that polls every 50ms and only runs while the pipes are open. Its fallback `time.clock_gettime_ns(...)` runs after `wait()` returns, so it overstates the finish time. This fails closed but can reject valid runs. Stamp it with a `wait` thread or `pidfd`/kqueue instead.

**3. The drain loop blocks, and the post-kill drain can hang.**
- Inside the select loop, `launch_sample` runs `ps`, starts the helper, and sleeps up to 2 seconds waiting for `armed`. None of that drains the child's pipes.
  - If the child writes more than 64 KB to stdout or stderr in that time, it blocks on the pipe. That is an avoidable perturbation of the measured process.
  - Fix: set both pipes non-blocking and keep draining during the wait. Alternatively, drain in reader threads and do the launches elsewhere.
- In the `except` path, `os.read` on a blocking pipe has no timeout. If any descendant is outside the killed process group and still holds the write end, the read blocks until the 6-minute step timeout. The retained evidence is lost with it.
  - Fix: use non-blocking reads with a bounded drain, for example 5 seconds.

**4. The step timeout is shorter than the worst-case runtime.**
- Worst case is 300s for the command, plus 10s for `wait`, plus up to 15s for worker waits, plus observer build and controls (about 45s), plus hashing.
- That exceeds `timeout-minutes: 6`. The step would be killed mid-finalization and the status JSONs would not be written.
- Fix: raise the step to 8–9 minutes. The job's 45 minutes allows it.

**5. CPU claims cover the child process only.**
- `RUSAGE_INFO_V0` has no reaped-children counters. If the emitter setup waits on `cc`, `as` or `ld` children, their CPU is invisible. `sample` also sees only the one PID.
- Fix: use `RUSAGE_INFO_V2` or later to record `ri_child_user_time` and `ri_child_system_time`. Alternatively, log the descendant tree. Otherwise `cpu-readback.json` must say that descendant CPU is excluded. As written, it risks being read as the whole emitter cost.

**6. The validation tolerates failures in the middle of the sequence.**
- Any row with `usage_result` nonzero or `bsd_result <= 0` is skipped silently, not just the one failed read after `NOTE_EXIT`. A mid-run gap would pass.
- Fix: require that every non-usable row comes after the last usable row, or after the `process-event` row.
- Also confirm that the `process-event` row exists, with `NOTE_EXIT` and the right `ident`.

## Non-blocking

- **Clock agreement:** the phase `monotonic_*` fields must use the same clock as the helper's `CLOCK_MONOTONIC`, which on macOS is `mach_continuous_time`. If the product used `CLOCK_UPTIME_RAW`, the offset can be large on VM-restored hosted runners. The current code fails closed through the empty `inside` set. Add an explicit check that the first helper row is close to the `dispatch-start` timestamp.
- **Retained bytes:** the docstring claims bytes are preserved, but `decode(errors='replace')` followed by `write_text` is lossy for non-UTF-8 output. Write the raw `bytes(buffers[...])`.
- **Assert in `finally`:** `assert before == after` inside `finally` can mask the original exception. Record the mismatch, then raise after the status files are written.
- **Partial reads:** `json.loads` on a partially written `cpu.jsonl` line can raise during the `armed` wait. Skip a final line that has no trailing newline.

## Unavoidable observation overhead (do not "fix")

- Apple `sample` suspends and unwinds the target at each 10ms interval. This lengthens wall time during the windows.
- The `ps` call and the helper start add latency between a phase event and the first CPU reading.
- The 10ms CPU polling is also overhead, but it is the intended change.
- The first interval loses the CPU between `dispatch-start` and the first reading. Keep reporting `omitted_start_bracket_ns`. Also record the first reading's cumulative counters, which bound the pre-observation CPU.

None of this changes the release boundary. `qualification=false`, `original_release_gate_passed=false`, the pinned seed, and the default 10 limit are all preserved correctly.
