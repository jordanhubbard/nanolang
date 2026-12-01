**Blockers: none.** The arithmetic reproduces from the raw rows. There are a few interpretation points to tighten, and one of them changes the headline number.

**Arithmetic (recomputed from `command.stderr` monotonic values)**

| Interval | Result | Matches `verified.json` |
|---|---|---|
| supervisor parent_start → report-start | 253767.492021521 − 253758.462298478 = 9.029723043s | not reported there |
| parent_start → report-returned | 9.029755764s | ✓ |
| report-returned → dispatch-returned | 253770.421952411 − 253767.492054242 = 2.929898169s | ✓ |
| parent_start → completion-written | 253770.422046748 − 253758.462298478 = 11.959748270s | ✓ |
| overrun against 10s | 1.959748270s | ✓ |

- The report-start value 1139 is `test_count` (`eval.c:7463`). The report-returned value 1 is the `report_written` boolean, not a count. `verified.json` uses each correctly.
- Child pid 3263452 and supervisor pid 3256046 are consistent across the rows. `dispatch-start` has `value` 60 and sits 0.2ms after the parent clock start.
- `guard.json` and `product-identity.json` are consistent with the run: 4814 identities equal, 459 cache files equal, and uid 1000 with zero caps. `result.json` has rc 0, no command timeout and `original_release_gate_passed:false`.

**Interpretation points**
1. **The gate-relevant clock is the parent's, which is later than 11.96s.**
   - `completion-written` is a child-side stamp.
   - The supervisor's `supervisor-status` row is at 253770.842515989, which is 12.380217511s after parent_start. That is 0.42s after `flush-end`, covering child teardown and reaping.
   - In `main.c:636-668` the parent computes `timed_out` against the 10s deadline even when it reaps the child, and rejects the run if `timed_out` is set. At 10s the parent measures wall time to reap, so the supervisor-observed overrun is about 2.38s, not 1.96s.
   - Report both figures, and don't present 1.96s as the whole gap.
2. **What the 2.93s window contains.**
   - It covers the rest of `run_shadow_tests_scope` after `report-returned`: `free(failures)` and restoring the globals.
   - It also covers the return into `check_interpreted_shadows` and `env_clear_variables(env)`, which runs only when `callback_status==0`.
   - It includes `dispatch-returned` bookkeeping. `env_clear_variables(env)` is the likely dominant part, but the trace cannot attribute time inside the window. It is not isolated destructor time.
3. **The pre-report 9.03s is not "shadow bodies only".** It starts at dispatch-start and includes `check_callback_shadows` and any scope setup, as well as the selected shadow bodies. The 0.97s margin under 10s is from a single warm-cache run on this host and load.
4. **"An original gate would have failed at the cleanup" is an inference.**
   - Under the 10s alarm, SIGALRM would land inside the cleanup window.
   - Without a rerun, you can't say where it would land. The behavior under kill (partial cleanup, no completion byte) is not observed.
5. **The 1139 count and pass.** `completed=true`, wait_status 0, `parent_timeout=false` and `dispatch-returned` value 1 support aggregate success of the selected run, as you said. Whether 1139 equals the original selection count needs the earlier baseline. It is consistent with "full original selection" only if that count was recorded before, and this diagnostic does not itself prove it.
6. **The emitter output.** The compile produced `output/emitter` (sha `dd9b8ef4…`). That shows compile completion only, and no behavior of the emitter was exercised.

**What the result can establish**
- On retained image 39dca83e and unchanged source, with a warm cache and one run, the selected shadow run passes in about 11.96s child-side and about 12.38s supervisor-side. That exceeds the original 10s limit and is within the 60s diagnostic limit.
- About 9.03s is spent before the report. About 2.93s is spent after the report and before dispatch-return, in the cleanup/bookkeeping window. A further 0.42s of exit and reap follows.
- The cleanup window accounts for more than the 10s shortfall by itself. Without it, the run would have finished about 0.97s under the limit.

**What it cannot establish**
- Release acceptance, since the original 10s gate was not run or passed.
- Per-body costs, and exact destructor CPU.
- Variance, cold-cache behavior, or any fix. It supports a hypothesis about where to look next, not a conclusion about which fix works.
