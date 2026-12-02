**Verdict: no blocker in the frame reader itself. Two issues should be fixed before you rely on this run, and the roadmap overclaims.**

**Reading and ACK matching (sound)**
- A frame of `b'ack\n\0'` is bounded in three ways. Reads are at most 64 bytes, the loop uses a single monotonic 10 s deadline, and `expected.startswith(received)` rejects the first wrong byte, a short frame, or any trailing bytes.
- `received_hex` is saved in a `finally`, so malformed, partial and missing frames all leave evidence. A frame with extra bytes fails, and the extra bytes are kept in `received_hex`.
- Both FIFOs are opened `O_RDWR`, so EOF never occurs. An empty read would only spin until the deadline.
- The five-byte claim fits the old symptom (`read==b'ack\n'` failing in 0.77 s while perf logged "Events enabled"). It is not proven, since the old bytes were not retained. If the installed perf writes a 4-byte ACK, this run fails by timeout and keeps the raw bytes, which is acceptable for a diagnostic.

**Target stays stopped until a valid ACK (sound)**
- `SIGCONT` is sent only after `await_enable_ack` returns and `collector.poll()` is `None`.
- Any failure on that path goes to the `except BaseException` handler, which SIGKILLs the stopped process group and re-raises.

**Findings to fix**
1. **The liveness check is weak.**
   - `collector.poll()` only tests the `sudo` parent. It does not check that `collector_pid`, the perf process, is the same process.
   - Immediately before `SIGCONT`, re-check `process_start_ticks(collector_pid)==collector_ticks`. Ideally also re-check that `/proc/<pid>/exe` and `cmdline` are unchanged.
   - A small race remains between that check and `SIGCONT`. Record the check result in `attach-handshake.json`.
2. **No tests, although the roadmap promises them.**
   - The roadmap says "test fragmented/malformed/missing frames", but the delta contains no tests.
   - `await_enable_ack` is nested inside a heredoc script and cannot be imported.
   - Move it to a testable module, or drop the claim. Cover split reads (`b'ack'`, then `b'\n\0'`), `b'ack\n'` only, extra trailing bytes, a wrong first byte, and a timeout with no data.

**Minor**
- If `save(...)` in the `finally` raises, it masks the assertion. Wrap it so the original error survives.
- `stop_collector` and the outer `finally` both close `collector_log`. That is harmless, but the double close is untidy.
- The untracked `perf-ack-controls.json` was not in the delta, so I did not review it.
- Cleanup stays correct. The target is killed first, then the collector is stopped through the start-ticks guard, then the group is killed again.

I address the identified collector check by requiring its original start ticks again immediately after ACK and before resume, and recording the check. Exe/argv were already verified before ACK; this is not an atomic lifetime guarantee. I retain the six actual extracted-function controls in perf-ack-controls.json; they were generated concurrently and absent from the review prompt. I make no claim that Claude reviewed that control output. I preserve the original failure and do not claim its discarded ACK bytes.
