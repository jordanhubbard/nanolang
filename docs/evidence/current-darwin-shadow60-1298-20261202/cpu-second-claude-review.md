**Review of `scripts/ci_darwin_emitter_cpu.py`: one blocking error, plus minor items.** I made no tool calls and ran nothing. The `.c` helper and the Darwin clock semantics were not in front of me, so those points are marked as assumptions.

## Blocking error

**The armed-receipt check races the helper's own sampling.** `launch_sample` accepts the helper only if `rows[-1].get('event') == 'armed'`. Your own comment says the helper flushes the identity sample and the armed event together, and `sample` is required to exist before `armed`. After that the helper keeps appending a `sample` row every 10 ms (you set the kevent timeout to 10 ms), and the Python poll also runs about every 10 ms.

- **What goes wrong:** `armed` is the last row for only about one helper interval. A poll that lands after the next sample row never sees `armed` as last. It then runs to the 2 s deadline and raises "I have no armed CPU identity receipt."
- **Effect:** the `except` path kills the product's process group. On a one-shot hosted run that wastes the run, so the race is blocking even though it fails closed.
- **Fix:** use `any(r.get('event') == 'armed' for r in rows)`. Keep the check on the first `sample` row.
- **Test gap:** none of the synthetic tests reach `launch_sample`, the `ps` identity check, or helper arming. This path first runs on the real worker.

## Conservative refusals (acceptable)

- **Early sampler termination:** the terminal-seen check refuses valid symbolication. It can only err late, because `terminal_seen` is recorded when the controller polls. A pipe-EOF exit or a finalization-time default is later still. Accepting means the sampler really ended before the phase end. You accepted this trade-off.
- **Failed read before NOTE_EXIT:** `failed CPU identity reads before child exit` can reject a legitimate exit. That happens if a read fails in the up-to-10 ms gap before the helper drains the exit event. It refuses and retains data.
- **Corrupt phase row:** a corrupt `cseed-shadow-phase` row that fails to parse permanently stops parsing, which looks the same as a partial row. Later windows are never launched, so "require both windows" refuses.
- **Cut-short or non-symbolicated sampler output:** the header and call-graph regex checks refuse these.
- **Clock domains (assumption to confirm):** I assumed Python `CLOCK_MONOTONIC` matches the helper's and phase-trace clock. Under skew the checks fail closed. If Python is behind, `before_launch_ns < phase` refuses. If Python is ahead, the terminal-seen check refuses.

## Unsafe acceptance

I found none. Specifically:

- `terminal_seen` is never earlier than actual termination.
- A forced stop or nonzero sampler return code is refused.
- Pid, parent, birth identity, monotonic counters and the exit event are all enforced.
- Both phase windows are required.
- `descendants_cpu_included=false` is explicit.

## Minor items, not blocking

- **Missing artifact on refusal:** a `validate` refusal re-raises in `run.py` before `phase-events.json` and `phase-readback.json` are written. The raw stderr, `result.json` and the CPU logs are retained.
- **Duplicate-row lookup:** `rows.index(row)` matches by equality, so identical rows would resolve to the first one. Use `enumerate`.
- **Time budget:** the worst case on the 8-minute step is about 300 + 10 + 5 + 1 + 60 + 10 s plus prepare, roughly 435 s. That fits with thin margin. It assumes both samplers hang for their full 30 s waits.
- **Pump-thread join failure:** the `RuntimeError` for a pump thread that fails to join is raised in `finally`. That skips writing the raw files and `cpu-workers.json`. Write the retained data first and raise afterward.
