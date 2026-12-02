I reviewed this by reading the workflow only. I did not run it or check perf behaviour on a runner. Findings are ordered by how likely they are to invalidate the sample.

## Bugs that can lose or corrupt evidence

1. **No attach handshake (phase binding).**
   - `Popen` starts the compiler immediately, but perf is attached later. The delay covers sudo startup, the pidfile poll with a 20 ms sleep, perf initialisation, and the `/proc` read.
   - `--inherit` only follows tasks created after attach. If nanoc_c forks the shadow supervisor child before perf is live, you get zero in-window samples.
   - The `counts>=10` assert catches this, so it fails loudly. A stale attach could still produce a partial window, with early samples missing but at least 10 later ones.
   - **Fix:** gate the target on perf readiness. Use `perf record --control fifo:...` with an ack, or have the target block on a FIFO or SIGSTOP until the collector acks.
   - Also add a check that the first sample timestamp is earlier than the `dispatch-start` timestamp.

2. **Pidfile race.**
   - `printf ... > "$1"` creates the file empty before writing.
   - The poll checks `is_file()`, so it can read an empty file. `int(pidfile.read_text())` then raises `ValueError`.
   - **Fix:** write to a temp file and `mv` it, or poll until `read_text().strip().isdigit()`.

3. **Exec identity is asserted but never checked.**
   - The pid is recorded before `exec`. The start-ticks check proves it is the same process, not that the `exec` succeeded or that it is perf.
   - If `exec` fails, the stop path can hit `FileNotFoundError` on `/proc/<pid>/stat`.
   - **Fix:** after the pidfile appears, require `/proc/<pid>/exe` to resolve to the selected perf and `cmdline` to equal `perf_args`. Retry briefly, because the pid appears before the `exec`.

4. **Exit-code assert is brittle.**
   - `assert exit_code in [0,130]` is on the sudo wrapper's `Popen` returncode.
   - If sudo propagates the signal by killing itself, you get `-2`. If perf had already exited because the target ended, you get `0`. Your assert only fits one of the sudo behaviours.
   - **Fix:** accept `{0,130,-2}`. Treat a successful `perf script` that reads the file and produces samples as the real validity check.
   - Also grep `perf-collector.log` and the script output for lost-sample or LOST records, and fail or flag them.

5. **Artifact upload will probably fail on `cpu.perf.data`.**
   - The file is written by root, usually mode 0600, and the upload runs as the runner user.
   - Add `sudo chown -R "$USER" .test_output/shadow-completion-diagnostic` after `stop_collector()`, before the final asserts. Do it in the `finally` so it also runs on failure.

6. **`sample-summary.json` is written after the sample-count assert.** A short cleanup window loses the summary. Save the summary first, then assert.

## Termination and cleanup

- **Normal path:** this is sound. It uses the ticks guard against pid reuse, INT, then KILL, then a wait, and `collector_log` is closed in the `finally`.
- **Collector start failure:** if the failure comes before `collector_pid` is set, the fallback `sudo kill -TERM collector.pid` targets the sudo pid, and sudo relays the signal. That is acceptable. Add a `/proc` check that the perf pid is gone after the wait.
- **Missing group kill:** the success path never `killpg`s the target's session. Add a post-run `os.killpg(process.pid, 0)` check, expecting `ProcessLookupError`, so stray grandchildren can't survive.

## Data parsing

- **Regex:** it fits `perf script --ns -F pid,time,ip,sym,dso` output (`pid sec.nsec: ip sym+off (dso)`). The `--pid` filter and the fixed-nine-digit fraction handling are right.
- **Clock:** this matches only if the supervisor event timestamps are `CLOCK_MONOTONIC`. Check that they are not `MONOTONIC_RAW`.
- **Grandchildren:** the child-pid-only filter excludes grandchildren, which matches your stated scope.
- **Symbol parsing:** `symbol.split('+0x')[0]` is fine.

## Tool selection

- **perf path:** on ubuntu-latest the `/usr/bin/perf` wrapper usually fails with "perf not found for kernel", so your fallback to `/usr/lib/linux-tools/*/perf` is needed.
- **Sort order:** the string sort mis-orders versions such as `6.8.0-9` and `6.8.0-100`. It still works because any matching version suffices.
- **Probe:** it exercises `stat` only, not `record -p --clockid mono`. Add a one-second `record` probe against a short sleep.
- **`--inherit` flag:** perf's actual option is `--no-inherit`, and perf's parser accepts `--inherit` as its negation. That makes it a default no-op, but confirm it against the installed `perf record --help`.

I did not find a credential, source or flag alteration, and root is limited to the collector as intended.
