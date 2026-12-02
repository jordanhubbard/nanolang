# Review of `read-perf.py` and README claims

I found no flaw that invalidates the 1485/164/0 counts. Several assertions are weaker than the README says, and some printed fields are constants rather than measurements. I read the code only and did not run it.

## Verification bugs

1. **The `clockid` check is vacuous.**
   - `'clockid: 1' in clock` is satisfied by the substring inside `use_clockid: 1`. It would also match `clockid: 11`.
   - `'sample_freq }: 199'` likewise matches 1990 and similar values.
   - The README says the raw attributes establish CLOCK_MONOTONIC and frequency 199, but the code doesn't establish either.
   - The only real evidence of clock alignment is that `outside == 0` and the cleanup window arithmetic is consistent. That is circumstantial.
   - Fix: parse the fields with a regex such as `(?<![\w])clockid: 1(?:,|$)` and `sample_freq }: 199(?:,|$)`.

2. **Only the first `cpu-clock:u:` line is inspected.**
   - Nothing asserts that `evlist` has exactly one event.
   - `-F pid,time,ip,sym,dso` omits the event name, so samples from a second event would be pooled silently.
   - Fix: assert exactly one evsel.

3. **The archive is hashed and parsed from different reads.**
   - `raw = read_bytes()` is hashed, but `ZipFile(args.archive)` re-opens the path.
   - The verified bytes are therefore not guaranteed to be the parsed bytes.
   - Fix: use `ZipFile(io.BytesIO(raw))`, and write the perf data from the same `raw`.

4. **Hardcoded constants in the output.**
   - `libc_symbols_resolved=False`, `host_tool_bytes_independently_closed=False` and `qualification=False` are literals, not measurements.
   - Compute the libc claim: assert that no sample with a libc DSO has a symbol other than `[unknown]`.
   - Better, assert that `perf buildid-list -i` shows the recorded libc build ID and that the host's build ID differs.
   - The README sentence "I retain its recorded build ID" has no code path behind it.

5. **The seed-to-perf binding is implicit.**
   - You rely on perf rejecting a build-ID mismatch silently (empty stderr).
   - Assert explicitly that the recorded build ID for `root/bin/nanoc_c` equals the seed's build ID.
   - Also assert that main-binary samples carry that DSO path.
   - Record the resolved versus `[unknown]` split per DSO.

6. **The lost-record check runs on a filtered stream.**
   - `'LOST' not in line` is applied to the `--pid child` output.
   - Depending on the perf version, lost and throttle records may be filtered out or unattributed. Loss isn't per-pid in any case.
   - Do an unfiltered pass, for example `perf script --show-lost-events --show-throttle-events -F event,time`, or `perf report --stats`.
   - Check for THROTTLE records too. They aren't covered at all, and they alter frequency-mode sampling.

7. **The collector status check is looser than the claim.**
   - The code accepts exit codes `[0, 130, -2]`, but the README says "terminates at -2".
   - Pin the value, or soften the README.

8. **Public-file coverage is one-directional.**
   - Files in `external-perf-profile/` are compared to the archive only if they exist.
   - Nothing requires `cpu.perf.data.gz` to be present, although the README says the directory contains the compressed raw data.
   - Every `source-*` file and every `symbolized-*` file except `symbolized-child-samples.txt.gz` is skipped.
   - The README's "selected symbol/source rows" and "local symbolized/source rows" are therefore unchecked.
   - Also skipped: `full-readback.json`, `run.json` and `artifact.json`. The last two are the only basis for the run and artifact assertions, and they are retained API snapshots, not live reads.
   - Verify the skipped files or drop the claims.

9. **Smaller issues.**
   - `text=True` decodes `perf script` output with the locale encoding. A mismatch could break the byte comparison, so pass `encoding='utf-8'` or read bytes.
   - `shutil.which('perf')` resolves from PATH. Hashing the binary afterwards identifies it but doesn't constrain it.
   - `git show rev:path` can apply textconv for configured paths. `git cat-file blob` is safer.
   - The code never asserts 59 members. It only prints the count.
   - `git show` reads the helper from a commit that isn't shown to be in the observer's ancestry. Pin or verify it.

## Overclaims in the README

- **"Verifies all 59 members."**
  - `testzip` is a CRC check, and the whole-file SHA256 already binds the contents.
  - Semantic checks cover only the members the script reads.
- **"Exact generated observer."**
  - This holds for `run.py` only.
  - The workflow's collector and setup steps, and the perf binary on the runner, aren't bound.
- **"6247 recorded Git sources."**
  - These are the observer's self-recorded hashes, equal to the Git blobs at `PRODUCT`.
  - The 11 images, including the seed, are excluded from the Git comparison. Nothing ties `bin/nanoc_c` to those sources.
  - "Profile of PRODUCT" therefore rests on an unchecked build step.
  - 6266 total minus 6247, 11 and 1 leaves 7 guards outside the root. Those are checked only for before/after equality.
- **"Child 5431, independently selected."**
  - It comes from the target's own stderr events. It is independent of the perf data but not of the measured process.
- **"Completes all 1139 shadows."**
  - The script checks that the event value is 1139 and the exit code is 0.
  - It doesn't compare 1139 against an expected total derived from the source.
- **"Job fails only when root perf script refuses the runner-owned data."**
  - The code asserts only `conclusion == 'failure'`.
  - Without per-step conclusions or a log excerpt, "only" is unsupported.
- **Debuginfod 404s.** These are time-dependent network results the script can't reproduce.
- **"Cleanup" label.** It names the span between report-returned and dispatch-returned, and no code establishes what runs there.
- **Timestamps.**
  - "Dispatch/report begins at 9.723109s" looks mislabelled.
  - At 199 Hz, 164 cleanup samples is about 0.82 s, which fits the 0.847 s window from 9.723 to 10.570. So 9.723 is probably report-returned, not dispatch/report begin.
  - 1485 samples is roughly 7.5 s, so dispatch-start is likely near 2.2 s.
  - Name the epoch and the event for each timestamp.
- **Sample-to-time conversions.** Frequency mode adjusts the period, so don't turn counts into seconds beyond approximate language.

## The libc gap affects the allocation proposal

- Unresolved libc is 543 of 1485 shadow samples (36.6%) and 79 of 164 cleanup samples (48%).
- It is the largest single bucket, bigger than `eval_expression_impl` at 207.
- "Largest resolved" is technically accurate but invites misreading. The README should say the libc bucket is larger than any resolved symbol.
- There is no call graph, since the capture isn't `-g`. Allocator and memcpy cost in libc can't be attributed to callers.
- The data therefore can't confirm or refute an allocation-saving hypothesis for string literals. `gc_alloc` at 74 and `journal_new_handle` at 78 are only the resolved part.
- Your plan to count eligible calls and allocations first is the right one. State that explicitly.

## Hold up

The sample counts and shadow/cleanup split are sound under the retained-data and perf-reader caveats. Fix items 1, 2, 3, 4 and 6 and soften the README items above. Then the claim is accurately scoped as child PC samples, with libc unresolved and no qualification or speedup.

I correct the real reader gaps: exact delimited attribute values, one clock event plus the expected non-sampling dummy, full unfiltered7234 sample records of the clock event only, raw record-type inspection rejecting LOST/LOST_SAMPLES/THROTTLE/UNTHROTTLE, one immutable ZIP byte buffer, exact seed/perf build-ID equality, explicit libc unknown-symbol checks, exact-2 collector status and regenerated source rows. I retain the recorded libc ID. I do not accept the suggested one-evsel assertion: perf's dummy supplies process mappings without sampled clock events. I keep unclosed host-tool and qualification flags as explicit scope declarations rather than measured successes. I clarify event epochs and recorded reports below; CPU sample count is not converted into elapsed duration.
