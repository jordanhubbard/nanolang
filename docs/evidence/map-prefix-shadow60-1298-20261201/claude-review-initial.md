I read this without running anything, so these are findings from the reader code and the printed output. They are ordered by how much each could let a false claim through.

## False-acceptance gaps

1. **The measured interpreter is the retained seed, not the pinned source.**
   - `bin/nanoc_c` compiles the emitter and runs the shadows itself, so the 9.7 s and 0.94 s come from the interpreter inside that binary.
   - The reader guards `src/env.c`, `value_journal.inc` and similar against b73 blobs, which implies "b73 source was measured." Nothing ties the seed binary to those sources.
   - `source-artifact.json` is only compared to a hard-coded id and digest string. The reader never checks that artifact's run `head_sha`, its conclusion, or that it contains a `bin/nanoc_c` with `c8b42471…`.
   - Either state that the result characterizes seed `c8b4…` of unverified build provenance, or verify the provenance.

2. **Only the ZIP is pinned.**
   - `artifact.json`, `run.json` and `jobs.json` are unauthenticated local files with no hash pin.
   - The checks that the run succeeded, `head_sha == b39` and the job count are therefore consistency checks against files anyone could have written.
   - Pin their hashes, or record that they are copied API output.

3. **Git verification is weaker than it looks.**
   - It does not set `GIT_NO_REPLACE_OBJECTS=1`, so replace refs in `--repo` can change what `ls-tree`, `cat-file` and `show` return.
   - `cat-file --batch` echoes the requested sha in its header, so `header[0]==tree[name]` proves nothing about the body. Compute `sha1(b"blob %d\0"+body)` and compare it to the tree sha.
   - `ls-tree -r` is run without `-z`. Paths that git C-quotes (non-ASCII, quotes) won't match the guard keys. They fall out of `selected` silently.
   - Completeness is never asserted. The reader requires only 5 named files to be present. It never checks `set(selected)==set(tree)`, and it never checks that the guard has no extra keys. The 6257 count only reconciles by hand (6240 + 11 images + `run.py` + 5 tools).
   - It never checks that `git diff --name-status b73 b39` touches only observer files. Anything changed between the two commits and not guarded would go unseen.

4. **Several members are read but never asserted.**
   - `admission` is loaded and discarded, so it is only proven to be valid JSON.
   - `storage.json`, `support-build.log`, `capture-assembler-checks/*`, `validated-profile.json` and the original/fixed admission outputs are never examined.
   - `cache-before` has 3 files, but no assertion says whether that is expected. Timing is reported as if cold, yet 3 pre-existing cache files could change it.
   - `NANO_BUILD_CACHE` is None, so say which cache these files belong to.

5. **The "failed on GCC and Clang" claim has no support in this reader.**
   - It checks only `original-factory.json` for `exit_code==1`, `guards_equal` and `factory_command_passed is False`. It records no cause, and it makes no check that the 10 s deadline (rather than OOM or a missing tool) was why it failed.
   - `original_release_shadow_seconds==10` is a self-reported field.
   - There is no Clang evidence at all. The diagnostic ran with `CC=gcc`, once, so nothing here speaks to Clang.

6. **The toolchain identity is thin.**
   - `selected-as` is `7e9edb…`, but the guarded `x86_64-linux-gnu-as` is `47d12c…`. The reader doesn't reconcile them, so the assembler that was actually used is unclear.
   - Tool guards are checked only as "5 values of length 64". The reader doesn't confirm that `gcc` resolves through `PATH` to `gcc-15`.
   - `cc1`, `collect2`, libc and the headers are not guarded.
   - `LD_PRELOAD`, `LD_LIBRARY_PATH`, `PATH`, `CPATH` and `LIBRARY_PATH` are not in the env-null list. That matters because `nano_as_capture.so` is in play.
   - You already disclose that these hashes aren't captured bytes. This is a separate point about what they cover.

7. **"Success" is not independently established.**
   - The pass count is never read. 1139 is *selected*, not passed.
   - Success rests on `exit_code==0`, stderr events with `value==1` (undefined semantics) and the self-written `aggregate_success`. stdout is empty.
   - The absence of the string `'I stopped shadow execution'` is a weak negative check.

## Overclaims in the output

- **Gate booleans are literals.** `qualification=False` and `original_release_gate_passed=False` are printed as constants. Derive a field instead, for example `dispatch_returned_gt_original_10s: true`. The data already shows 10.64 s > 10 s, and 10.95 s at the supervisor status.
- **The time anchor is not the process start.** It is the parent's start clock, and `dispatch-start` is only 52 µs after it. The 41.3 s command time against 10.9 s of shadow leaves about 30 s unlabeled. Say whether the original 10 s deadline uses the same anchor.
- **`supervisor-status` is not child exit time.** The 0.30 s from `flush-end` includes reaping and the supervisor's own emit. Don't attribute it to teardown cost.
- **The 9.70 s is not pure test execution.** `dispatch-start` to `report-start` includes setup, so don't call it test execution. The 0.94 s after `report-returned` is unexplained.
- **One sample, 6% over the limit, on an unidentified runner.** `run_count==1`. Only OS and arch are checked, with no CPU, core count or runner identity. 10.64 s vs 10 s can't separate a real overrun from variance.
- **`guarded_images` is a misnomer.** The ELF check is a 6-byte header plus `e_machine`, and the `.a` files get no check at all.

The ordering and monotonicity checks, the exact `run.py` reconstruction from the workflow and the event parsing look sound. Their failures would be false rejections rather than false acceptances.
