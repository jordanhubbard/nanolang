I could only review the snippet you pasted. Bash, Read and Grep are all disabled in this session, and the repo has no CodeGraph index. I did not see the full workflow diff, the sampled-factory step, or the ROADMAP change.

**Findings, most important first**

1. **The cache may not survive into the sampled run.** The preparation runs with `TMPDIR=tmp` inside a `TemporaryDirectory` whose prefix is `nano-native-shadows-`. The directory is deleted when the `with` block exits. If the native module cache is under `TMPDIR` or keyed on that path, it is gone before the sampled step starts, and the sampled run prepares it again inside the collector. That is the exact condition this job exists to avoid. The sampled step would also have a different `TMPDIR`, which would miss the cache even if it were kept.
   - Confirm that the cache location is persistent and independent of `TMPDIR`. If it is not, keep the directory and pass the same `TMPDIR` to the sampled run.
   - The `cache_context` text claims the cache was "prepared once ... before sampling". That claim depends on this.
   - Nothing in the snippet checks that the cache exists afterwards. Cheap guards would be listing the cache directory, or recording a before/after file inventory in `cache-preparation.json`.

2. **The `1139` assertion is loose.** `b'"value":1139' in stderr` also matches `"value":11390`, and any other field whose value is 1139. Anchor it to the phase-trace record that holds the shadow count, for example `re.search(rb'"value":1139\b', ...)` tied to that key. Exit code 0 plus unchanged images does not prove all shadows ran.

3. **A failed `communicate()` can hide the real error.** In the `except BaseException` path, `process.communicate()` after the kill can itself raise. The `finally` block then hits an unbound `stdout` or `stderr` (a `NameError`) and masks the original exception. Initialize `stdout=stderr=b''` before the `try`.

4. **A missing `q` directory only fails late.** The seed-hash read happens before the `try`, so a missing `q` fails early and clearly. Add `q.mkdir(parents=True, exist_ok=True)` only if the directory is not guaranteed to exist from an earlier step. It is not created in this snippet.

5. **Minor: `python3 -` puts the current directory on `sys.path`.** The cwd is the repo root. `python3 -I -` is safer. The code here is yours, so this is low risk.

**What looks correct for the stated scope**

- The preparation uses the original full factory at 60 s per shadow and 300 s for the command, without gprofng.
- The seed hash is checked before the run, and the five binaries are hashed before and after.
- The process group is killed on any exception.
- The `finally` block retains stdout, stderr and the JSON status.
- `qualification=False` and `sampled=False` are recorded.
- The step's 7-minute timeout leaves headroom over the 300 s command.
- The metadata counts are consistent: `run_count=2`, one sampled run, one preparation run.
- Nothing touches the 10 s gate, the source flags, the capture policy, or a cache bypass. No speedup is claimed.

Fix item 1 first. Items 2 and 3 are quick edits.
