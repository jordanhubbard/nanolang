I've read both files, the pinned workflow and the historical scripts. I've also checked the job logs against the verifier's constants, and I'm writing up the findings now.

# Review of `verify.py` / `seal.py` (ba3309, run 46328777603)

I made no edits, ran no code and contacted no services. The `scripts/ci_qualification_storage.py` source isn't available here. So I can't say what its storage index contains beyond the `archive_sha256` and `entries` fields that `verify.py` reads. That limits the nested-storage findings.

## Blocking

**B1. Every check is an `assert`, so `python -O` or `PYTHONOPTIMIZE` disables the verifier.**
- Under `-O` the manifest pin (`verify.py:193`), hashes, formats and counts all become no-ops. The script would still print a report with `archived_products_executed: False`.
- Repair: replace the asserts with a `check(cond, msg)` helper that raises. At the top of `verify.py`, add `if not __debug__: raise SystemExit(...)`. Apply the same change in `seal.py`.

**B2. The source-supplement boundary is not enforced (`seal.py:41-64`, `verify.py:131-141`).**
- `seal.py` supplements every declared `boot['sources']` name that is missing from the archive, from any Git blob at the product commit.
- Nothing restricts the path or content. A tracked `bin/*`, `obj/*`, `modules/index.json`, `.build`, a checked-in ELF or Mach-O, or a symlink blob would be accepted if its hash matched.
- `verify.py` never checks `m['source_supplement_substitutes_execution_prerequisites']`, and it never reads `matching-source-origins.json` beyond the sidecar hash.
- Repair:
  - In both `seal.py` and `verify.py`, reject supplement names under `bin/`, `obj/`, `.test_output/`, `.build/`, `_temp/`, and `modules/index.json`.
  - Reject content starting with the ELF, Mach-O or fat magic, or containing NUL bytes.
  - Require mode `100644` or `100755` from `source-tree.txt`.
  - Assert the manifest flag is `False`.

**B3. Supplements are not tied to the commit without `--repo`, which is optional (`verify.py:208-212`, `243-245`).**
- Without `--repo`, the only evidence is the archive's own `source-tree.txt` and the hashes in the archive's own `nanoc_bootstrap.json`.
- The Git blob ids recorded in the origins file are never recomputed.
- Repair: compute `sha1(b'blob %d\0' % len(content) + content)` for each supplement. Require it to equal the origins `git_blob` and the matching `source-tree.txt` line, parsed as `mode blob id\tpath` for each name. Also require that the archive's `source-tree.txt` hash is pinned in the manifest.

**B4. The `--repo` check is weaker than it looks (`verify.py:212`).**
- `git diff --exit-code PRODUCT -- <paths>` compares the working tree. It does not detect untracked files, and the path list omits `.github/actions` and docs.
- It also runs `git` against a possibly untrusted repo.
- The `ls-tree` comparison at `verify.py:244` is the real commit-identity check, so make that mandatory or replace it with B3.

**B5. Skips are pinned by value, not by suite position (`verify.py:178-182`).**
- `skips = [int(v) for v in success if v]` drops positions.
- Linux skips are [9,24,1] but sit at suites [0,9,0,24,1,0,0,0] (from `linux-cache-job.log:2007, 2017, 2022`). Darwin's historical skips are [4,22] at suites 3 and 4 (`historical-darwin.py:134`).
- A skip in the wrong suite, such as the 4-test suite, or a skip count above N, passes.
- Repair:
  - Pin a per-platform vector of 8 skip counts.
  - Assert `skipped <= ran` for each suite.
  - Pin the exact Ran sequence per platform.

**B6. `cache_discovered: 284` is a hard-coded constant (`verify.py:186-187`).**
- It is not derived from the logs. The first seven suites sum to 284 and the eighth is the 3 worker tests, but nothing checks that.
- Repair: set `discovered = sum(ran[:7])`, assert it equals 284, and assert `ran[7] == 3`. Then compute `executed = discovered - sum(skips[:7])`. I did not recompute the worker skip count.

**B7. Nested storage is only weakly enforced (`verify.py:92-118`).**
- A `.tar.gz` with no `.json` sidecar is silently skipped (`:95`).
- Zero archives gives `{'archives': 0, 'entries': 0}` and still passes.
- A missing archive is indistinguishable from an empty one.
- The result is only a total, so the real retention is not reported per archive.
- `seal.py:69-70` records whatever the verifier computed, so `spec['result']` (`verify.py:240`) is circular.
- Repair:
  - Require the expected storage-archive count per gate: 1 for cache (the historical Darwin cache archive was empty, `historical-darwin.py:141-147`), and 3 for bootstrap if those are the labels it uses. I did not confirm that bootstrap count.
  - Fail if a `.tar.gz` has no index.
  - Require the location to be under `_temp/nano-qualification-*`. `linux-cache-job.log:1997` shows `/home/runner/work/_temp/nano-qualification-…`.
  - Report per archive: name, bytes, sha256 and entry count.
  - Report the `entries == {}` case explicitly.

**B8. The job and step facts are saved but not verified (`verify.py:216-219`).**
- It checks only the job id, run id, status and conclusion. It does not check:
  - `job['name']`
  - labels
  - the artifact `name` (`c-repair-original-<os>-<gate>-<sha>`)
  - `expired`
  - the run's workflow, event or branch
  - the per-step conclusions
- Repair:
  - Assert the expected job name and the artifact name.
  - Assert that the gate's steps (bootstrap or cache) are `success` and the other gate's steps are `skipped`. The Darwin bootstrap job has step 15 skipped and step 16 successful (`darwin-bootstrap-job.json`).
  - Assert that "Require a hosted worker" succeeded.

**B9. The workflow is not bound to the run (`verify.py:208`, `seal.py:79`).**
- The gate commands (`-j1`, `bootstrap3`, the test targets, default timeouts) are checked only through log fragments. `workflow.yml` is not a manifest sidecar and is not compared to the blob in `source-tree.txt`.
- Repair: pin `.github/workflows/c-repair-original-gates.yml` as an offline-checkable blob. Compare its git blob id to the `source-tree.txt` entry.

## Moderate

- **No-C-seed check is only a substring match (`verify.py:162`).** Use an anchored regex. Also assert that no `boot['steps']` entry invokes `nanoc_c`, and that the stage structure and phase labels are as expected. At the moment it checks only `len == 17` and `exit_code == 0` (`:129`).
- **Skipped and failure text is not rejected in the bootstrap-side logs (`:163-169`).** Native and line logs are checked for exactly two and one `^OK.*$` lines. Add `skipped=`, `FAILED` and `Traceback` rejection.
- **Native format checks are shallow (`:41-47`).**
  - A 16-byte stub passes. There is no minimum header size, `phnum` or `ncmds`.
  - ELF type 3 is accepted for "executable", so a shared object passes. Require `PT_INTERP`, or at least `phnum > 0`.
  - Darwin `.so` maps to `host == 6` (`MH_DYLIB`) and would falsely reject a bundle.
  - The `tools` family has no format check at all (`:225-236`). `selected-tools` extras are not rejected by count (`:229`). The historical script did check `len(retained) == len(before) == 7`.
- **Missing-observation and scope fields are never read.** `m['missing_observation']` and `m['schema']` are ignored, and the report omits any Darwin-cache statement. Assert `darwin-cache` is not in `observations`. Return `darwin_cache_accepted: False`.
- **`safe_name` is lexical only (`:25-27`).** Reject backslashes, `//` and `.` segments, and a `:` drive prefix.
- **`Archive.prefix` is not pinned (`:76-79`).** It is derived by `endswith`. Assert it equals `nanolang/nanolang/`, as in the historical scripts.
- **No size limits on member reads.** `stream.extractfile(...).read()` at `:112` and `zip.read` at `:136` read members into memory with no cap, so a hostile tar or zip could exhaust memory.
- **Cache check is thin (`:175-188`).** It confirms Ran counts and OK lines only. It does not confirm that the cache-gate products exist.
- **`seal.py:16`** refetches artifact metadata but does not compare it to `artifacts.json` (id, digest, expiry). `verify.py:220-221` catches digest and size mismatches later.
- **`seal.py:72`** copies `run.json` without an API cross-check.
- **`seal.py:86-87`** seals but never runs the full `verify()` end-to-end afterwards. Add a final process-level run.
- **`seal.py:53-54`** `writestr` stamps the current time, so `matching-sources.zip` is not reproducible. Use fixed `ZipInfo` dates.

## Expected, not blocking

- `MANIFEST_SHA256 = 'TO_BE_SEALED'` makes `verify()` fail closed at `:193`. That is correct for the unsealed state.
- The `manifest.json`, parts, API files, `matching-sources.zip` and the like are not present yet.
- `verify.py` trusts the in-repo constant as its root, so its own integrity depends on the commit.
- The Darwin cache job 141553543639 is correctly absent from `EXPECTED`. Only B-level repairs above affect the wording.
- The gate does not prove full release or platform acceptance.

## What is enforced correctly

- Whole-ZIP hash plus per-member sha256, CRC and size. Duplicate names, absolute paths and `..` are rejected.
- Job, artifact and run ids, and `head_sha`, are matched against hard-coded values.
- The tools and images before/after maps are checked, along with the hosts and artifacts in the bootstrap map.
- The 17 steps with exit code 0 and the 1800/30 timeouts are checked, together with the raw stage1 == stage2 equality and the installed `nanoc` equal to `nanoc_stage2`.
- The Ran counts for 36, 12, 2 and 6 are checked, along with the cache suite sequence [42,57,4,132,20,16,13,3] and the eight OK lines.
- ELF X64 and Mach-O ARM64 are checked on the retained executables and hosts.
- `verify.py` never executes archived products.

## Priority

Fix B1, B2, B3, B5, B6, B7 and B8 before sealing. B4 and B9 can be handled by making the git-blob checks offline, as in B3, and pinning the workflow blob.
