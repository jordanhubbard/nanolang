# Review of the reader/sealer snapshot

**Verdict:** I found no blocking false-acceptance bug in the parser, storage or tree controls, and each prior finding is addressed. I do have five hardening items, one of which (#1) should be fixed before the final acceptance review. This is a read-through of the source only. I executed nothing, and I make no claim about real archive bytes.

## Prior findings

| Prior finding | Status |
|---|---|
| Ran/OK parsing could shift or miss statuses | Fixed. `unittest_results` tokenizes `Ran`, `OK` and `FAILED` lines in one pass and requires strict pairing. Odd counts, `FAILED`, a Ran/Ran pair and interleaved text between a summary and its status are all refused. |
| Missing bootstrap image, tool, artifact or host names | Fixed. The tool, artifact and host sets, including the Linux-only capture library, are exact, and six distinct host module names are required. |
| Tree not Git-commit-bound offline | Mostly fixed. `git_tree_id` is correct: dirs sort with a trailing `/`, gitlinks sort as files, and the mode is `40000`. It is compared against `run.json`'s `head_commit.tree_id`. See #2. |
| Incomplete storage triples | Fixed. `actual == triples` over the storage prefix catches orphans. The label, command, temp-root and event-order checks are strict. |
| Sparse current-input false claim | Fixed. It requires `H` status in `ls-files -v`, refuses ignored untracked files, and the report only sets `current_inputs_checked` when the option was used. |
| Pin-writing interrupt window | Fixed. The candidate is replayed, then atomically replaced, and `BaseException` leaves `verify.py` as `TO_BE_SEALED`. See #3. |
| API job logs not required | Partly fixed. See #4. |

## Findings to fix or consciously accept

1. **`check_job` leaves steps outside its lists unconstrained.** A step with `continue-on-error` that ended `failure`, or a step you did not list, still passes while the job is green. Add `assert all(r['conclusion'] in ('success','skipped') for r in job['steps'])`. If the original workflow's step list is fixed, also assert the exact step-name set.

2. **The `--repo` comparison and the tree identity are weaker than the unit test.**
   - `ls-tree -r PRODUCT` in `verify()` omits `--full-tree`. The test already hit this failure when run from a subdirectory. `--repo` into a subdirectory gives a false reject, which fails closed but is avoidable.
   - Add `-c core.quotepath=true` so the byte-equality with `source-tree.txt` does not depend on local config.
   - Assert `run['head_commit']['id'] == PRODUCT`. Only `head_sha` and `tree_id` are bound now, so the tree ID's tie to the product commit rests on the GitHub API object.
   - `tree_entries` uses `splitlines()`, which also splits on `\x85`, `\u2028` and similar characters. That would corrupt names if the capture used `quotepath=false`. Use `split('\n')`.
   - The `--current-inputs` path list is a fixed set of directories. Other root-level inputs are not covered. That is acceptable because no claim is made for this checkout, but the option's help text should say it is limited to the listed paths.

3. **Sealing transaction.**
   - On failure the `.verify-candidate-*.py` file stays in the capsule with a live pin in it. Delete it or rename it to a clearly non-verifier name next to the `.failure.json`.
   - `mkstemp` creates the file with mode `0600`, and `replace` carries that onto `verify.py`. Copy the original mode with `os.chmod`.
   - Fsync the directory after the rename.
   - Assert that `text.count("MANIFEST_SHA256 = 'TO_BE_SEALED'") == 1`.
   - Run the candidate with `-I`.
   - Print the sha256 of the published `verify.py` for external pinning.

4. **The job-log cross-check is weak.** It matches only `Ran N tests in Xs` substrings plus `PRODUCT in job_log`. The `OK (skipped=N)` status lines, which carry the platform-skip claim, are not cross-bound to the API job log. The log is also not tied to its own job beyond those substrings. Add a regex check of each status line against the job log, allowing for timestamp prefixes.

5. **Test portability.** `test_complete_zip_member_hashes_are_required` patches `ROOT` with an unresolved temp path while `local()` resolves symlinks. That would false-fail on macOS `/var`. The pinned-tree test also requires `PRODUCT` to be present in the repo containing `ROOT`.

## Parser behaviour on odd input

These all fail closed, so they are not bugs. They are worth knowing when real logs arrive:
- `OK (expected failures=…)` is refused.
- CRLF line endings are refused, because the `Ran` line's trailing `\r` breaks the `fullmatch`.
- A stray `OK` or `Ran` line printed by a test is refused.
- The source-selection predicate in `check_source_selection` does not exclude `bin`/`obj`/`_temp` path parts, but `source_text` does. That gives a consistent reject.

## Explicit limitations (not claimed by the source)

- **Cache gates:** `check_cache` does not byte-bind any executed test or product file to `PRODUCT`. Source binding exists only for the bootstrap `sources` selection. The cache-gate claim therefore rests on `head_sha`, the job metadata, the log counts and the hardcoded skip vectors. The skip vectors are counts only, not which tests were skipped.
- **Workflow semantics:** `workflow.yml` is bound to the product tree but not parsed. Selectors, deadlines and `if:` conditions are not compared against the expected values. Only the 1800s and 30s timeouts and the storage-journal `make` commands are checked.
- **Recorded values:** `compiler`, `cflags`, `ldflags` and `module_build_cache` are copied into the result and compared with the manifest, so they are self-consistency only. The contents of `tools-before.json` (which external tools) are also unconstrained.
- **Host module identity:** host names are taken from the filename. They are not tied to the `modules/<name>/.build` directory.
- **Native image checks:** these are structural only. Section headers and Mach-O dylib commands are not validated.
- **Pending evidence:** the fixed archive prefix, strict tar and source path admission, and hardlink size semantics in tar manifests are pending real bytes. The zero-archive, non-executed status stands.
