## Review of the unsealed reader/sealer preparation (ba3309aa87, run 46328777603)

I found no blocking false-acceptance bug that would let a wrong archive pass. There are several places where the reader accepts less than it appears to bind, and a few assumptions that would make the first real replay refuse faithful bytes. This was read-only. I executed nothing, opened no archive bytes, and used no network.

I agree with the triage on the six hosts. `bootstrap-producer.py:192-221` takes them from `HOST_MODULES`, requires each parent directory to start with `.nano-gen-`, and requires each module name to be in the metadata. Strict native admission for `boot['hosts']` is therefore justified, and I don't recommend broadening it. My `image()` offset checks against ELF64 and Mach-O-64 all look correct on reading.

### Should fix before sealing

1. **Ran/OK pairing is not paired** (`verify.py:233-234, 286, 290, 301, 311`).
   - `Ran` lines and `OK` lines are collected separately, then zipped by position.
   - A stray column-0 `OK` could stand in for a missing one. In the cache log that would also shift the skip counts onto the wrong suites.
   - Use one regex that captures the `Ran N tests in Xs` line, a blank line, and the `OK` line together, and reuse it for native, line-splitting, array and cache.
   - Native `^OK.*$ == ['OK','OK']` already refuses skips, which is conservative and fine.
   - Record the results from the paired parse in the manifest.

2. **The receipt is only partly bound** (`verify.py:237-294`).
   - `boot['artifacts']` and `boot['tools']` are checked only for the keys that happen to be present. A missing key leaves `nanoc_stage1`, `nanoc_stage2` and the `.nvm` files unbound to the receipt. Assert the exact key sets: five artifacts, and the producer's `tool_inputs` names (plus `nano_as_capture.so` on Linux).
   - `len(hosts)==6` allows duplicates of one module and a missing module. Derive the module name as the producer does (`name.removeprefix('lib').split('.')[0]`) and require the set to equal `HOST_MODULES` exactly.
   - Logs are not bound to `f'{i:02d}-{label}.log'` under `boot['work']`. Assert that, and assert `interrupted_or_timed_out` is absent from every step.
   - Assert the archive has no `unexpected-native-compiler` member. It is the producer's marker for native code generation during a VM generation, and checking it directly is cheap.
   - Assert exactly one `obj/bootstrap-nanoisa/run-*` directory.
   - Record `compiler`, `cflags`, `ldflags` and `module_build_cache` in the result, so the manifest pins them. A cache outside the root would currently raise `ValueError` at `relative_to`, with no clear message.

3. **The tree is not tied to the commit without `--repo`** (`verify.py:395-400`).
   - Without `--repo`, nothing ties `source-tree.txt` to the product commit; the blob checks only compare it with itself. A reader could compute the Git tree OID from the `ls-tree -r` text. That is a small recursive hash that never touches the repository.
   - Compare the OID to `run.json.head_commit.tree_id` (`831bb69d…`).
   - Also assert `run.path == '.github/workflows/c-repair-original-gates.yml'`, `run.repository.full_name`, and that the artifact URL belongs to the same repository.
   - Archive-resident source members are bound only to the receipt hash. Require `git_blob == tree` for any such member other than `modules/index.json`.

4. **Storage membership is not a closed set** (`verify.py:178-183`).
   - The scan iterates only `*.tar.gz` names. A stray `.jsonl`, `.json` or `.partial`, an unexpected `retained_*` journal, or any member outside the `nanolang/nanolang/` prefix would go unnoticed.
   - Examples are `_temp/nano-*` retained roots and `emitter-setup-diagnostic.*`.
   - Require each storage-directory member to be exactly one `{archive, archive.json, journal.jsonl}` triple. Reject everything else, including `.partial`.
   - Also check that `temporary_root`'s parent is the runner `_temp` directory. Today only the basename is checked.

5. **`--current-inputs` can pass vacuously** (`verify.py:411-417`).
   - `git diff <PRODUCT> -- paths` ignores skip-worktree paths, and your checkout is sparse. For those paths it succeeds without having compared anything. Do not read that as present-day equality.
   - `ls-files --others --exclude-standard` also hides ignored untracked inputs.
   - `examples/` is outside the path list, but bootstrap compiles `examples/language/nl_hello.nano`.
   - Either report how many paths were unmaterialized and refuse a "checked" claim, or add `git diff --cached` plus the ignored-file listing.
   - You already say you don't claim current-input equality, so this only has to stay honest in the output.

6. **Seal transaction behavior** (`seal.py:30-120`).
   - Failure paths leave `manifest.json`, parts, sidecars, `run.json`, the copied sources and `seal-failure.json` behind. A later successful seal does not delete the stale `seal-failure.json`. Build in a scratch directory and rename into place, or clean up on both paths.
   - The `verify.py` rewrite is not atomic. Write to a temporary file, fsync, then `os.replace`.
   - The `try` starts after the pin is written (line 114). Cover the span from the write through the replay so an interrupt cannot leave a pinned, unreplayed verifier.
   - Pass `encoding='utf-8'` to the `read_text` / `write_text` calls.
   - The final replay recomputes results with the same code that sealed them. It checks that the capsule is self-consistent, not that the code is right, and the README should say so. `verify.py`'s own pin is likewise trusted only through the commit.

7. **Job logs are hashed but never read.** `*-job.log.gz` sits in the sidecars, and `required` does not include it. Either require it, or at minimum check that it contains the head SHA and the same `Ran … OK` text as the artifact logs.

### Would block faithful inspection (these refuse; they never falsely accept)

- **Hardcoded `prefix == 'nanolang/nanolang/'`** (`verify.py:161`).
  - `upload-artifact` roots the ZIP at the common ancestor of every matched file. That is `/home/runner/work` only if something under `_temp/nano-*` actually matched.
  - If nothing matched, the prefix would be empty and every archive would refuse.
  - Allow the workspace-relative root, record the observed prefix, and classify members that fall outside it.
- **`safe_name` on tar entry names** rejects `:` and backslash (`verify.py:189`). Tar members are never extracted, so keep the absolute-path, `..` and empty-part checks but drop the Windows-name rules there. That also gives a clearer failure than an opaque assertion.
- **`CC=cc` in the command pin** is only valid if the Darwin select step does not export `CC` through `GITHUB_ENV`. The sparse worktree lacks `scripts/ci_select_capture_clang.py` and the `.github/actions` directory, which is not a source deletion. Check with `git show ba3309:scripts/ci_select_capture_clang.py` before sealing. I did not verify this.
- **No positive controls.** Ten admission controls pass, but all are negative. `image()`, `nested_storage`, the parsers and `Archive` have never accepted anything.
  - Test `image()` on a local system ELF read as plain bytes and on a handcrafted minimal Mach-O.
  - Test `nested_storage` and `Archive` against tiny synthetic ZIP/tar/journal fixtures.
  - Test the parsers on excerpts of the already-retained job logs.
  - Add a test for the permitted empty source file and for mode `100755`. `source_text` no longer asserts non-empty.

### Confirmed or retracted

- Step names and conclusions in `check_job` match the workflow and the two job JSONs I read (`linux-bootstrap`, `darwin-cache`). I did not read the other two job JSONs. Step and group status are also checked now.
- The 17 steps, the `nano_vm` indices `(1,2,3,8,9,14,15,16)` and the label list match the producer's call order. The `284 / 3` cache accounting is internally consistent.
- The storage inventory keys and journal event order match the producer, and the `Ran`/`OK` regexes assume the standard unittest text (`Ran N tests in Xs`, blank line, `OK`). I found no nested helper invocation in the current-tree `Makefile.gnu` or in the seven cache/native test modules. I did not check the ba3309 `Makefile.gnu`.

### Limitations

I opened no archive bytes, so nothing here shows an actual archive matches. The `Ran`/`OK` log text, the real upload prefix, member names containing `:`, and the `CC=cc` question are all unconfirmed against real data. I did not run the tests, so the 10/10 result is taken from `reader-preparation-tests.log`. I did not check the ba3309 `Makefile.gnu` or `.github/actions`.
