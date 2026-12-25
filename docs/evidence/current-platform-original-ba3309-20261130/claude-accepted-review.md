# Review: four-job original qualification archives (ba3309 / run 46328777603)

**Verdict: no blocking findings for the bounded four-job archive observation.** Three claims need rewording before the approval text is final (items 1 to 3). This review covers only the source and reports you supplied. I ran nothing and read no archive bytes, so I am relying on the reports and controls you gave me.

## What I checked in the code

- **Archive binding.** Part hashes, whole-archive hashes and API `digest`/`size` are chained. Every member is checked by size, SHA256 and CRC, and artifact name, run, head SHA and job ID are tied together. I found no path that accepts a changed part or manifest.
- **Source binding.**
  - The sealed `source-tree.txt` is reduced to a Git tree hash and compared with the run's `head_commit.tree_id`.
  - The 1386 supplemented sources are checked against both the producer's SHA256 guards and the Git blob hashes. `source_text` rejects non-regular modes, ELF/Mach-O magic, generated paths and `modules/index.json`.
  - `check_source_selection` rejects a shrunken or padded 1387-name set, and the index must come from the platform's own archive.
- **Image profiles.** The Mach-O segment parse is correct: `initprot` is at offset 60, and `LC_MAIN` `entryoff` is a file offset compared to `fileoff`/`filesz`. The ELF PT_LOAD parse and entry-in-executable-segment check are also correct.
- **Test counts.**
  - The count-to-terminal-status pairing is strict. It rejects interleaved or failed terminal lines, and the shared iterator forces job-log order.
  - Bootstrap suites require plain `OK` with no skips.
  - The cache counts sum to the stated totals, 42+57+4+132+20+16+13 = 284.
- **Storage.** Storage triples are checked as complete and exact. Journal order, temp-root name and parent, command vector and return code are all verified.
- **Job steps.** The step-name set is closed, and per-platform skipped versus success steps are exact.

## Conditions on the claims (not blocking the observation)

1. **"Full cache" overstates coverage.**
   - The runs executed 250 of 284 tests on Linux and 258 of 284 on Darwin.
   - The skip vectors in `check_cache` are constants copied from the observed runs, so that check is circular.
   - Most of those recipes run without `-v`, so no skip reasons are in the logs.
   - Linux skips 9 module-cache tests that Darwin runs. Darwin skips the 4 `linux_link_cache` tests, which is expected. The 24 versus 22 skips in the 132-test suite are unexplained.
   - Word it as "completed, N skipped, reasons not bound".
   - If you want more, enumerate the `skipUnless`/`skip` conditions in the sealed source statically.
2. **Darwin used a different checkout from Linux.**
   - Darwin used a sparse checkout that excludes `docs/evidence/`. Linux was a full checkout.
   - Any dependence of the skips on that difference is unexamined.
   - Make no cross-platform test-equivalence claim.
3. **Claims the supplied reports do not bind.**
   - **"Ordinary10"** is not read from any report. The receipt only carries 1800 and 30. Cite the `Makefile.gnu` line, which was not in my excerpts, or drop it.
   - **"No-C-seed"** rests on one log line from `verify-no-seed.sh` (hello compile with `bin/nanoc_c` hidden). The `SENTINEL_BOOTSTRAP3` recipe was not in my excerpts, so I cannot confirm how it invokes the script. The claim says nothing about whether a host `cc` was used.

## Limits to keep in the approval text

- Only the four artifact metadata files were re-fetched fresh at sealing. `run.json`, the job JSONs and the job logs are captured copies. The log-to-job tie is only `PRODUCT in log` plus matching count and timing rows, which is adequate but not signed.
- The tree-to-commit link comes from the captured `run.json` `tree_id` in offline replay. It is also checked against `git ls-tree` when `--repo` is given.
- `darwin_cache_accepted`, `current_inputs_checked` and `archived_products_executed` are literals in the report, not measurements.
- Linux and Darwin raw Stage2 sizes differ (1,064,180 versus 1,064,204). Stage1 == Stage2 is therefore a within-platform claim only.
- `modules/index.json` is only consistent with the producer's own hash, not derived from source.
- Image checks are structural only, and the selected external tools are not profiled. The "Darwin ARM64" claim rests on the Mach-O cputype of the product images plus the runner label, not on `uname`.
- `verify.py` is trusted only via its externally recorded hash (2e02…76b6). `test_reader.py` is not in the manifest.

With those wordings, approving only this four-job observation is justified. No release, compiler or VM proof is implied.
