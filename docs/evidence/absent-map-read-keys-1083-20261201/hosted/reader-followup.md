**No blocking defects found.** I read both files as source only and ran nothing. The remaining items are mismatches between what the readers do and what you claim, so fix them or narrow the wording.

**Claims the code doesn't fully back**

1. **New reader, "refuses duplicate conflicting paths".**
   - Duplicates are only rejected inside one ELF, via `sum(len(paths)) == len(actual)`.
   - The `external` dict is assigned from `selected_tools`, then `producer_hosts`, then `product_hosts`, and a later assignment silently replaces an earlier one.
   - A `producer_hosts` entry that is overwritten is only checked against `meta`, never against `inputs_before`.
   - Fix: assert `name not in external`, or that the retained path is identical, before each assignment.
2. **New reader, "exact typechecker overlay for every role copy".**
   - The overlay comparison sits inside the `source_values` loop, so it only runs if `src_nano/typecheck.nano` is a tracked, guarded input.
   - Fix: add `assert 'src_nano/typecheck.nano' in source_values` so the overlay check can't be skipped.
3. **Old reader, "precisely four SIGABRT controls".**
   - This is bound only by the opaque 224-status SHA-256, plus `returncode == expected` for each command.
   - Nothing in the reader states or counts the four aborts.
   - Fix: add an explicit count assertion, for example exactly four abort statuses (whichever of -6 or 134 you record) and zero other signal statuses. Otherwise describe the claim as hash-bound.
4. **New reader, stderr of controls and reports.**
   - Stdout is compared exactly and stderr is bound by hash to the command row. The old reader additionally asserts empty stderr on its entry commands.
   - The new reader never asserts that stderr is empty for the 10 controls and 240 reports.
   - Exit 0 with `-fno-sanitize-recover=all` makes a sanitizer diagnostic unlikely. Add the one-line check if you want to claim clean stderr.

**Cosmetic only**

- In `source_names`, `k[len(original_root)+1:] in tracked` is evaluated before the `startswith(original_root+'/')` check. A key outside the root could in theory slice to a tracked name and cause a spurious failure. It can't cause a false acceptance. Reorder the conditions.
- The `prefix` derived from `endswith('.test_output/original-map-pair/result.json')` is not required to be empty or end in `/`. This is harmless given the single-marker assertion.

**Limitations, not claims**

You don't claim any of these, so none is a defect. Keep them out of the wording:

- Bare `gcc`, `make` and `python3` are not proven to resolve to the recorded `gcc-15`, `make` and `python3.14` paths.
- The `ld` query returns `x86_64-linux-gnu-ld`, while the hashed tool is `ld.bfd`. The reader doesn't prove the symlink relationship.
- `libasan`, `libubsan`, libc and the runner image are not custody-bound.
- The old reader's external-tool live guards are recorded only.
- The GitHub API metadata, the run and job JSON, and your pinned Git helper are trusted inputs.
- Both readers check x86-64 ELF headers and `__asan_init` / `__ubsan_handle` symbol presence. They do not prove sanitizer behaviour.
- The compiler-name substring check on `compiler.txt` is weak, but you don't rely on it for custody.

Everything else you listed matches the code as written: Git-bound tracked bytes, provider and state-hash ties, 7-command and 224-command argv and flag pins, 268 commands, 14 builds at 600 seconds, 270 admissions, and the index bound to both role copies and the live guard hash.
