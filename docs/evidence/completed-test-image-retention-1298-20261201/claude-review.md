# Review of the completed-test-image retention receipt

This is read-only. I read the README, `restore.py`, `executed-controller.py`, `verify.py`, `result.json`, `verification.json`, `restoration-controls.json`, `worker.json`, the control stdout and stderr, and the file listing. I did not execute anything, open any `.gz`, or access the private export. Nothing I describe as verified was re-checked by me.

## What is actually verified, and by whom

- **Verified in Git by `verify.py` (metadata only).** It never touches an archive or image.
  - Sums and arithmetic: 70 entries; raw minus packed bytes equals logical bytes reclaimed (1,779,514,784 − 379,637,770 = 1,399,877,014); the allocated-bytes sum.
  - The two protected-input lists are equal and number 6357.
  - Four terminal receipts hash to the inventory's recorded values (the one check that reads real retained content).
  - Process-scan files have empty `references`.
  - The per-image digests are only checked for 64-hex shape (`verify.py:18-19`).
- **Attested, not re-derivable here.**
  - `verification.json` (70 reverified, 6357 byte-equal, 4 terminal receipts) is constants that `verify.py` merely compares. No transcript of the controller's full byte-verify run is retained in this directory.
  - The four control booleans (`mode_and_mtime_match`, inode preserved, mismatch preserved, corrupt archive produced no output) are only booleans plus exit codes. The stdout shows counts, and the stderr shows the intended refusals. The harness that measured inodes, mtimes and absence of output is not retained.
- **Actually private-data verified, by an earlier execution only.** The 70 archive and image hashes, and the 6357 on-disk inputs, were checked by the controller at run time. A reader of the Git receipt cannot repeat that without the private export.

## Concrete byte-loss and overwrite risks

1. **Single copy after the unlink.** The controller removes each original only after `digest(packed, True) == sha256` and an identity recheck (`executed-controller.py:69-79`). From then on the only bytes are the 70 `.retained.gz` files beside the original paths, on the filesystem that previously hit ENOSPC, and not in Git. There is no second copy or scrub. Deleting or cleaning that export loses the images permanently. The README says "not duplicated in Git" but does not call out the single-copy risk.
2. **Stale-state unlink motive.** Free space was 414 MiB initially but 14.07 GB immediately before packing, with no cause established. The README says so. The unlink was therefore an irreversible-without-restore step taken after the pressure had eased. That is a justification question, not a loss, because the archive hashes were verified first.
3. **`restore.py`'s lease gate is advisory.** It only requires `lease.current`, fence above 0, and an `expires` in the future (`:5-7`). Any file with those fields passes, and the fence is not bound to 183. The README's "requires a fresh live worker receipt" overstates it, though it adds that operator checks remain mandatory. The retained `worker.json` expired at 16:30:59Z, so it would be refused now.
2. **Restore is otherwise safe against overwrite.** It preflights every target before writing: existing targets must match their hash, archives must match both hashes, and free space is checked (`:11-17`). It writes to a `.restore.partial` opened with `xb`, fsyncs, applies mode and times, hashes, and then `os.link`s non-destructively (`:22-26`). A mismatch, a dangling symlink at the target or a crash leaves a partial file that blocks later runs until inspected, and nothing is overwritten.
3. **Smaller `restore.py` edges.**
   - Mode 0 is accepted (`:13`, versus `0 < mode` in `verify.py:16`). A mode-0 file would then fail its own post-chmod hash and leave a partial. Inventory only selected executables, so mode 0 should not occur.
   - It needs Python 3.11 or later for `hashlib.file_digest`.
   - uid and gid are recorded but not restored.
   - A failure partway through a multi-image restore leaves earlier images restored.
4. **`executed-controller.py` restore mode is weaker than `restore.py`.** It has no whole-set preflight and fewer containment checks (`:86-95`). The README says it is provenance, not a runner; keep it that way.
5. **The unlink-time reference scan is bounded.** It inspects only accessible local processes' command, cwd, exe and fds (`:21-45`), as the README states. The identity recheck is stat-based, though the archive-hash equality makes that moot for byte preservation.

## Binding and overclaim notes

- **The executed scripts are not hash-bound to the Git copies.** No manifest covers `restore.py` or `executed-controller.py`. The control tracebacks quote `restore.py` lines 15 and 16, and both lines match the Git copy's text, which supports equality but does not prove it. Pack, verify and inventory have no retained transcripts.
- **"I hold local worker 183 throughout"** is unverifiable offline. `worker.json` shows the reservation and its expiry, not how long it was held.
- **Free-space arithmetic is consistent.** The rise from 14,068,047,872 to 15,465,803,776 is 1,397,755,904, within 8 KiB of the reported 1,397,764,096 allocated bytes reclaimed. The README correctly does not attribute the larger 15 GB figure to this action.

## Suggested wording fixes

Describe the controls and the 70-image reverification as attested by the earlier run, not by `verify.py`. Say the lease gate checks a file's fields, not live authority. State plainly that the retained archives are a single copy in the private export, and add a hash of `restore.py` and `executed-controller.py` to a manifest.