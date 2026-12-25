# Review of the repaired `verify.py`, `seal.py` and `test_reader.py` (ba3309, run 46328777603)

I read only. I ran nothing, edited nothing and contacted no services. I read `verify.py`, `seal.py`, `test_reader.py`, `workflow.yml`, `storage-producer.py` and `review.json`. I also checked the verifier's log constants against the three `*-job.log` files.

I could not read `bootstrap_nanoisa.py`, so `boot['hosts']` and `boot['sources']` contents are unseen. Findings that depend on them are marked.

## Concrete blockers and incorrect assumptions

**1. Host closures get a stricter format check than your stated model allows (`verify.py:266-270`).**
- `check_bootstrap` calls `image(raw, platform, 'host')` on every `boot['hosts']` entry. You say selected host tools can be wrappers or universal images, and that only byte identity and the copied-member set are checked. The code does more than that.
- Darwin `host` accepts only thin arm64 `MH_DYLIB` or `MH_BUNDLE` (filetype 6 or 8, `verify.py:106`). It rejects fat/universal binaries (`cafebabe`) and ordinary `MH_EXECUTE` tools.
- Linux `host` accepts only 64-bit `ET_DYN` ELF (`verify.py:83`). It rejects non-PIE `ET_EXEC` binaries and shebang wrappers.
- Whether this fires depends on what the six hosts are. I could not confirm that.
- Fix: for `boot['hosts']`, keep only the hash and copied-member checks. Or give `host` its own rule: any ELF, thin Mach-O, fat Mach-O or `#!` script, with bounds validation only where it applies. Keep the strict `object`/`host`/`executable` checks for `images-*`, where you build the files yourself.
- No test exercises a valid ELF or Mach-O. The suite has only the truncated refusal, so an over-strict `image()` goes undetected. Add synthetic minimal valid ELF and Mach-O fixtures (thin and fat) and assert acceptance. Also add refusal cases for `check_cache` skip vectors and `nested_storage`, which are untested.

**2. The `--repo` path has to work, and may not (`seal.py:105`, `verify.py:403-410`).**
- `seal.py` ends with `verify.py --repo <repo>` under `check=True`.
- In `/var/tmp/nanolang-darwin-publication-qkk55gi3`, a glob finds `Makefile.gnu`, `tests/bootstrap_native_guard.py` and `src_nano/nanoc_v06.nano`.
- It does not find `scripts/bootstrap_nanoisa.py`, `scripts/ci_qualification_storage.py`, `scripts/verify_no_nanoc_c.sh` or `.github/workflows/c-repair-original-gates.yml`.
- If that checkout is not sparse with skip-worktree, `git diff PRODUCT -- scripts .github` will fail at the very last sealing step, and the sealed `verify.py` will already be written.
- Confirm the checkout state before sealing, or make the final run not depend on the working tree. Also make `seal.py` run `verify.py` before it patches `MANIFEST_SHA256`, or restore on failure. Currently a failure leaves a patched `verify.py`.

**3. The job and runner field checks are narrower than described (`verify.py:321-352`).**
- `check_job` checks id, `run_id`, attempt, status, conclusion, name, labels and the step conclusions.
- It does not check `head_sha`, `workflow_name`, `runner_name` or `runner_group_name` on the job. It does not check step `status == 'completed'` either.
- If the claim "exact runner fields" is meant literally, the check is not there. Pin `head_sha`, `workflow_name` and the runner group, which should show the hosted pool, not a self-hosted one.
- `run.json` is checked for event, branch, name and attempt, but not `status`. At capture it was presumably `in_progress` because of the Darwin cache job. Pin it, since it supports the `missing_observation` claim.

**4. Storage journal checks are still looser than the producer allows (`verify.py:205-221`).**

The label counts are confirmed. The job logs show exactly `original-bootstrap`, `original-native-suites` and `compiler-line-splitting` for bootstrap, and `original-cache-workers` for cache. No `tests.*` unittest-mode labels appear. Remaining gaps:
- Only the first and last events and one `after` are checked. The producer emits `before`, `running*`, `after`, `archived`. Assert that order and no `retained_*` events.
- `events[-1]['archive']` basename and `temporary_root` basename are never compared to the tar name. Neither is `temporary_root` compared to the terminal log line `I retain <label> temporary evidence at <root>`. That log line exists in all three job logs.
- The command is checked only by prefix, `-j1` and target tail. The `CC=` element is unpinned.
- `safe_name` on tar entry names rejects `:`. A legitimate temp file with a colon would fail closed. That is acceptable, but the cause will be obscure.
- Nothing asserts that no `_temp/nano-*` members exist in the artifact. A successful gate removes its root. Remaining ones indicate a retained or failed root. A check that all members start with `nanolang/nanolang/` would close this.

## Smaller issues

- **Skip vector for Darwin cache is dead code (`verify.py:298`).** `EXPECTED` has no Darwin cache, so the vector `[0,0,4,22,...]` is unreachable. It is also unverified here. Remove it or mark it non-authoritative so it is not mistaken for evidence.
- **Ran/OK pairing is positional only (`verify.py:293-299`).** It counts eight `Ran` lines and eight `OK` lines separately. A single regex that matches `Ran N tests in …s\n\nOK(…)` as one unit would pair them exactly. I checked the Linux cache log. It matches your vector: 42/0, 57/9, 4/0, 132/24, 20/1, 16/0, 13/0, 3/0. The 284 and 3 figures also match.
- **`assert raw` in `source_text` (`verify.py:73`).** It refuses a legitimately empty tracked `.h`, `.inc` or `.json` file. It fails closed, so it is safe. But it would abort sealing if one exists.
- **Source supplements are the bulk of the sources (`seal.py:51-62`).** `workflow.yml` uploads only `.test_output`, `bin/*`, `obj/`, `modules/index.json` and `.build`. So almost all of the 1385 `boot['sources']` come from Git blobs. The design is sound because each is tied to the job's recorded SHA256 and to the tree. Describe it that way. Any path outside the allowed roots, or a dotfile or empty file, will abort at seal time rather than pass silently.
- **`source-tree.txt` is not tied to the product commit offline.** Without `--repo`, nothing links the tree to the PRODUCT commit beyond the artifact's own `revision.txt`. You could pin the tree OID too.
- **`job.json` and `run.json` are unauthenticated captures.** Only the artifact digest is cryptographically tied to GitHub. State that in the README.
- **`seal.py:105`** uses `python3` from PATH, not `sys.executable`.
- **`verify.py` is not pinned by anything it contains.** `MANIFEST_SHA256` lives in `verify.py` itself, so the commit is the trust root. That is unavoidable, but say so.

## Checked and looks correct

- **ELF header offsets.** `e_entry` at 24, `e_phoff` at 32, `e_shoff` at 40, `e_ehsize` at 52, `e_phentsize` at 54, `e_phnum` at 56, `e_shentsize` at 58 and `e_shnum` at 60 are all right. PT_LOAD flag bit 1 is the execute bit.
- **Mach-O offsets.** The segment `initprot` field at 60 is right, with execute as bit 4. `LC_MAIN` entryoff is treated as a file offset against `fileoff`/`filesize`, which is correct. The `sizeofcmds` accounting is right.
- **Storage inventory comparison** matches `storage-producer.py`: same `mode`, `kind`, `size` and `sha256` keys, and the journal name is `root.name + '.jsonl'`.
- **Step names** in `check_job` match the workflow, including the conditional ones. `Localize a refused emitter setup` and `Print retained bootstrap failure logs` are correctly expected skipped on success.
- **Selected-tools naming** (`i-<name>` over `sorted(tools)`) matches the workflow.
- **Bootstrap, native, line-splitting and shape-constraint strings** match the job logs on all three jobs. The counts are `Ran 36`, `Ran 12` and `Ran 2`, each followed by `OK`, plus `Shape constraints: 3890 passed, 0 failed`.
- **Optimized-Python refusal** is placed before any manifest access in both scripts. The test covers `-O` and `PYTHONOPTIMIZE`.

## Verdict

Blocker 1 is the one that contradicts your own stated model, and it is likely to fire in the real replay on Darwin. Blocker 2 can break the sealing step at the end. Items 3 and 4 are claim-versus-code mismatches that I'd close before sealing. Everything else is hardening. None of this requires missing data to count against the unsealed state.
