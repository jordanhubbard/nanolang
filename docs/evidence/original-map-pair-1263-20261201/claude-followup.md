**Verdict: no definite correctness blockers found.** I traced the control flow in both scripts and the workflow against the original driver and cleanup helper. Three items could still cost a run, so I'd resolve them first.

**Fix or prove before launch**

1. **Sanitized link line differs from the original.**
   - The original linked with `-lm -ldl -Wl,--export-dynamic` followed by `*native_link_flags()` from `root/tests/native_process`.
   - Yours replaces that call with `shlex.split(os.environ.get('LDFLAGS',''))`. Because `LDFLAGS` is in `FORBIDDEN_ENV`, this is always empty.
   - If `native_link_flags()` returns anything on Linux, the sanitized-native routes are not the original build. That is a protocol difference you would only find after the run.
   - The cheap fix is to import it from `root/tests` exactly as the original did. The alternative is to show in the record that it returns `[]` on Linux with no env.

2. **The 10-minute download-and-prepare step may time out.**
   - The checkout and fetches use `blob:none`.
   - `verify_producer` runs one `git cat-file --batch` over about 1389 `PRODUCER_REV:path` entries. Each blob not already present is, as far as I know, lazily fetched one at a time from the promisor remote.
   - The 137 MB ZIP download shares the same 10 minutes. `reconstruct` adds more lazy fetches for the archive chunks.
   - I can't see how many blobs are missing. If a few hundred are, this step is likely to time out.
   - Prefetch the needed blobs in one batched fetch, or raise that step's timeout.

3. **Stderr and capture-tool coverage.**
   - **Stderr check:** you now require `err == b''` for controls and reports. The original asserted stdout only, so a stray stderr line would reject a run. It cannot falsely accept one. Keep it only if you have evidence the original streams were empty. Otherwise record stderr and compare it rather than gating on it.
   - **Tool pinning:** you pin `ld` from `PATH`, but the compiler driver may invoke a different linker. It also runs `cc1` and `collect2`, which you don't hash. If you claim the selected tools are retained, query `-print-prog-name=ld` and `-print-prog-name=cc1` and hash those. Otherwise narrow the claim.

**Checked and fine**

- Popen is outside the `try`, so `p` is always bound in `finally`. `communicate` after the kill returns the output, and the `'out' in locals()` check is correct on both paths.
- `cleanup` is a closure over the `qualify` local and is assigned before any `command` call.
- The `NANO_` prefix check does not trip on `NANOLANG_ROOT`.
- The fixture layout matches the original: overlay typecheck plus harness, hash-pinned.
- The five routes, control assertions, per-case source files, 120 reports and 5 controls per role match.
- Build and run timeouts of 600 and 60 seconds match the original.
- Cleanup semantics are the original's. It relies on the subreaper to adopt leftover children, and the process-group kill runs on the exception path.
- The `cat-file` offset arithmetic and the "missing" header handling for `modules/index.json` are right. The one fragile point is that source names containing spaces would break the header parse. The `'\n'` check doesn't cover that, but the set is already verified.

**Not verified because I can't see them**

- `install_host_artifacts.declared_artifacts` returning `{sha: paths}`.
- The Makefile target aliases `nano_virt`, `nano_vm`, `nvm2c` and `modules-index`.
- The setup-capture-assembler action.
- Whether the generated `modules/index.json` leaves `git diff HEAD` clean.
