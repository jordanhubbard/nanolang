# Follow-up read of `shadow-completion-diagnostic.yml` (current file)

This is read-only. I read the current workflow only. I could not read `shadow-minute-workflow-local-validation-1298-20261201.json`: my search for it timed out, so I did not verify your eight-mutation or synthetic-offset results. **I see no new actual blocker to one push-triggered hosted run.** This is not a native-acceptance inference.

## Confirmed in the current file

- **Clock concern.** The `0 <= times[0]` assertion is gone. The code now keeps only `times == sorted(times)` and the exact eight-event order (`:119-120`, `:131`) and records the first offset in `phase-readback.json`, even if negative. The comment at `:129-130` says so.
- **Early Darwin ARM64 admission.** `platform.system()=='Darwin' and platform.machine()=='arm64'` is asserted in the admission step before any dependency install or tool build (`:38`), and the Mach-O ARM64 header check on the emitter is kept (`:132`). A wrong runner now fails before spending the build.
- **Python-yaml step.** It tries `import yaml`, then `pip install --user pyyaml`, then retries with `--break-system-packages`, and re-checks the import (`:50-56`). The default `bash -e` shell does not abort on the leading `&& exit 0` list. It is an unpinned network dependency, which you say was copied from the original. It is not hashed in the identity set; that only matters if you later claim the tool environment is fully pinned.
- **Bookkeeping timeout.** Only the observer step moved to 10 minutes (`:64`). The product bounds are unchanged: `communicate(timeout=300)` (`:99`) and `NANO_SHADOW_TIMEOUT_SECONDS='60'` set only in the child environment (`:92`), with the inherited value asserted to be unset or 10 (`:76`). Nine steps and seven `run` blocks (the checkout and upload steps use `uses`) match your count.
- **The 1139 guard** is retained (`:125`). It is acceptable: a wrong selection fails after `command.stderr` and the guards are already written in the `finally` block (`:106-112`). Your justification (verified Darwin `faeddf` completes 1139, and the input diff to `5be` is empty) is outside what I checked here.
- **Everything else I flagged earlier is unchanged**: the pinned product checkout (`:26`, `:33`, `:75`), the Make-exported environment, the same absolute input, the pipes, private TMPDIR and session, `qualification=false`, the retained guards, and the `if: always()` upload. No original workflow, trigger, selection or product file is touched.

## Small, non-blocking points

- **Report on failure.** If the 1139 guard or another assertion trips, `phase-readback.json` is not written. The raw events remain in `command.stderr`, which is enough for diagnosis. Writing the parsed events before asserting would make that failure easier to read.
- **Original equality.** I still could not diff the dependency list (`:47`) or the six-tool make line (`:61`) against the original workflow, because the worktree holds only this workflow file. I rely on your blob-equality statement.
- **PR #1299.** Nothing here interacts with it. This workflow has no secrets, `contents: read` only, and a branch-scoped trigger, so it neither bypasses nor changes the security flag on that PR.