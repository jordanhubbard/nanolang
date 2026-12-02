**Verdict:** I found no definite execution blocker in the collector invocation or the PID/ppid selection. I reviewed this statically and did not run gprofng. I did not open the supervisor source either. The one real behavioral risk is EINTR (point 1), and the rest are cheap hardening.

## What checks out

- **Collector flags:** `-p hi`, `-F =regex`, `-a usedldobjects`, `-j off`, `-S off` and `-o X.er` are all valid `gprofng collect app` options. `-en_desc off`, `-header`, `-limit`, `-functions` and `-calltree` are valid for `gprofng display text`.
- **Child selection:** Fork children are written as `_fN.er` under the founder experiment, so `rglob('*.er')` finds them. Matching `(child_pid, parent_pid)` against the header's `pid, ppid` is correct. The child's ppid is the supervisor, and `-en_desc off` stops the root header from listing descendants. The `len(ids)==1` check and the `len(selected)==1` check are sound.
- **PID assertions:** `collector_pid` is only recorded, never asserted equal to the supervisor pid. That is right, because the collector driver may or may not exec the target in place.
- **Fail-safe evidence:** Everything lands in `.test_output/shadow-completion-diagnostic`, including `cpu-sample.er`. That directory is uploaded under `if: always()`, so a failed readback can be redone offline.
- **Syntax and integrity:** The heredoc indentation survives YAML stripping, and the Python is syntactically fine. The `before == after` identity assert and the retained-seed SHA check are intact. `qualification` stays false everywhere.

## Risks, most plausible first

1. **EINTR from SIGPROF:** `-p hi` delivers SIGPROF at about 1 ms to the supervisor and the child. If the supervisor or child uses `waitpid`, `nanosleep`, `poll` or `read` without an EINTR retry, or without `SA_RESTART`, you could get `clock_failure`, an unreaped child, or a `parent_timeout`. That would fail the assertions at lines 108-109 of the workflow. Check the supervisor loop for EINTR handling before spending the run. If it handles EINTR, this is moot.
2. **Static or non-preloadable image:** libcollector works through `LD_PRELOAD`. If the retained GCC `nanoc_c` is statically linked, gprofng cannot instrument it. Add a preflight on the restored binary, for example `readelf -d bin/nanoc_c` showing dynamic NEEDED entries, and `readelf -p .interp`.
3. **`-F =regex` semantics:** Per the manual, the regex is matched against the descendant's name or command line, and the fork child shares the `nanoc_c` name. If it is matched against the full command line, the regex would also match any `cc`/`as`/`ld` children, since `-o …/nanoc_c` is in their arguments. That is harmless because selection is by pid, but it costs extra experiments and overhead. If the fork child is not followed, `-F on` is the fallback.
4. **Exit paths that skip the collector:** The collector closes a descendant's experiment only on paths it interposes, which I believe include `exit` and `_exit`. If the child ends via a raw `exit_group` syscall or a signal, its experiment will be missing or truncated. The workflow fails loudly in that case, with the evidence retained.
5. **Collector exit status:** `assert status['exit_code']==0` assumes gprofng propagates the target's exit status. If it returns nonzero for a warning, the run dies before profile extraction.

## Hardening that doesn't change scope

- **Fail early on tool availability:** Add `gprofng --version` and `command -v gprofng` right after the apt install. Today `shutil.which('gprofng')` returns `None`, giving a cryptic `TypeError` in `resolve()` only after about 15 minutes of support build.
- **Extract the profile independently:** Run the header and profile steps before the phase and exit assertions, or make the phase assertions non-fatal until the profile is saved. One expensive run then yields the CPU profile even if a collector quirk trips a phase assert, and the verdict still comes from the asserts.
- **Don't mask the real error:** `assert before==after` sits inside `finally`, so it can replace the original exception. Move it after the `finally`.
- **Cheap header sanity check:** Log `report.stdout.count('Process pid')` per candidate. Zero would mean the header format differs from the regex, which is easier to diagnose than "no selection".

The workflow is fine to run as-is if you accept risks 1 and 2. I'd do the supervisor EINTR check and the dynamic-link preflight first, since each costs seconds against a roughly 45-minute run.
