Source-only recheck against the saved parent files: the module-guard ordering is fixed and the documentation is now accurate. I found two remaining concrete flaws.

## Rechecked

- **Changed-module ordering is fixed.** `tests/test_late_map_key_storage.py:57-60` writes the module, appends it to `cls.inputs` and records its baseline immediately. The teardown (lines 159-171) then covers it, so `after == cls.before` is false before either acceptance flag is saved. The parent had no module guard before the flags (parent inputs at line 40-41 omit it).
- **Subcase accounting is unchanged and still sound.** A row is appended only after all assertions pass. A failed or unrun profile leaves a name-list mismatch, so acceptance stays false.
- **The README is now accurate.** It describes the 24 pairs on all three routes with empty stderr, the module guard, the preserved limits and the open boundaries (fixture README lines 7 and 9). The scoped `retained_module_24_reports_accepted` is separated from the two flags that stay false.
- **The workflow now covers `src/nanoisa/**`, `src/nanovm/**`, `tests/native_process.py` and `scripts/ci_qualification_storage.py`** (lines 8-9 and 18-19).

## Remaining flaws

1. **The baseline for the module is not tied to the validated payload.** Line 60 records `digest(cls.module)` of the file as written, and nothing compares that digest to `MODULE_SHA256` at setup.
   - If the write were corrupted, a wrong baseline would match the wrong "after", and both flags could be saved true.
   - The final check at line 172 would then still raise, so the failure is not silent. The state file would simply contradict the exit status, which is the same ordering problem you just fixed for mutation.
   - Fix: take the baseline from `hashlib.sha256(payload)` or assert `digest(cls.module) == MODULE_SHA256` at line 60.

2. **The workflow filter still misses build inputs the providers depend on.** `Makefile.gnu` builds `bin/nano_vm`, `bin/nvm2c` and `bin/nanoisa` from more than `src/nanoisa` and `src/nanovm`:
   - `modules/nanoisa` (`dump_main.c`, `nanoisa.h`) at `Makefile.gnu:412` and `781`.
   - The `lib/libnano_*_runtime.a` runtimes linked at line 1066.
   - `Makefile.gnu` itself.
   - `scripts/ci-apt-install.sh`.
   - Changes there alter the tested providers without triggering the 24-report run. This is narrower than before and `workflow_dispatch` still exists, so I rate it low severity.

## Boundaries retained

- Native translation, compilation and sanitizer execution are not verified, nor is any hosted GCC or Clang result.
- I did not independently confirm your reported preflight observations or the corpus comparison against the 8fa original; I took those from your description.
