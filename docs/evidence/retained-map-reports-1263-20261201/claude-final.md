Remaining concrete correctness blocker in per-case assertions, accounting or verdict ordering: none found.

**Verdict ordering (`tests/test_late_map_key_storage.py`)**
- `tests/test_late_map_key_storage.py:60` sets the module baseline to the validated `MODULE_SHA256` constant. It is no longer a digest of the written file.
- Teardown computes `after` once at line 159. `module_equal` (line 160) and `guards_equal` (line 161) both come from that snapshot, and both acceptance flags (lines 169-173) are derived from `guards_equal` before `save()` at line 174.
- The final refusal at line 175 uses the same `guards_equal`, so no later module read can contradict the saved verdict. A corrupt write or a later mutation yields false flags and a failing run.

**Per-case assertions and accounting**
- Each case checks exit code 0, stdout equal to the expected bytes, empty stderr and unchanged input bytes. A report row is appended only after all four pass.
- `reports_equal` compares each profile's recorded names to the full ordered 24-name list. A failed, missing or unrun profile leaves acceptance false, as does a VM-only selection.
- `vm_entry_passed` and the native `entry_passed` flags gate `component_accepted` alongside `reports_equal`. `full24_report_qualification` and `release_accepted` are never set true.

**Workflow**
- The `paths:` filter (`.github/workflows/scalar-map-aot.yml:7-12`) watches `src/**`, `modules/**`, `Makefile.gnu`, `tests/**`, `scripts/**` and itself. The only include root in `CFLAGS` is `-Isrc` (`Makefile.gnu:57`), so this covers the providers' source inputs.
- `lib/*.a` is built output, and the apt prerequisites script lives under `scripts/`, so both are covered.

**Non-blocking residuals**
- The native binary and the generated C are checked only at entry. Neither is re-hashed after the 24 report runs, and neither affects the saved verdict. Entry already checked the same artifacts, so I rate this a hardening nicety.
- A missing input at teardown would raise before the state is saved. That is fail-closed and was already the case in the parent.

**Boundaries retained**
- Native translation, compilation and sanitizer execution are not verified, and neither is any hosted GCC or Clang result.
- I did not read or re-derive your synthetic mutation control, the VM preflight timings or the corpus-to-8fa blob comparison.
