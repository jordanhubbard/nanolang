I found no concrete bug in the renamed-main harness. There are three small coverage weaknesses and a few hazards that I checked and that look fine. I did not execute anything.

**Verified**
- **Entry symbols:**
  - The generated C defines `int nvm_owned_entry(int64_t *result)` with external linkage (`nvm2c_owned.h:199`, `:574`), and its public wrapper is `int main(void)` (`:580`, guarded by `NVM2C_NO_MAIN`).
  - Your `-Dmain=nvm_test_generated_main` therefore yields exactly `int nvm_test_generated_main(void)`.
  - The harness prototypes (`int nvm_test_generated_main(void)`, `int nvm_owned_entry(int64_t *)`) match both signatures (`test_source_array_bounds.py:122-126`).
- **Macro hazard:** the preprocessor replaces only the identifier token `main`. Generated code prefixes NVM function names (`nl_…`, `nown_function_N`) and string literals are unaffected, so I found no collision. A failed rename would show as a duplicate-`main` link error, so it fails loudly.
- **Control equivalence:**
  - The default run (argc 1) calls the exact generated wrapper and keeps the same expectations: accepted gives exit 0 with the expected stdout, failure gives exit 1 with empty stderr.
  - The direct-entry run (argc 2) is a fresh process that checks status/result as before: 0/0 accepted, or status 2 with sentinel 7919 for failure. A different status returns 71 and a modified result returns 72.
  - It is more faithful than the old `NVM2C_NO_MAIN` TU, because the generated `main` now exists.
  - Both runs use the same object and image, and the flags, sanitizer options and 60 s cap are the same for the object compile and for the harness link.
- **Cost:** one full generated-C compile per profile plus a tiny harness TU, instead of two full-source compiles, is cheaper. That should address the strict-SAN 60 s miss without any deadline change.
- **Frame bound and dynamic tests:**
  - The ordinary literal-zero bound is `max_main_locals=1` (`:368`), and the dynamic ordinary bound is 4 (`:392`: `values`, `position` and the scratch).
  - The 100-read dynamic tests exist in all three profiles (`:388-410`). About 18 instructions per read gives roughly 1800, comfortably under 4096.
  - The old per-read-growth regression would fail every frame bound.

**Weaknesses (minor)**
1. **Checked frame bounds are loose:**
   - The literal-zero and dynamic checked tests both use `max_main_locals=16` (`:386`, `:410`).
   - The literal-zero checked profile allocates no scratch, so one shared scratch or a few spurious slots would still pass.
   - Tighten to the observed counts for mixed and owner, as you did for ordinary, and keep the dynamic bound at the exact value plus one.
2. **Entry-status runs assert only the exit code:**
   - `self.command([binary, '--entry-status'])` (`:151`) uses the default `expected=0`.
   - For the failure case, also assert empty stdout and stderr, as the default run does.
   - Under the sanitizers a leak already turns into a non-zero exit, so this is hygiene.
3. **`harness` is written only for `checked_native`.** That is correct, but the variable is defined for every program; a later edit that uses it elsewhere would silently get a missing file.

**Not issues**
- The old misleading-indentation spelling was a harness-text defect, not a product one.
- Only the harness TU changes; the generated C and the `.nano` source remain exactly as emitted.
- A renamed `main` triggers no `-Wmain` or unused-function warning, because the wrapper still references the helpers.

No release approval is implied.