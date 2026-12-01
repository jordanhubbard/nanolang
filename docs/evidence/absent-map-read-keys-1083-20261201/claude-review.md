I found no correctness error in the emission, the runtime guards, or the new test source. There are a few gaps worth closing before publication. I did not execute anything. I read only the diff you sent plus a few targeted fragments, and I did not re-read the runtime or `NANOISA.md` in full.

**Emission and runtime guards: correct as scoped**
- **VOID only, reads and delete only:** The VOID-preserving expression (`nvm2c.c:5807-5812`) applies only when `key_kind == VALUE && opcode != SET`. A present key still goes through `nmap_key_kind(m) == 5 ? require_string : require_int`. SET keeps the old expression, and `nvalue_require_*` aborts on kind 0, which is the refusal you want.
- **Absent paths:**
  - On `key.kind == 0`, `nmap_get_key`, `nmap_has_key` and `nmap_delete_key` call `nmap_key_kind(map)` first. That validates a non-NULL map and a key kind of 1 or 5, so a destroyed map (mode 7) and a bad declaration (mode 6) still abort.
  - They then return `{0}`, 0 or the same map respectively, with no allocation or release.
  - `nmap_owned_get_key` only creates an owner for kind 5, so a miss adds none.
- **Wrong keys, NULL text and SET:** None of these new branches are reachable from them. For kinds 2/3 and NULL-text strings, the hash or `nmap_require_key` still aborts before any lookup.
- **Buffer size:** The new expression is about 170 characters and `key_expression` is 256 bytes, so no truncation.

**Test: sound, with these notes**
- **Test source:**
  - The helper `relay` now returns a record, and the caller projects it with `AGG_GET 0`. That fixes the original invalid harness.
  - `JMP_FALSE` on `PUSH_BOOL 0` always takes the missing branch. The present branch is dead code, but it keeps the join realistic.
  - `.with_suffix('.'+profile)` is safe for these stems (none contain extra dots).
  - `command()` handles timeout and writes the state file every call.
- **Exit codes:** The runtime harness expects exit 70, which matches its own `NVM2C_ABORT` (`_Exit(70)`). Emitted programs expect -6 (SIGABRT), matching the generated `abort()`. Both agree with the earlier evidence.
- **Runtime harness:** The rename-`main` trick keeps the original controls referenced, so unused-static warnings under `-Werror` (a clang concern) should not appear.
- **Coverage is strong:** it has four key/value pairs, four producers, VM against normal and sanitizer builds, direct malformed-key and receiver checks, absent SET refusal on both engines, and allocation and live-byte invariants.

**Findings to act on before publishing**
1. **Missing emission-text check:**
   - The only assertion on the emitted C is the old `nvalue_require_string(v[`, which is still present inside the new expression.
   - Nothing asserts that the VOID-preserving form (`.kind == 0 ?`) appears in read and delete C, or that it is absent from SET C.
   - A later regression that widened SET would still pass the SET test only because of the runtime abort. Add `assertIn` and `assertNotIn` on the generated source in the producer and absent-SET tests.
2. **Source contract masking:**
   - The compiler lowers `at` straight to `OP_ARR_GET` (`borrow_array_codegen.inc:79`), while `STDLIB.md:647` requires an out-of-bounds source `at` to error.
   - Before this change native surfaced that violation by aborting. Now native quietly returns a miss, matching the VM, so both engines are equally non-compliant but nothing reports it.
   - This is not a defect in the patch. It needs a tracked follow-up (source bounds lowering), and the docs and test names should keep "raw" prominent so the passing test isn't read as source coverage. The new doc section does say this.
3. **Broader VOID sources:** Any VOID-valued key now misses. That includes an uninitialized local or global (the zero-initialized `v[]` and `nglobal[]` slots have kind 0) and a void call result, not just `ARR_GET`. That matches the VM's VOID rule, but only array, map, field and call-branch producers are tested. Add one uninitialized-slot case, or state it as an unverified edge.
4. **Doc wording:** "I validate the receiver's map declaration" is true for non-NULL and key kind only. The value kind is not checked on a miss. The VM doesn't check it either, so it's parity, but say "key declaration".
5. **Workflow:**
   - Enrollment in the first job's list, the new branch, the path trigger and the `.test_output/absent-map-keys/` artifact are all consistent.
   - The helper `tests/nanoisa/native_map_alloc_probe.h` and `tests/test_map_scalar_runtime.py` (already in the filter) are guard-hashed but not path-triggers for the header. Add the header to the trigger list.
   - The new tests run under the first job's 45-minute step. Each case is quick, so that is fine.
6. **Makefile:** `test-native-absent-map-keys` depends on `bin/nanoisa` (the test needs it), and the duplicate `test-units:` prerequisite lines are valid.

**Remaining acceptance gaps (not errors)**
- The adjacent original suites you mention are still running.
- Hosted gcc and clang results are pending.
- No source-level `at` bounds coverage, and no general cross-tag equality claim.
- The VM/native difference for wrong-tag present keys is intentionally unchanged: the VM can match across tags through `val_equal`, native refuses. Keep that under #1083.
