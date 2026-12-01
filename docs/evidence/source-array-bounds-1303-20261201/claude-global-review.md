The final code and test logic check out. I found no new correctness bug in the latest source, and I did not execute anything. There are a few verification and risk notes.

**Confirmed**
- **Globals reset:** `nisa_emit_globals` now clears the scratch at both reset points (`nanoisa_codegen.nano:3351` and `:3365`). The scratch is cleared before the types go to `nisa_ordinary_contract` (`:3364`) and again afterwards, so the contract sees the scratch's `int` slot.
- **Global shadow:**
  - It emits `earlier` first with three locals, which leaves scratch `"2"` (`:3397`).
  - It then emits two global `at` initializers and requires `__init__ 0 1` (one local, so the scratch is shared) and a cleared scratch (`:3400-3401`).
  - That exercises exactly the stale-slot bug I raised.
- **C ordinary globals:** the global-initializer entry resets both `local_count` and the scratch (`codegen.c:5483-5484`). The other entries (`:5449-5450`, `:5632-5633`, `:5691-5692`) are paired the same way, and nested compile saves and restores.
- **Runtime control for scopes and closures:**
  - `test_global_reads_and_nested_scopes_keep_distinct_frames` puts the first read inside an inner `if`, then declares `preserved = 41`, then reads again.
  - It also covers a nested `fn inner` with its own local, a nested read in an index (`(at values (inner [0]))`) and two global initializers.
  - Slot numbers only grow in these paths, and no truncation exists, so this covers the stale-slot case.
- **Frame bounds:** `program(max_main_locals=...)` checks `nanoisa dump` for exactly one `.function main` and bounds its locals field (`frames[0][3]`) at ≤4 ordinary and ≤16 checked. `int(bytes)` works in Python 3. This now catches per-read slot growth in the ordinary profile too, which the earlier 300-read test could not.
- **Failed-shadow test:** accepting lowercase "out of bounds" or "Assertion failed" is fine here, because the shadow has no other assertion that could fail.
- **par:** your `compile_par`/`nisa_emit_par` finding means no concurrent same-frame scratch use.

**Notes (not bugs)**
1. **Cross-producer assertion in the refusal control:**
   - `test_checked_nonfloat_schema_boundary_is_preserved` (`:265-271`) requires exit code exactly 1 and the text "earlier resource child declarations" from every producer.
   - That holds if the message comes from a shared verifier or schema check. If the self-hosted emitter reports through its own `nb_fail` text, or exits differently, the CI run with `nanoisa_emit` would fail the test for the wrong reason.
   - Confirm it in the hosted run, or assert the message only for the producers where you have observed it.
   - The test pins a pre-existing limitation, not bounds behavior, and the four index values per profile add nothing beyond one case each.
2. **Instruction-budget capacity regression:**
   - A checked source read now costs about 14 decoded instructions instead of 1-2, so the unchanged 4096-instruction checked-module budget refuses modules that previously fit.
   - You hit it at 300 reads; 200 checked reads stay under.
   - Record this deliberately in the issue and `docs/ROADMAP.md` as a capacity consequence, not only in a test comment, and keep the failed 300-read cohort retained.
3. **Record-array path:** I haven't verified which module or function budget governs ordinary record-array execution. `at` over record arrays is common, so the larger per-read cost may reach that budget sooner than the checked-FLOAT cases. The full-corpus qualification you list is the right gate.
4. **Metadata:** confirm `test-local-binding-metadata` in the hosted run, since the anonymous scratch now opens its name range once at the first read.

No release approval is implied.