Status: I've read all five source files, the test, the workflow and the Makefile target. I did not execute anything or read the result logs. The first three items below are demonstrated by reading the code; the rest are risks or pending qualification.

**Demonstrated by reading the code**

1. **Medium: checked-profile slot capacity regression**
   - Each source `at` now allocates a permanent slot: `borrow_source_array_read` calls `borrow_slot` (`borrow_codegen.inc:394-401`), and `nanoisa_borrows.nano:1908` calls `nb_slot`.
   - `borrow_slot` refuses at 256 slots (`borrow_codegen.inc:390`), and `nb_slot` does the same (`nanoisa_borrows.nano:358`). The slot is marked live and never released.
   - A checked-profile function with many `at` sites used to need none and can now be refused with "at most 256 local slots". Nothing tests this.
   - The scratch's live range is only the 12-instruction sequence, with nested reads finishing earlier. A single per-function scratch slot is therefore safe, and in `codegen.c:1590` and the self-hosted ordinary branch (`nisa_temp_local`, `nanoisa_codegen.nano:7822`) it would also stop per-site local growth.
   - Add a test with a few hundred `at` sites in one function for the ordinary, mixed and owner profiles.

2. **Low-Medium: U8 cast does a second type check after compile.**
   - `codegen.c:1587-1589` calls `check_expression(args[1], cg->env)` after `compile_expr`, so nested `at` chains are re-checked at every level.
   - Take the index type before compiling, or from the same source as the compile.
   - The ordering is otherwise right: array, then index, then cast, then slot.

3. **Coverage gaps in `tests/test_source_array_bounds.py`**
   - There is no list-getter control (`list_T_get` must stay raw VOID and unchanged), although you want those kept distinct.
   - Checked profiles only exercise FLOAT arrays. Checked non-FLOAT arrays (int, resource or owned element arrays through `borrow_array_builtin`) are untested, and so are `array_get` there and the checked-profile U8 refusal.
   - `test_failed_shadow_retains_previous_output` only requires a non-zero exit plus the substring "shadow". Make it assert the bounds-failure text.
   - Nothing pins multiple `at` sites or a frame count beyond the one `via_at` golden.

**Checked and correct**
- **Sequence and evaluation order:** the sequence is correct in `codegen.c:294-314`. Array and index are evaluated in order, then cast, then slot, in all three emitters; the length is read after both, which is covered by the growth test (`:166`) and the shrink test (`:182`).
- **Opcode families and U8 scope:**
  - Opcode selection per profile: `borrow_scalar_opcode`, `nb_profile_opcode`, and `I64_*` for ordinary.
  - The U8 cast exists in both ordinary emitters (`codegen.c:1588`, `nanoisa_codegen.nano:7819-7821`) and the checked paths still require an exact INT. The `nisa_access_result` U8 shadow and the frame golden are consistent with `via_at 0 2 0`.
- **Raw ISA and builtin binding:**
  - Raw ISA is untouched and tested natively as well as in the VM.
  - The lexical-binding guards are present: `borrow_function_index` / `borrow_value_bound` in the C checked path, `nb_value_bound` / `nb_function_index` in the self-hosted one, and `declared_index < 0` in the ordinary self-hosted branch.
  - The `at`-named local is covered by `test_lexical_function_bindings_are_not_builtin_reads` for the ordinary producers only.
- **Failure masking:** failures are checked strongly (VM exit exactly 1 with "Assertion failed"; native `SIGABRT` plus "native invariant", or the checked wrapper's exit 1 with empty stderr plus status 2 and unchanged result under sanitizers). The negative reference uses the C seed's "Index out of bounds" text.
- **Checked cleanup:** the checked-profile status harness (`nvm_owned_entry`) covers ownership cleanup with a resource `Handle`, and the cleanup is sanitizer-checked.

**Workflow and Makefile**
- **Build step limit:**
  - The emitter build step has `timeout-minutes: 7` (`source-array-bounds.yml:88`) with `CMD_TIMEOUT=300`.
  - If the target runs more than one command near its limit, the step cap (420 s) can fire before a legitimate second command finishes, and it can look like a product timeout.
  - Raise it to cover the sum of the bounded commands, or confirm the target's worst case.
- **Job cap and steps:**
  - The 150-minute job cap covers the listed step limits (about 132 minutes), and the headroom checks and `git diff --exit-code` are intact.
  - The branch filter covers one branch and there is no PR trigger. Any other pushed branch name will not run.
  - The Makefile target dependencies and `test-units` enrollment are consistent.

**Pending, not bugs**
- Stage runtime: nanoisa_emit and nanoc_stage1/2 are untested in this review, so the self-hosted branches, the frame golden and the lexical-binding test are unrun there. The nanoc_stage1/2 producers are not in the workflow.
- Full corpus: capacity and deadlines on the full corpus and the original 10 s / 300 s gates remain open.
- Local result: your local C-image result is nine ordinary groups plus the checked group, not one green ten-method run.
- No release approval is implied by any of this.