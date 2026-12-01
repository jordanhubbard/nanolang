I found no stack, type, order or frame bug in the latest source. There is one test weakness and two minor points. I did not execute anything.

**Verified**
- **C zero path:** it emits `DUP, ARR_LEN, PUSH_I64 0, GT, JMP_TRUE valid, PUSH_BOOL 0, ASSERT, valid: PUSH_I64 0, ARR_GET` (`codegen.c:297-311`).
  - The stack is `[A]` at the jump target from both predecessors. The comparison is `len > 0` with `len` pushed first.
  - The jump is patched after the `ASSERT`. That is 9 instructions with no index slot.
- **Pure-literal proof:** the fold applies only when the index node is `AST_NUMBER` with value 0 (C) or `PNODE_NUMBER` with text exactly `"0"` (Nano). Nothing is evaluated or skipped that could have an effect, so skipping the index code is sound. A variable, call, arithmetic expression or non-zero literal takes the unchanged 14-instruction path with the shared scratch.
- **Ordinary C (`codegen.c:1601-1618`):**
  - It compiles the receiver, and compiles the index only when it is not the zero literal. The `CAST_INT` and the scratch allocation sit inside the dynamic branch.
  - `check_expression` still runs first. When the index is not a zero literal, evaluation order is unchanged.
- **Checked C paths:**
  - `borrow_array_builtin` skips `borrow_expr(args[1])` for a zero index (`borrow_array_codegen.inc:98-100`). The FLOAT branch does the same (`borrow_codegen.inc:911-913`).
  - `borrow_source_array_read` allocates the slot only for non-zero (`:396-401`), and the type refusal is not bypassed because a literal zero already has tag INT.
- **Nano emitters:**
  - The ordinary emitter emits the receiver alone via `nisa_emit_expected_expr` with the same empty expected type that `nisa_emit_call_args` used for builtins.
  - It skips the `u8` cast and the temp for zero, and the dynamic branch is unchanged.
  - The checked emitter computes `zero_index` before evaluating, skips the index check and slot allocation, and uses `nb_profile_opcode "GT"` in the zero path.
  - An unused `missing` label is harmless.
- **Fixtures:**
  - `head_s` keeps one local, which is correct when the zero read allocates no scratch.
  - `via_at` with a variable index used twice gives 3 locals.
  - The globals shadow uses `(- 1 1)` and `pad` for non-literal zeros, so it still exercises the cache.
- **Instruction count:** per read this is about 11 (mixed) and about 12 (owner), so about 3300 and 3600 for 300 reads. Both are under the 4096 count with a margin of roughly 400 to 800.

**Concrete weaknesses**
1. **The many-reads test no longer exercises the shared dynamic scratch.**
   - `test_many_reads_share_function_scratch` uses only `(at values 0)` (`:356`, `:375`), which now allocates no scratch.
   - A regression to per-site scratch slots for dynamic indices, in any of the three C paths or the Nano ones, would pass.
   - Add a dynamic-index variant: ordinary with about 100 reads of `(at values position)`, and one checked profile with as many as fit under the budget (about 14 + 2 instructions each).
   - Assert the frame bound there. The `via_at` golden covers only two sites in the Nano ordinary emitter.
2. **The frame bounds are looser than the new behavior.**
   - With the fold, an ordinary function with only literal-zero reads has exactly one local, but the test allows up to 4 (`:360`).
   - A regression that gives zero reads one shared scratch would still pass.
   - Tighten the bound to the observed value, and keep a separate looser bound for the dynamic case.
3. **Minor (informational):**
   - The C seed folds any literal whose value is 0 (for example `00`, `0x0`).
   - The Nano emitters fold only the exact text `"0"`. Both are semantically safe, but bytecode differs for those spellings, so a bytecode-identity comparison between producers should avoid them.

**Controls present**
- The empty checked-array tests cover literal and dynamic zero (`:282-311`), and a dynamic `position` goes through both checks.
- Non-zero and negative literals (`-1`, `1`, `4294967296`) exercise the dynamic path in the existing tests.

No release approval is implied.