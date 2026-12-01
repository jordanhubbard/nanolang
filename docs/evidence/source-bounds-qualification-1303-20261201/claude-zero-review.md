I found no incorrect constant proof, jump target, tag or lifecycle change in the zero-literal path. I did not execute anything. One test-size risk and a few coverage gaps remain.

**Confirmed correct**
- **Proof:**
  - For a literal zero index, `index >= 0` is trivially true, so only `length > index` needs checking.
  - C ordinary and C borrowed detect `AST_NUMBER` with value 0 (`codegen.c:1604`, `borrow_codegen.inc:404`). The call sites pass the index argument and not the receiver (`borrow_array_codegen.inc:107`, `borrow_codegen.inc:913`).
  - Nano ordinary and checked detect `PNODE_NUMBER` whose `.value` text is exactly `"0"` (`nanoisa_codegen.nano:7848-7851`, `nanoisa_borrows.nano:1918-1921`). `.value` is the literal text, as shown by the existing `string_to_int` use at `:5787`.
  - A negative literal, a variable, a call or any other expression is never folded, so the dynamic path with both checks is unchanged.
- **Jump targets and stack effect:**
  - The zero sequence is `STORE, DUP, ARR_LEN, LOAD, GT, JMP_TRUE valid, PUSH_BOOL 0, ASSERT, valid: LOAD, ARR_GET`. The `JMP_TRUE` is patched to the instruction after `ASSERT` (`codegen.c:315`), and the stack is `[A]` on both predecessors.
  - The dynamic arm still patches the `JMP_FALSE` to the `PUSH_BOOL` and the `JMP_TRUE` past the `ASSERT` (`:311`, `:316`).
  - In both Nano emitters the dynamic arm is unchanged and the zero arm uses only `valid`. The unused `missing` label from `nisa_fresh` / `nb_label` is harmless.
- **Order and lifecycle:** the STORE and LOAD remain in the zero path, evaluation order and the shared scratch slot are unchanged, the zero case needs no `GE` opcode, and no new opcode or authority is involved. The instruction count goes from 14 to 10 for the guard.
- **Golden:** `head_s` at `.function head_s 0 2 0 string 1` (`nanoisa_codegen.nano:9741`) matches the `via_at` rule: one declared local plus the scratch.

**Check before pushing**
1. **Test budget margin at 300 reads (the 4096 budget):**
   - Per read the cost is roughly the operand (1 instruction for mixed `values`, probably 2 for `owned.values`), plus `PUSH_I64 0`, plus the 10-instruction guard, plus `POP` for the discarded result. That gives about 13 for mixed and about 14 for owner.
   - 300 reads then come to about 3900 and about 4200 instructions.
   - I could not find the exact budget constant or whether it is per module or per function. The `4096` matches in `src/` (`BORROW_EVENT_LIMIT` in `checked_borrow_facts.c:6`) are not obviously the same limit.
   - The mixed count fits by a small margin. The owner count may not fit.
   - Compare the real decoded count from the existing `nanoisa dump` for the owner profile. If it exceeds the budget, reduce that profile's count rather than the guard.

**Coverage gaps (the optimization's own failure branch)**
2. **Checked zero literal on an empty array:**
   - The ordinary `empty` family covers zero on `[]` (`:137`+), but I saw no checked-profile `(at empty 0)` test. In the checked tests every array has one element.
   - Add an empty-array case under both the mixed and owner profiles, expecting a panic with a clean wrapper exit.
3. **Dynamic zero:** add `let i = 0` followed by `(at values i)` on an empty array. It must still hit the failure path through the dynamic sequence and must not be folded.
4. **Non-canonical spellings:**
   - The C seed folds any literal whose value is 0 (`0x0`, `00`), while the Nano emitters fold only the exact text `"0"`. Both are semantically safe.
   - The emitted bytecode differs, so any future byte-identity or differential comparison of the two producers should avoid those spellings.

**Test-harness changes**
- **Reference bypass:** bypassing the legacy C reference only for the receiver/index-order test (`reference_seed=False`, `:194`) and for `globals-reference` (`:381`) is acceptable, because the canonical stdout assertions remain exact and #1086 stays open.
- **Fixture:** `let removed: int = (array_pop values)` keeps the side effect and the expected bounds failure.

No release approval is implied.