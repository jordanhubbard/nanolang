Still on the review; here's the result. I traced the sequence and read the checked-path authority code. Nothing was executed.

**The stack trace is correct**
- Starting from `[A I]`, `SWAP, DUP, ROT3` gives `[A I A]`. `ARR_LEN` then gives `[A I len]`, and the second `SWAP, DUP, ROT3` plus `I64_GT_S` gives `[A I (len>I)]`.
- `JMP_FALSE` and the `DUP, PUSH_I64 0, I64_GE_S, JMP_TRUE` pair leave `[A I]`, and the failing arm traps in `ASSERT` before `ARR_GET`.
- This matches ROT3 as modeled in `mixed_float_proof.c:302` and `nvm2c_callables.c:217`.
- Stack height agrees at `valid:` from both predecessors. The C and self-hosted forms are structurally identical. The length is taken after both operands, so index-side mutation cannot make it stale.

**Blocking issues (checked authority)**
1. **`OP_ROT3` is not admitted by several checked analyses.**
   - `affine_bytecode.c`'s opcode list (`:205-226`) has no `ROT3` and returns false by default. The same list has no `I64_*_S` compares either.
   - `managed_array_shapes.c` `supported()` (`:363-372`) also lacks `ROT3`, and it feeds the record-array opcode check.
   - In `nvm2c_owned.h:273-275`, the non-shared owned emitter jumps to `fail` on `ROT3` and on all `I64` compares.
   - `owned_array_origins.inc`, `owned_array_authority.inc`, `mixed_float_proof.c` and `verifier.c` do admit it.
   - Your PICK rejection reason applies equally to `ROT3`. Record-array, managed-array, affine and non-shared-owned programs containing source `at` need an actual accept/reject result before this can be integrated.
2. **The compare opcode family is hard-coded, but the checked profiles split on it.**
   - `affine_bytecode.c` admits the generic `GT`/`GE`/`LT`/`LE` (`:217-218`), not `I64_GT_S` or `I64_GE_S`.
   - The owner-array profile uses the `I64_*_S` family.
   - The existing code selects per profile: `nb_profile_opcode` in `nanoisa_borrows.nano:718-732`, and `borrow_codegen.inc:256` in the C borrowed path.
   - The borrowed FLOAT branch (`:1900-1917`) and the C borrowed helper emit literal `I64_GT_S` and `I64_GE_S`.
   - Route them through `nb_profile_opcode "GT" 1` / `"GE" 1` (and the C-side equivalent), and keep the ordinary seed path (`codegen.c`) on `I64_*`, which `nvm2c.c:2310` accepts.
3. **The affine/mixed profile rejects the array stack permutation:**
   - `nb_arrays()` is `nb_mixed || nb_owner_arrays` (`:323`), so the FLOAT `at` branch also runs in the mixed profile that `affine_bytecode.c` governs.
   - Its `DUP` refuses owned or observation values ("I refuse to duplicate reference authority", `:622-624`), and its `SWAP` refuses them ("scalar stack permutation", `:635-637`).
   - Whether the array operand counts as owned or an observation there is not traced here. If it does, the sequence is rejected before `ARR_GET`. Your `owned_array_authority.inc:358-380` check covers the owner-array profile, not this one. A checked FLOAT source read in the mixed profile is the decisive test.
   - If it fails, the remaining options are a sound bounds-guard model in the affine authority (a design decision, not an authority weakening) or a different lowering there. Don't skip or exclude it, as you note.

**Lower-severity points**
- Jumps inside an expression with an array on the stack: confirm `affine_bytecode.c` and `nvm2c` accept a joined label with a non-empty stack (both arms present identical stacks). I did not verify that.
- Labels (`nb_control_N`) match existing emission (`nb_emit (+ arm ":")`, e.g. `:1189`). Keep them unique per function across nested `at` sites.
- `PUSH_BOOL 0` matches existing C usage (`codegen.c:3658`), and `declared_index < 0` keeps user-declared `at` and list getters raw, as intended.
- A non-INT or ENUM index traps on `I64_GT_S` (enum is coerced; U8 is not), just as `ARR_GET` did. Add no conversion.

**Required tests (in addition to your list)**
- Each checked profile separately: ordinary, mixed/affine, owner-array and non-shared owned native. Each should be accepted with in-bounds reads and refuse at the right point for indices -1, len, len+1, 4294967296 and INT64_MIN/MAX. Include FLOAT, scalar, nested, record and managed arrays, plus an empty array.
- Source order and once-only evaluation, including index-side growth and shrink.
- Shadow updates in `nisa_emit_call` and the FLOAT branch asserting the emitted text, plus the user-declared `at` and list-getter negatives.
- A differential test comparing C-seed and self-hosted emitted bytecode for the same `at` forms.
- Existing suites: the record-array, managed-array, affine and owned-origin analyses; the optional-array and scalar-map AOT tests; and the bootstrap fixpoint. Judge the hot-loop cost of the jump form on the existing deadline suites.

No source-bounds acceptance, FLOAT exception or release claim follows from this.