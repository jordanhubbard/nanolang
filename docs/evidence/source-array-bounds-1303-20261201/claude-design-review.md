The idea is right, but I would change the sequence. I read `codegen.c:1560`, the VM `PICK`, `ARR_LEN`, `ASSERT` and compare handlers, the `nanoisa_codegen.nano:7804` branch, and the opcode support lists in the checked analyses. I did not read `nanoisa_borrows.nano:1900`, the self-hosted temp-local helpers, or whether C `local_add` reuses a name. Nothing was executed or edited.

**Main finding: don't use `PICK`**
- `OP_PICK` is absent from three opcode support lists in the checked graphs:
  - `managed_array_shapes.c` `supported()` (`:363-372`), which also feeds `nvm_record_array_opcode_supported`;
  - `owned_array_origins.inc` `oq_supported()` (`:183-193`);
  - the record-array opcode list.
- `OP_DUP`, `OP_SWAP`, `OP_ROT3`, local load/store, `BOOL_AND`, `ARR_LEN` and `ASSERT` are in those lists. `nvm2c.c` and `verifier.c` handle `PICK` (`nvm2c.c:1988`, `:4893`; `verifier.c:178`). The checked passes treat unlisted opcodes as unresolved or unsupported ("never guessed").
- So `PICK` in every source `at` would push modules with record arrays or owned arrays out of the checked graphs. That is a regression larger than the bug.
- You can't reach `i` twice with `DUP`/`SWAP` alone, and `ROT3`'s direction is unconfirmed. The established precedent is a hidden local: `array_reverse` already uses `local_add` at `codegen.c:1581`.

**Suggested lowering**
Use one function-level scratch INT local `t`.
1. Evaluate the array, then `DUP`, then `ARR_LEN`. Stack: `[a len]`.
2. Evaluate the index, then `STORE_LOCAL t`.
3. `LOAD_LOCAL t`, then `I64_GT_S`. Stack: `[a b1]`.
4. `LOAD_LOCAL t`, `PUSH_I64 0`, `I64_GE_S`, then `BOOL_AND`. Stack: `[a b]`.
5. `ASSERT`. Stack: `[a]`.
6. `LOAD_LOCAL t`, then `ARR_GET`.

Properties:
- The array and the index are each evaluated exactly once, in source order.
- The receiver check (`ARR_LEN`) runs before the index expression, so a bad receiver is reported before index side effects. That changes which error appears first for a non-array receiver. Source typing makes this unreachable in practice, so I'd accept it.
- Negative and 64-bit-wide indices (including 4294967296) fail on the length compare; this uses the full 64-bit value.
- `DUP` and `ARR_LEN` keep the reference count balanced (retain, then release).
- It uses a single `ASSERT` per `at`, not two.
- Nested `at` is safe with one shared scratch: the inner `at` finishes using `t` before the outer `STORE_LOCAL t`.
- If `local_add` doesn't reuse a name, allocate the scratch lazily once per function, not once per call site. Otherwise hot compiler functions will inflate the local count.

**`ASSERT` has two costs to settle**
- **Performance (the biggest risk to the deadlines):**
  - In the VM, `ASSERT` returns a `TRAP_ASSERT` from the dispatch loop to the outer run handler (`vm.c:4965-4969`; the handlers at `record_*_run.inc:19-25`), counts it in the profile, then re-enters.
  - A source `at` in a hot loop would take that exit-and-reenter on every read.
  - The self-hosted compiler and the shadow suites use `at` heavily, so the 10 s and 300 s deadlines matter here.
  - An alternative keeps the success path to a conditional jump: `JMP_TRUE ok; PUSH_BOOL 0; ASSERT; ok:`. The stack is `[a]` on both paths, and the jumps are in every list above.
  - I can't say which form is cheaper without measurement. Decide it on the existing shadow and bootstrap timings, not on theory.
- **Diagnostic classification:**
  - Failure reports `VM_ERR_ASSERT_FAILED` ("Assertion failed"), not `VM_ERR_OUT_OF_BOUNDS` (which `ARR_SET` uses, `vm.c:4225`).
  - Native emits an assertion abort. Decide whether `STDLIB.md:647` is satisfied by that, or document the mapping.
  - Any shadow runner that distinguishes assertion failures from traps needs a check.
  - A module that previously had no `ASSERT` now gets one, so `module_has_opcode(OP_ASSERT)` in `nvm2c.c:9421` pulls the assert helper into every generated module that uses `at`. All regenerated C changes; any golden C or hash comparison of source-derived output must be re-baselined deliberately.

**Other items**
- **U8 and enum indices:**
  - `I64_GE_S` coerces an enum to an int and requires an int tag; `ARR_GET` requires `TAG_INT` exactly (`vm.c:2930-2935, 4191`).
  - A U8 or enum index traps with a type error before and after, so don't add any conversion.
  - The borrowed C path already requires an exact int index (`borrow_array_codegen.inc:98`). Pin the existing behavior with a test and don't widen admission.
- **Emitters must agree:**
  - The C seed (`codegen.c:1560`), the C borrowed path (`borrow_array_codegen.inc:79-108`, which also emits raw `ARR_GET`) and the self-hosted emitter (`nanoisa_codegen.nano:7804`) all need the same sequence.
  - Stage1/stage2/stage3 comparison and the `.nano` shadows will diverge otherwise. Add one differential test that compiles the same `at` forms through both emitters and compares the emitted bytecode.
- **List getters:**
  - The self-hosted branch at `:7804` also covers `list_T_get`. Split it so only `at` and `array_get` change.
  - Keep the existing shadowing guards, mirroring `borrow_function_index("at") < 0 && !borrow_value_bound("at")`, so a user function named `at` is untouched.
- **FLOAT-or-VOID checked path (`nanoisa_borrows.nano:1900`):** I haven't read it. The comment you quote implies the checked FLOAT path deliberately returns VOID on a missing index. That is a second, explicit exception to `STDLIB.md:647`. Decide separately whether the ownership authority permits the extra local and `DUP`. If it doesn't, keep it as a documented exception under #1303 rather than silently diverging.
- **Raw semantics:** keep the raw ISA, VM and native helper unchanged, as you propose.

**Boundaries and suites required before integration**
- **Cases:** indices 0, -1, len, len+1, 4294967296, INT64_MIN/MAX, and an empty array, across int, float, string, bool, nested and record arrays, and borrowed arrays.
- **Evaluation and use:** once-only and order tests (an array expression and an index expression that both call functions with side effects); nested `at`; unused result; use inside loops; indices that are variables.
- **Engines:** VM against generated native under strict SAN, ordinary NanoVirt against the C seed, with the unused-result fixture retained.
- **Existing suites:**
  - `test_native_optional_array_reads`;
  - the scalar-map AOT tests;
  - the record-array, borrowed and affine analysis suites;
  - the three-stage bootstrap fixpoint;
  - the self-hosted shadows;
  - the original deadline suites.
- **Ownership:** keep `module_builder.c` and Puck's lane untouched.

Nothing here grants broader acceptance, and your retained pre-1083 SAN result shows this is existing behavior, not new.