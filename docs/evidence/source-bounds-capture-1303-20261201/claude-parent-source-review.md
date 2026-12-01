I found no concrete correctness defects in f895a8f9368 against b3ee980983b. I read the source only; I ran no builds or tests. Two weak spots in assertion coverage and the workflow's scope are listed under Test, harness and workflow.

**Zero lowering versus dynamic indices**
- All three emitters fold only a pure literal zero. The C seed tests `AST_NUMBER` with `as.number == 0` (`src/nanovirt/codegen.c:1603`, `src/nanovirt/borrow_codegen.inc:396`). The self-hosted emitters compare the number token's text to `"0"` (`src_nano/compiler/nanoisa_codegen.nano:7836`, `src_nano/compiler/nanoisa_borrows.nano:1908`). Spellings such as `0x0` or `-0` fall back to the dynamic path, which is the safe direction.
- The folded form is the nine instructions you described: `DUP`, `ARR_LEN`, `PUSH_I64 0`, `GT`, `JMP_TRUE valid`, `PUSH_BOOL 0`, `ASSERT`, `PUSH_I64 0`, `ARR_GET` (`src/nanovirt/codegen.c:297-310`). The jump patch lands on the final `PUSH_I64 0`, so the stack at the join is `[arr]` on both paths. Zero is never negative, so dropping the `>= 0` leg is sound.
- The dynamic form is unchanged: store to scratch, upper bound, lower bound, assert, reload (`src/nanovirt/codegen.c:312-329`). Its two jump targets are right.
- The zero path in the self-hosted emitter emits the receiver with an empty expected type. That matches what `nisa_emit_call_args` does here, since `declared_index < 0` means no parameter type applies.
- Index type checking is not skipped for the fold. The C seed runs `check_expression` first, and the self-hosted emitter runs `nisa_access_result` first.

**Evaluation order and side effects**
- The receiver is evaluated first and the index second. Only after that does the scratch store happen, so a nested `at` inside the index finishes with the scratch slot before the outer read stores to it.
- No call or other expression sits between the store and `ARR_GET`, so a nested read cannot clobber a live scratch value. The only hazard is a slot index colliding with a named local, and I found none.

**Scratch lifetime**
- `local_count` and `source_read_slot_plus_one` are reset together at function, global-initializer, shadow-entry and synthetic-main entry (`src/nanovirt/codegen.c:4795`, `5466`, `5500`, `5649`, `5708`). They are saved and restored around nested functions (`:3833-3941`). The global initializer publishes `cg.local_count` (`:5551`).
- The borrow path resets only at `borrow_codegen.inc:1589` and never truncates `count`. In the self-hosted emitter, the `nisa_names` restores at `nanoisa_codegen.nano:2425` and `2508` are inside type-only passes, and the one in the emit path (`:2749`) runs on failure only. Scratch slots therefore stay allocated for the rest of the function.
- The self-hosted emitter saves and restores its scratch slot around lambdas (`:970`, `:998`) and resets it for globals (`:3351`, `:3365`). The shadow at `:3393` covers the global-initializer case for that emitter.

**Test, harness and workflow**
- Native harness:
  - `nvm_owned_entry` is non-static in `src/nanoisa/nvm2c_owned.h:574`, and `main` is guarded by `NVM2C_NO_MAIN` at `:580`. `-Dmain=nvm_test_generated_main` therefore renames only the generated entry.
  - The generated `main` returns 1 on any nonzero status.
  - `ASSERT` maps to status 2 (`:147`, `:522`), and the entry writes `*result` only when `status` is 0 (`:576`). That matches the harness's `(2, 7919)` and `(0, 0)` expectations, so the harness itself is consistent.
- `max_main_locals` reads field 3 of `.function`, which is `local_count` (`src/nanoisa/disassembler.c:479-481`), so that check is correct. `max_main_locals=1` for the 300 ordinary zero reads is a real check that the fold allocates no scratch slot.
- Weak assertions, not defects: `max_main_locals=16` for the checked zero-read test is also satisfied by the dynamic form (a single shared scratch slot), and the dynamic test uses the same bound. No test asserts the folded instruction sequence in the `mixed` or `owner` profiles. Their zero-fold coverage is behavioural only, plus whatever the instruction budget enforces.
- Host-compile, guest and emitter limits: `run_captured` applies `native_compile_timeout()` to host builds only. Guest calls keep 60 seconds. The `nanoisa_emit` build keeps `CMD_TIMEOUT=300` under a 7-minute step limit, which is tight but consistent.
- Workflow scope:
  - It triggers on pushes to the two work branches and on `workflow_dispatch`, with a path filter. The filter omits `src/nanoisa/**` (`nvm2c`, `nvm2c_owned.h`), `src/nanovm/**`, `scripts/ci_qualification_storage.py` and the two extra test modules it runs.
  - Changes confined to those paths would not trigger it. It exercises `nano_virt` and `nanoisa_emit` only, not the stage1 or stage2 compilers the test also supports.
  - The post-run `sha256sum` check covers the C-side providers but not `bin/nanoisa_emit`. The in-test input guards do cover its hash before and after the run.
- Evidence loss: on a timeout, `run_captured` kills the process group and discards the partial output it reads afterward (`tests/native_process.py:42-49`), so retained evidence for a timed-out command is empty.

**Unverified runtime boundaries**
- Whether the generated NanoISA verifies and runs under `nano_vm`, `nvm2c` and the sanitizers, and whether both compilers pass.
- That the 300-read stress cases fit the instruction budgets they claim.
- That nested functions compile in the C seed. The test excludes the seed for `globals-scopes` (`reference_seed=False`).
- That the hosted workflow's resource limits are enough.

The live hosted qualification still has to establish all of these.
