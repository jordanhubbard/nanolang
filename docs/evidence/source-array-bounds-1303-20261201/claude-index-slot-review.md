This is a read-only review of the revised sequence. I checked it against `codegen.c` and the checked-analysis opcode lists I read earlier. I did not open `local_add`, `local_name_begin`, `nisa_temp_local` or `borrow_slot`, so some points are conditional on those.

**Sequence and ordering: correct**
- The stack trace is `[A I]` to `[A]` (STORE), `[A A]` (DUP), `[A len]` (ARR_LEN), `[A len I]` (LOAD), `[A bool]` (GT, `len > I`). Then `[A]` after `JMP_FALSE`, and `[A bool]` after the second compare. `JMP_TRUE` leaves `[A]`. At the join both predecessors have `[A]`, and `LOAD` followed by `ARR_GET` gives the value.
- The slot is allocated after both operands run in all three emitters, and nothing executes between the STORE and the final LOAD, so a shared slot cannot be clobbered.
- Replacing `ROT3`/`SWAP` with `DUP`, `STORE_LOCAL`, `LOAD_LOCAL`, `ARR_LEN`, jumps and `PUSH_BOOL`/`ASSERT` stays inside the supported lists: `affine_bytecode.c:205-226` has `DUP`, `STORE`/`LOAD_LOCAL`, `ARR_LEN`, the jumps, `PUSH_BOOL` and `ASSERT`; `managed_array_shapes.c` and the owned analyses have them too.
- The profile opcode selection fixes my previous compare-family point. The non-owner profile gets generic `GT`/`GE`, which affine admits. The owner profile gets the `I64_*_S` forms, and the ordinary path always uses `I64_*`.

**Frame-header golden (`via_at 0 1 0` to `0 2 0`)**
- The direction is right, since one anonymous INT slot is added to a function with one declared local.
- It is a predicted value, not an observed one. The self-hosted shadows have not run. Confirm it by running that shadow, and only then keep it.
- Search for other goldens or tests that encode local counts or `.function` headers for functions containing `at` or `array_get`. That covers shadows, Python tests, retained `.nvm`/C expectations and verifier budgets. One updated assertion does not show this is the only one.
- The golden bakes in one slot per call site. Add a two-site shadow to pin whether the policy is per site or shared. With a shared slot the one-site golden stays 2.

**Issues and risks**
1. **Slot growth:**
   - One new local per `at` call site inflates every frame, including recursive and hot compiler functions. It also adds to the VM frame size and to native `t[]` frame sizes, and it needs overflow handling at the 16-bit local count.
   - Because the live range is just the sequence, one scratch slot per function would be safe and cheaper. Use it if the infrastructure caches a function-level slot; otherwise a test with several hundred `at` calls in a single function must compile, verify and run in the VM and natively.
   - The C seed checks `had_error` after `local_add`, which is good. Also check the `borrow_slot` result for a negative or failing index before casting it to `uint16_t`.
2. **Debug metadata:** `local_name_begin(cg, index, NULL, TYPE_INT, ...)` in the ordinary C path passes a NULL name. Check that it does not call `strlen` or `strdup` on NULL when debug info is on. Also check whether a matching end call is required for the name range, or whether the range stays open to the end of the function.
3. **Runtime cost:** the success path goes from 1 instruction (`ARR_GET`) to 12. The compiler and shadow suites use `at` heavily, so measure before and after on bootstrap stage times and on the slowest 10 s shadows. This is the main deadline risk.
4. **Error classification changes:**
   - A non-array receiver now fails in `ARR_LEN` ("not an array") before `ARR_GET`, so any negative test that matches the old `ARR_GET` message needs updating deliberately.
   - A U8 or enum index is now stored into a slot declared INT. nvm2c may refuse it at translation time ("exact int operands") instead of failing at run time. The U8-index test should pin which happens in each engine.
5. **Mixed/owner FLOAT profiles remain the decisive acceptance:** the mixed profile's `DUP` can still hit the affine rule "refuse to duplicate reference authority" (`affine_bytecode.c:622-624`) if the array operand counts as owned or an observation there. Only a result from that checked profile settles it, not C-only tests.
6. **Both emitters must produce the same slot count and shape,** or the C-seed and self-hosted bytecode differ. Add one differential test that compiles the same `at` forms through both and compares emitted bytecode.

**Required tests (beyond the running list)**
- Several `at` sites in one function, nested `at` in the index, and an unused result.
- Indices `-1`, `len`, `len+1`, 4294967296 and INT64 extremes in the ordinary, C-borrowed, `.nano`-borrowed and owner profiles.
- Check that `list_T_get` and a user-declared `at` are unchanged.
- The existing shadows and bootstrap fixpoint, with fresh original 10 s and 300 s gates.

C-only passes establish nothing about the self-hosted or checked producers.