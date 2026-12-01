Actual Claude static review, session `b1dccb61-6f55-44e9-b98e-2f02d84d7616`. I distinguish this review from executed tests.

# Assessment of the fresh-literal return-copy proposal

**Verdict: I found no blocker. The narrow rule is supported, and I'd call it sound as stated.** I did not edit or run anything.

**Caveat on provenance.** I had no shell, so I could not run `git show faeddf:...`. I read the checked-out worktree, which is on `work/5.1-default-value-journal-1149`, and I did not confirm its `src/eval.c` matches faeddf. Please check my line numbers against faeddf before relying on them. I also didn't confirm the name of the function that encloses `eval.c:5278-5461`. I'll call it "the eval_call user path".

## Why it is sound

1. **The result is provably the constructor's fresh root.**
   - `AST_STRUCT_LITERAL` yields a `VAL_STRUCT` only at `eval.c:6160` (spread) and `eval.c:6207`. Both go through `eval_create_struct`, `eval.c:234-237`.
   - Union literals return `VAL_UNION` (`eval.c:6082`), so the `VAL_STRUCT` test excludes them.
   - Errors return `create_void()`.
   - A `return` inside a field or spread source returns the inner value with `is_return` set (`eval.c:6101`, `6133`, `6188`), so your flag check excludes it.

2. **The root can't be seen before it is complete.**
   - Field values are evaluated into scratch arrays first (`eval.c:6185-6203`, `6129-6154`).
   - `create_struct_owned_impl` (`env.c:2155-2182`) runs no user code. It calls `env_journal_record` only after all fields are filled, and nested records are cloned inside it.
   - `eval_create_struct` then adopts the root into the carrier (`eval.c:236`).
   - Control transfer during field evaluation therefore never produces a half-registered root.

3. **Custody survives parameter and local cleanup.**
   - The cleanup loop (`eval.c:5433-5456`) frees only symbol names, `struct_type_name`, string values and callable metadata. It never frees records.
   - Constructor records are registered under `g_value_owner`, which is `env` for the whole call (`eval.c:5337`). Journal entries last until `env_journal_clear` (`value_journal.inc:447`), not until scope exit.
   - The proposal's guard `eval_has_tracked_record` (`eval.c:252-256`) reads the same owner. `g_value_owner` is restored only at `eval.c:5458`, after the copy block.

4. **Carrier mode holds the root across frames.**
   - `env_carrier_leave_value` (`carrier_runtime.c:289-292`) re-holds the result in the parent frame.
   - Collection only starts on entry to a new `eval_expression` or `eval_statement` (`eval.c:275`, `293`), and it includes the held roots (`carrier_runtime.c:367`).
   - The skipped `env_carrier_track` at `eval.c:5422` was a second registration of a copy, not what keeps the original alive.

5. **The aliasing is unchanged, so the copy wasn't protecting anything extra.**
   - The existing copy (`eval.c:5405-5414`) only strdups strings and callables. Arrays, unions, tuples, hashmaps and nested record pointers stay shared.
   - The constructor already deep-copies strings, callables and nested records out of locals and parameters (`env.c:2162-2177`). Anything it shares by pointer, the copy shared too.

6. **Existing code already returns fresh constructor results uncopied.**
   - `call_function_at` (`eval.c:7669-7687`) copies only strings and returns records as-is. That is the public path and the `((f) ...)` path at `eval.c:5518`.
   - Tests such as `test_eval_value_journal.c:89-100` and `:203-215` pass through it. They assert gc-managed fields with `ref_count == 1` and balanced metadata allocation.
   - Raw-string and gc-string consumers already cope: `record_carrier_cleanup.inc:11-12`, `carrier_values.c:339-340` and the test's `release_result` all handle both.

## Cases you asked about

| Case | Result |
|---|---|
| Spread `{..base, k: v}` | Eligible. The constructor copies every merged field. Borrowed array, union and tuple pointers are shared exactly as before. |
| Callable fields | The constructor creates its own copies and journals the name and signature (`value_journal.inc:301-304`). The old path copied the copy and left the original alive. |
| Nested records | The constructor registers children (`value_journal.inc:279-297`). Export walks the whole graph (`env.c:746-800`). |
| Carrier scopes | No new hazard (point 4). |
| External API | The `call_function` path (`eval.c:7783`) is untouched. In the eval_call path, field strings go from raw `strdup` (journal `FREE`) to gc strings (journal `STRING`). I found no consumer that would break (point 6). |
| Result inside an `if` | Not covered. `AST_RETURN` at `eval.c:6439-6450` sets `is_return`, so it keeps the copy. |

## The deliberate behavior change

- Each eligible call drops one journal or carrier entry at teardown. `journal_retire_entry` counts owned entries (`value_journal.inc:391`).
- An exact-count test with a top-level literal return through an AST call would see one fewer retirement per call.
- I read about six of the 23 test files that match the count APIs, and none pins that path:
  - `test_eval_value_journal.c:244-251` — `exercise` returns an int and `arrays` has no return.
  - `test_eval_result_lifetime.c:89-91` — the result is a union.
  - `test_eval_cross_environment.c:129-133` — counts are asserted only for modes 4 and 6, where `body` returns an int.
  - Existing record-return tests return a bound `result`, not a literal.
- I did not read `test_eval_carrier_field_walk.c`, `test_eval_carrier_pressure.c` (counts only through direct API calls), `fixtures/carrier_active_roots.nano` (`root_siblings` source not seen) or the other 17 files.

## Meaningful controls

Positive, where the copy should be skipped:
- `return R{ text: s }` with a string parameter `s`. Check that `eval.c:5441` doesn't free the result's text.
- `return Leaf{ action: fn, text: "x" }` with the metadata allocated/released tracking from `test_eval_value_journal.c:69-102`. This is the gap, because the existing tests all return a bound `result`.
- Nested literal: `return Holder{ child: Leaf{...} }`.
- Nested record from a borrowed parameter: `return Holder{ child: a }`. Mutate or drop the caller's `a` afterwards.
- Spread `return {..base, k: v}`.
- Repeat these through `call_function` in default mode and in carrier-collection mode. The latter should follow `test_eval_carrier_active_roots.c:24-30`, plus `gc_get_stats()` reaching zero after teardown as in `test_eval_carrier_pressure.c:30`.

Negative, where the copy must stay:
- `return local`, `return (call)`, `return (if c {lit} else {lit})`.
- A literal return nested in an `if`.
- A union variant literal.
- A literal whose field expression does a lexical `return`.
- A literal that fails in `eval_record_field_context` (`void` result).

## Exposure in the original parser constructors

`src_nano/parser.nano` has top-level `return Parser {` at lines 63, 163, 287 and 516, and `return LexerToken {` at 414. These are directly eligible. Most `NameParseResult` and `TypeParseResult` returns sit inside `if` blocks and are not. From the indentation, the ones at lines 862, 933 and 1024 look like top-level tails. Confirm that against the source before counting them. I'm making no performance claim.

I did not touch `Puck1252/module_builder.c` or any assertion or deadline.
