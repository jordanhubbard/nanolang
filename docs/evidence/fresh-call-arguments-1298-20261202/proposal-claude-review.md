# Review: parameter adoption of the record-constructor origin proof

I read this as a design review only, from the excerpts you gave. I can't confirm the pieces they don't show.

## Verdict

Reusing the exact let-binding proof for a parameter is sound for freshness. A true proof means the argument expression was an `AST_CALL` whose callee returned a new constructor result, or a forwarded one. Identifier returns, shallow copies, borrows and builtins never set the proof. So the adopted record cannot be aliased by a named binding.

My concern is lifetime, not freshness. Adoption changes who keeps the record alive after the call. I can't prove a counterexample from the excerpt, but the points below are blockers until verified or narrowed.

## Blockers and narrowings

1. **Lifetime asymmetry (the main one).**
   - Today the parameter is a copy, so its record is journal-retained until env retirement.
   - The proof accepts `carrier_owns || journal_owns`.
   - A carrier-only record is collectible once the call scope closes and the parameter symbol is gone.
   - The non-fresh return path copies shallowly, and the shallow copy is tracked with `false`:
     - Nested `VAL_STRUCT` fields keep the same pointer, so `return p`, `return p.inner` and `return (Wrapper{...})` of a non-constructor shape would leave the result sharing the argument's nested records.
     - `return p.cb` returns a `VAL_FUNCTION` that this path never copies, so its signature stays owned by the record.
   - With the copy, those nested records and callables lived in the journaled copy. After adoption they live in the original, and if that original is carrier-only they dangle after the next collection.
   - **Narrowing:** for parameters, adopt only when `env_journal_owns(env, value)` holds, not carrier-only. This costs nothing in benefit, since your savings are the journal copies.
   - **Controls:** under strict ASAN, call `(f (make_wrapper))` where `f` returns `p`, `p.inner` and `p.cb`. Force collection (allocation churn, or a later `env_carrier_auto_collect`) after the env scope closes, then read the nested fields.

2. **Gap between proof and binding.**
   - The let path binds immediately. Here, later arguments, `trace_function_call` and the other arguments' scope entries and collections run in between.
   - The helper's re-check of `env_*_owns` at bind time is necessary and should stay.
   - Each argument needs its own proof local, written into `origins[i]` immediately and only when `args[i].type == VAL_STRUCT && !is_return`.
   - Add an assertion that no two proof-bearing arguments share a `StructValue*`. A literal cache or interning would break the "fresh per evaluation" premise. Test two calls to a constructor with an all-constant literal and check the pointers differ.

3. **Discard and release interaction.**
   - `discard_copied_binding_literal` must decide "copied" from the actual outcome. Skip it whenever `symbol.value.as.struct_val == args[i].as.struct_val`, not merely when the argument AST is a literal.
   - Set bit1 only for `AST_CALL` arguments, so the literal-discard route stays disjoint.
   - Verify that `eval_release_call_arguments` never retires a record. Today the original snapshot must survive it, since you say it persists until env retirement.

4. **Bit semantics.**
   - `owned = owned || origins[i]` must become `origins[i] & 1`, as you say. It is only reached for `VAL_STRING`, but the mask removes the dependency on that.
   - `origins[i]` is currently assigned a bool, so write it as `(string_owned ? 1 : 0) | (record_proof ? 2 : 0)`.
   - Guard `i < node->as.call.arg_count` in the parameter loop before indexing `origins`.

5. **Bind route.** `eval_define_runtime_var` picks runtime versus non-runtime binding on `g_value_owner == env`. Inside the loop that holds because the code sets `g_value_owner = env` just above. Either assert it, or keep the same condition and fall back to the original route when it fails. Otherwise `runtime_binding=true` skips `env_export_journal_value` in a case where the original did not.

6. **Exclusions.** Keep async/extern/spawn, computed callees and `call_function` on the original path, as proposed. Also exclude `is_mut` and borrow formals, and any case where the formal type is not a struct type.

## Required adversarial controls (beyond yours)

- Return forms: `p`, `p.inner`, `p.cb`, `p.name`, and `Outer{p: p}` (which must deep-clone). Combine with a later argument that allocates heavily.
- `(f (make) (make))` and recursion where the forwarded proof chains through three or more levels.
- A proof-false twin of each case (identifier, conditional, borrowed return), to confirm the copy count is unchanged.
- Counter checks: journal entries drop by one per adopted argument, and normal/strict-SAN source and custody counts stay balanced.

I have not touched any code. Anything that depends on `env_define_var_impl`'s treatment of the fresh flag, `env_carrier_leave_value`, or `eval_release_call_arguments` still needs reading before implementation.
