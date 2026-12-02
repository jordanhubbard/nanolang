# Review: private read-only record parameter borrowing

**Verdict:** the narrowed design is sound in principle. I would not implement it until the corrections below are made and an admission census shows it will fire often enough to matter.

## Blocking corrections

1. **Fresh-literal retirement can free the borrowed record.**
   - After binding, `eval_call_impl` calls `discard_copied_binding_literal(node->as.call.args[i], args[i], &symbol)` (eval.c:5412). It retires a fresh `AST_STRUCT_LITERAL` argument because the old clone copied it.
   - If the symbol now borrows `args[i]`, that retire runs before the body and leaves the callee with a dangling record.
   - Either refuse `AST_STRUCT_LITERAL` arguments (and any argument for which that function would retire the value), or prove it is a no-op when the pointers are equal. The existing adoption path has the same pointer-equal shape, so I'd check how it avoids this.
   - Also keep the new path strictly behind the existing origin-2 adoption path. A fresh call-result argument should still take the old route.

2. **I have not seen what the binder does after the adopt branch.**
   - Lines 1546–1565 of `env_define_var_impl` are not in the packet. They may note, retain or export the new symbol's value.
   - `env_carrier_track_binding` and `env_carrier_hold` are also unseen. They are probably inert with carrier scopes disabled, but the proposal rests on that without showing it.
   - Required: show that the private binder registers no second owner, root, journal entry or string alias for the borrowed pointer. Also audit every symbol-scanning root, GC or note pass for a symbol whose `runtime_binding` record is not its own allocation.

3. **Intrinsic selection must be shared, not mirrored.**
   - A guard that re-matches `list_*_get/length/capacity/is_empty` by string drifts from the dispatcher over time.
   - The dispatcher parses by `strrchr` last underscore and consults `env_get_enum` at run time.
   - Extract one selector function used by both the guard and the dispatcher. The guard admits only its read-only outcomes. Apply the same rule to array read/length.
   - The guard must run under the callee's module and file context with the formals treated as bound. Restore the context on every exit, including early refusal.
   - Reject an inner call if any of these hold:
     - the name has a visible value binding, resolved with the same `eval_binding` logic that `eval_call` uses;
     - `env_get_function` finds a declared body or alias for that name;
     - the name collides with a formal;
     - `borrow_mode` is nonzero.

4. **Drop enum-name field access from v1.**
   - Line 6314 decides "enum variant vs field" with `env_get_var_visible_at(line, column)`, which is flow- and site-dependent.
   - The guard runs before the callee's symbols exist, so it cannot replicate that decision.
   - Admit a field access only when its object is an identifier that is one of this call's formals.

5. **Key the qualifier on the dispatched `Function*`, not the call node.**
   - `eval_call` substitutes `bound_name` when the name resolves to a function-valued binding, so `checked_function_name` alone does not identify the callee.
   - Use the `Function*` actually selected, and require all of these:
     - `effect_count == 0`;
     - not `is_gpu`, `is_async` or `is_extern`;
     - body is a block with exactly one `AST_RETURN`;
     - no `func_expr`;
     - not tracing;
     - `g_carrier_environment == NULL` as well as scopes disabled.
   - `is_pure` is ignored, as you intend.

6. **Journal ownership gate.**
   - `env_journal_owns` accepts shared handles (`journal_resolve`). Require a direct, unshared, owned entry in this `env`.
   - Re-check ownership at bind time, after all arguments have run.
   - Pointer-keyed ownership can ABA if a later argument frees and reallocates. The old clone read the same pointer then, so behavior is not worse, but state it.
   - The "identical argument pointer" check is vacuous, because `param_value = args[i]` for structs. The real gate is `env_journal_owns`, so don't count the vacuous check as proof.

## Public-C entry and later argument effects

- **Public C entry.**
  - `call_function_at` has its own binder (eval.c:7742), so it cannot reach the new private path. That is structural.
  - The real risk is internal calls inside a public-entry body, where `g_value_owner == env`.
  - C-supplied borrow-typed parameters keep the caller's unregistered pointer, so `env_journal_owns` fails and they refuse.
  - Add a test that proves this. A public function takes a `&Record`, calls a getter on it, and must show zero admissions.
  - Add a second test where C passes back a previously exported record.
- **Later argument effects.**
  - Binding happens after all arguments run, so mutation by a later argument is seen identically by clone and borrow.
  - Add a test: `(f p (mutate-p!))`, and `(f p p)` with two record formals. The existing "distinct arguments reuse one fresh root" abort belongs to the fresh path only and must not fire here.
  - Admitting a zero-call body (apart from intrinsics) is what makes the borrow safe. The callee can run no user code, effect or callback, and it triggers no journal retire. Assert that invariant in a comment and a test.
- **Escape.** The returned STRING is copied (eval.c:5463) and containers or opaque handles are the same pointer under both behaviors. That holds only if the evaluator itself reads the field, as in the next section.

## Field identity

- The guard should be a pure predicate over the AST and the actual record. Execution then runs through the unchanged evaluator, so the field lookup logic is not reimplemented.
- Run the runtime field-type check per call: scalar, array or hashmap handle only.
- Be careful with union and tuple fields. The constructor copies them shallowly, so they match old behavior, but refuse them in v1 anyway.
- STRING field reads are probably fine, because the return copies, but they need ASan-backed tests, with the string used both as the return root and inside an operator.

## Proof cost

- Run the cheap necessary checks first: block count, formal type, actual type, flags. Only then walk the body.
- Use a small hard budget, for example 16 nodes.
- Do not cache in v1. The AST is mutated at call time (struct-literal name inference, concrete names), and the runtime field check can't be cached anyway.
- Measure the guard's cost on non-admitted calls, because those pay it without benefit.

## Is it worth a measured implementation?

Only conditionally, because of the admission rate. The profile says 64 of 100 samples are parameter binding, but not how many of those callees are single-return getters. Compiler-style accessors like `(parser_peek p)` or `(at p.tokens p.pos)` plausibly qualify, but unproven.

Before implementing, do both of these on the real workload (factory300/shadow10 sources, on a build host):

1. A static census of functions with a record formal whose body fits the qualifier.
2. A test-only counter of how many bound record arguments would be admitted, weighted by call count.

Set a go/no-go threshold in advance, for example a minimum share of the 64 parameter-binding samples. If it falls below that, stop. If it passes, the implementation is small and well-bounded, and the plan is otherwise adequate.
