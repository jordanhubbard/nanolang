**Verdict:** I don't see a design-level blocker in the narrowed rule. The quoted source doesn't establish four preconditions, though, and the first is an actual mismatch with the API you quoted. All four need to be pinned down before implementation.

**1. The parameter bind site can't currently reach the adoption path (required change).**
- `env_define_runtime_var` passes `adopt_record_literal=false`, so `env_define_var_impl` clones (`env_create_owned_struct`).
- Adoption through `env_define_evaluated_runtime_var_with_record_origin` requires `expression != NULL && expression->type == AST_CALL`, `runtime_binding`, and `record_snapshot`. So the parameter bind must receive the actual argument AST node, not just the `Value`.
- That API's guard also admits `env_carrier_owns(env, value)`. Your carrier exclusion therefore lives only at the call site.
- Control: add a dedicated parameter-adopt wrapper that asserts `!env_carrier_scopes_enabled(env)` and `!env_carrier_owns(env, value)` before delegating. Otherwise a later caller can reach `env_carrier_hold` through the parameter path.

**2. Retention in the journal-only case is not shown by the quoted code.**
- The only retention you cited is `env_carrier_hold`. A journal-only root fails the `adopt && env_carrier_owns` test and falls to `env_carrier_track_binding(env, value)`.
- You rely on that call being a no-op when carrier scopes are disabled, with no registration, refcount change or second owner.
- Control: before implementing, read `env_carrier_track_binding` and `env_carrier_owns` for that mode. Then add a test asserting journal entry count, callable-metadata count and root identity are identical before and after the bind. If it isn't a no-op, branch around it explicitly.

**3. Which environment's journal owns the root? (the likeliest real defect)**
- Arguments are evaluated in the caller's environment, with `g_value_owner` equal to the caller. The proof bit is set there, so the root is journaled in the caller's environment.
- Your bind-time recheck uses `env_journal_owns(env, …)` and `g_value_owner==env`. If `env` is the fresh callee environment, the check can never be true and the feature is dead code.
- The tempting fix is to journal or transfer the root into the callee environment. That would change journal lifetime, and `return p` would then escape a root owned by an environment that is about to retire. That is exactly the case you excluded.
- Control: record the evaluating environment at argument-evaluation time. At bind, recheck ownership against that environment, and assert the callee environment cannot outlive it. Async, spawn and closures are already excluded.
- A test should show `p` still valid after the callee environment retires and before the caller's retires, and a returned `p`, `p.inner`, `p.cb` and `p.text` surviving.

**4. Teardown must not free adopted roots through the symbol.**
- Before, the clone was journaled in the callee environment and teardown freed it once.
- Now the callee symbol points at a caller-journaled root. If callee teardown frees `runtime_binding` struct symbol values separately from the journal, that is a double free or an early free.
- Control: confirm symbol teardown never releases struct values for `runtime_binding` symbols, or that it consults the journal. Run an ASan test where the callee retires first with callable fields present, plus a metadata balance check.

**Secondary points, no new blocker:**
- **Duplicate roots:** your assertion approach is sound, since proof-bearing values come only from constructors or forwarding returns evaluated per argument. Also assert that no root is nested inside two different argument roots. `Outer{inner: p}` returned from a callee shares `R` with the adopted `p`, and that is safe only while neither side frees through the symbol (point 4).
- **Forwarding proof:** the bit-1 proof for returns of an adopted `p` must be false when the returned value came from a variable, a global, or one branch of a conditional. Your proof-false tests cover this. Add the case `(if c p global_struct)` where only one branch is proof-bearing.
- **Discard helper:** unchanged is correct, since it ignores `AST_CALL`. `eval_release_call_arguments` touches only top-level `VAL_FUNCTION` values, so struct-field callables rely on the journal, which is consistent with point 4.

None of this is execution or performance acceptance.
