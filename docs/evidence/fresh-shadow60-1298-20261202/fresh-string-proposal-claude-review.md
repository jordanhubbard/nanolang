# Review: fresh STRING argument adoption

**Verdict:** the ownership idea is sound, but the proposal has one unverifiable premise and several real holes. I'd split it and ship only the literal half first.

## Blocking issues

**1. You can't tell the `create_string` branch from the call site.**
- In the code you pasted, `AST_FIELD_ACCESS` calls `eval_record_field_value(sv, field_name)` and then sets `g_owned_string_result = field.as.string_val` for any `VAL_STRING`.
- That site cannot tell whether the helper returned a fresh copy or the record's stored pointer.
- A copy and a stored original look identical (refcount 1, same flags), so no runtime check at the binding can recover the distinction.
- If any branch returns the stored pointer, adoption frees the caller record's field at parameter cleanup. That is a use-after-free and a double-free later.
- Setting the bit at the call site, as the proposal's wording implies, is unsafe. The helper itself must report "I called create_string" (an out-bool, or a sibling function), and every other caller of the helper must keep its old behaviour.
- The legacy `g_owned_string_result` assignment there is already over-trusting. It is not evidence.
- Required test: a record whose field is read through each helper branch (runtime binding, journaled record, global-derived, nested receiver). Assert `field_ptr != stored_ptr` whenever the bit is set.

**2. Stale `g_owned_string_result` after adoption (pointer-reuse bug).**
- After you adopt pointer P and free it at cleanup, the global can still equal P if P came from the last argument and the callee body ran no wrapper (for example an empty or void body).
- A later `malloc` that reuses the address can then match the `args[i].string_val == g_owned_string_result` ownership test.
- Fix: at adoption, `if (g_owned_string_result == p) g_owned_string_result = NULL;`.
- Also compute the new bit as `snapshot_fresh && args[i].type==VAL_STRING && ptr==g_owned_string_result`, so it is tied to the pointer and not just to the out-bool.

**3. Out-of-range read of `origins`.**
- The binding loop runs to `func->param_count`, not `arg_count`.
- `eval_bind_fresh_record_argument` guards with `index < node->as.call.arg_count`, and your string path must too.
- Without the guard you read past `inline_origins` or the calloc'd array.

**4. Carrier state can change between evaluation and binding.**
- Checking "carrier off" only at bind time leaves a gap. If P was tracked by `env_carrier_track_string` at evaluation time (carrier on) and the carrier is off by the time you bind, the carrier and your cleanup both own P.
- Fix: only the non-carrier wrapper branch may leave the bit true. Clear it in the carrier branch. The check at bind time then becomes a second, redundant guard.

## Smaller findings

- **`g_value_owner == env` is vacuous at the binding site.** `g_value_owner = env` is assigned just before the loop. The same dead check exists in `eval_bind_fresh_record_argument`. If you want a real ownership test, check `saved_value_owner` (null or env).
- **Adopted args need `continue`.** Do not fall through to `discard_copied_binding_literal` for adopted args.
- **Observers of `args[]`.**
  - `trace_function_call`, `tracing_push_call` and any debugger observer (#1293) run before binding. Confirm none retains `args[i].as.string_val` past the call.
  - Previously P outlived the call. Now it dies at frame cleanup.
- **Who frees P in the baseline?**
  - Nothing visible does. `eval_release_call_arguments` appears to handle only callables and the array.
  - If P is simply reachable until GC shutdown, adoption also lowers peak memory.
  - Confirm that. If something does release it (a tracked list), `args[i] = create_void()` would change behaviour.
- **Everything that reads `origins` must mask.** A truthiness test like `origins[i]` or `!= 0` anywhere (builtins, the alias loop) breaks with bit4. The alias loop uses `& 1u`, which is fine.

## Later arguments publishing aliases

- Adoption happens after all arguments are evaluated, so later arguments cannot reach P. P is only in `args[i]` and the single-slot global, which each later wrapper nulls on entry.
- A later argument mutating the source record (`(f r.name (mutate r))`) is safe if the field read is a true copy. That is why issue 1 matters.
- The early-return path (`is_return` at argument i) releases arguments before any adoption, so nothing is half-adopted.
- `args[i] = create_void()` is necessary and correct. Without it the post-call `args[i].string_val == result.string_val` check compares against freed memory. A fresh `eval_create_string` return copy can reuse that address and produce a false alias.
- Returning the parameter is safe, because the return copy happens before cleanup.

## Existing consumers of the record out-param

- The wrapper's `record_snapshot` is read by the argument loop and the `return` statement path. Your separate bool does not touch them.
- Every `eval_expression_impl` site that forwards `record_snapshot` (calls, returns, any block or if forwarding) needs an explicit new-argument decision, passing NULL unless it is the actual literal or field-read site.
- `eval_function_call` writes `*record_snapshot` at its end. It must not write the new bool, so call nodes stay false by the wrapper reset.
- Wrappers must tolerate NULL for the new pointer. Statement and let callers pass NULL.

## Is it worth it?

Literals are 44,905 of 3,555,688 allocs (1.3%). The 582k string-parameter copies are mostly from the routes you are excluding (named, computed, calls). You are adding a pointer and a store to the hottest function in the evaluator, `eval_expression_with_record_origin`, to save an allocation on a minority path. Time cost may exceed time saved.

## Simpler option with no ownership weakening

Do the literal half first, with no new plumbing.
- `evaluated_string_is_fresh` already trusts `AST_STRING` statically. `node->as.call.args[i]->type == AST_STRING` implies a fresh `eval_create_string`, because that case always allocates.
- Gate on the checks that don't need the out-param: `type==VAL_STRING`, refcount 1, `!GC_FLAG_ENV_STRING_BOUND`, carrier off, `i < arg_count`, ordinary non-async non-extern static call, and an `args[i]=void` + g_owned clear on adoption.
- Add field-read adoption only if the counter histogram shows field counts that justify it. Then do it with a helper-reported bit, not a call-site assumption.

## Gate checklist

All of these plus your existing mandatory gates:
- Pointer-identity adoption: the param pointer equals the argument pointer, and the allocation count drops by exactly one per adopted call.
- Two fresh arguments in one call.
- Recursive literal.
- Mutating the caller record during later-argument evaluation.
- Escape into an array, a closure, or a returned struct.
- Non-local return.
- ABA test: adopt, free, then allocate immediately, with the result-alias check running.
- Fallbacks for named, global, borrowed, computed, async, extern and carrier calls.
- Carrier toggled between argument evaluation and binding.
- An argument count smaller than the parameter count.

I retain this as an unimplemented proposal review. The complete histogram makes literal/field adoption marginal; I implement neither path. The listed soundness obligations remain relevant only if this work is resumed.
