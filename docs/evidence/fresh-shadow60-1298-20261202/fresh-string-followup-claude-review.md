**Which helper design:** use the sibling with the out-bool. One core function takes `bool *created_copy`. It writes `false` on entry, and writes `true` only on the line after `create_string` returns non-NULL. The old two-arg helper becomes `return core(record, field, NULL)`. The evaluator should call the core directly with a possibly-NULL pointer, not branch between two helpers.

This is clearer because the provenance sits next to the allocation. The caller-set variant depends on a comment saying every STRING return is a fresh copy. The next branch someone adds that returns the stored pointer would then silently produce a use-after-free. With the sibling, that branch gets `false` by default.

## Remaining concrete issues

1. **Bind-time check must use the origin bit, not the global.** `g_owned_string_result` is a single slot, and each later argument's wrapper nulls it on entry. At bind time, arguments before the last will no longer match the global. So the pointer-identity test with the global belongs only where the bit is set, right after that argument's evaluation. At adoption, use just the bit plus the structural checks, and then clear the global if it equals P.

2. **The failure path of the private env helper needs exactly-once ownership.** The helper can fail on OOM or a duplicate parameter name. Decide where P lives at that moment. The safe order is: attempt the define, and only on success do `args[i] = create_void()` and the global clear. If failure frees P itself, `args[i]` must be voided before the free. Then check that error and early-exit teardown of the half-bound env releases each adopted P once and never touches voided args.

3. **The helper must replicate the old helper's side effects.** The old `env_define_string_copy` may set `GC_FLAG_ENV_STRING_BOUND`, register the string in an env-owned list, or set refcount ownership. Adoption must produce an identical binding state, so that cleanup frees it through the same path. Your checks (refcount 1, no ENV_BOUND, managed) are the precondition, but the postcondition must match the copy path.

4. **Consuming `args[i]` changes what later readers of `args[]` see.** This goes beyond the earlier alias check. Look for anything after binding that reads `args[i].as.string_val`:
   - memoization or call-cache keys
   - error and stack-trace formatting
   - debugger or trace hooks (#1293)
   - a post-call `args` dump

   Each of these would now see void. If none exist, say so in the evidence.

5. **The call-node reset must run after the call's own sub-argument evaluation.** `eval_function_call` evaluates its arguments with NULL for the new pointer. Its wrapper must reset the call's own out-bool afterwards. Otherwise a callee `return r.name` could leak `true` outward through a forwarded pointer onto a call-node argument. Assert this in a test: `(f (g r.name))` must not adopt `g`'s return value.

6. **Birth guard against carrier state changes.** You have the creation-time check and the bind-time check. The only gap left is a state flip between the two, with the carrier enabled and then torn down while P stays untracked. That case is safe because an untracked P was never carrier-owned. A carrier-born P has its bit cleared and stays on the copy path. A test should cover both orderings.

7. **Mask every consumer of `origins`.** You already flagged this. Grep for truthiness tests, `!= 0`, and `switch` on the raw value, including builtins and the `inline_origins` zero-init, and list the sites in the evidence.

I see no other unsoundness given the helper contract, birth and bind guards, saved owner, consume-and-clear, and isolated out-bool. Items 2 to 5 are verification obligations, not design flaws.

**On deciding.** Your decision to wait for the six-kind field count is correct. The soundness above doesn't justify the hot-path pointer and store on its own. Also require a timing delta on the hosted run, not just an allocation-count drop.

I retain this as an unimplemented proposal review. The complete histogram makes literal/field adoption marginal; I implement neither path. The listed soundness obligations remain relevant only if this work is resumed.
