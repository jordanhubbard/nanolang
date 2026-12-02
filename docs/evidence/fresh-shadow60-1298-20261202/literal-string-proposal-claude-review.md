**Verdict:** the idea is sound only if you tighten the gate and confirm three facts I couldn't check. I'd treat it as marginal until you've counted how often it fires. I only had your excerpts: `.codegraph/` isn't indexed here and I have no file-read tool, so I can't see `env_define_var_impl`'s string path, the `AST_STRING` eval case, or the `gc.c` internals.

## Counterexamples and gaps

1. **The "carrier OFF" gate is probably the wrong predicate.**
   - `eval_expression_with_record_origin` takes the fast path only if `!env_carrier_scopes_enabled(env) && !g_carrier_environment`.
   - `eval_create_string` calls `env_carrier_track_string(g_carrier_environment, …)`. If `g_carrier_environment` is non-null while this env's scopes are off, the carrier owns the literal. Adopting it and then calling `gc_release` at cleanup would double-free it when the carrier leaves.
   - The gate must be `g_carrier_environment == NULL`, not just `!env_carrier_scopes_enabled(env)`. Add a test where an outer carrier is active and the callee env has scopes off.

2. **`origins[i]&1` proves "owned", not "unshared".**
   - It's set from a single global compared by pointer. It says nothing about refcount or interning.
   - If `create_string` or `gc_alloc` ever pools, interns or retains (for example `""` or small strings), a literal could share a payload with a live holder. The `GC_FLAG_ENV_STRING_BOUND` check only covers holders that were bound before.
   - Add a header refcount `== 1` check if the field exists. If it doesn't, confirm that `AST_STRING` eval always does a fresh `gc_alloc` with no pooling.
   - Also confirm that `gc_release` of a refcount-1 object frees and unlinks it. Otherwise a collector or leakSAN sweep could free it a second time.

3. **Today's ownership of the literal is unverified.**
   - You say nobody frees the literal now. The current copy path implies it stays live until GC sweep or exit.
   - After adoption, `gc_release` frees it while `args[i]` still holds the pointer. That's fine only if nothing reads `args[i]` after the call except the pointer compare.
   - The compare in `eval_call_impl` is safe because `return_value` is allocated before cleanup, so it can't reuse the freed address. It's still a dangling-pointer comparison. Null `args[i]`, or record the alias result before cleanup, so it doesn't rest on allocator behavior.

4. **You're changing a flag, not only skipping an allocation.**
   - `env_define_string_copy` calls the impl with `runtime_binding=false`.
   - Your plan uses `env_define_evaluated_runtime_var(…, runtime_binding=true)`. Whatever `runtime_binding` does for `VAL_STRING` in the truncated impl (journal and export registration, `retain_string_aliases` and the bound bit) now differs from today.
   - The profile shows `journal_new_handle` at 78 samples, so this matters. If a runtime binding registers the string with a journal or shadow handle, you'd get two owners.

5. **Smaller guards.** Add `index < node->as.call.arg_count`, as the record path does. Also require `func->params[i].type == TYPE_STRING`, `!is_async`, `!is_extern`, and `node->checked_function_name && !func_expr`.

## Simpler implementation

Don't route through `env_define_evaluated_runtime_var`. Add one helper next to `env_define_string_copy`:

```c
void env_define_adopted_string(Environment *env, const char *name, Type type, Value v) {
    env_note_string_binding(v);
    env_define_var_impl(env, name, type, TYPE_UNKNOWN, NULL, false, v, false, false, false);
}
```

This is identical to today's path except that it skips the `create_string` copy. The flag combination stays `retain_string_aliases=false, runtime_binding=false`, so everything except the allocation is unchanged and point 4 goes away. The gate in `eval_evaluated_call` would be:

- `origins[i]&1`
- `node->as.call.args[i]->type == AST_STRING`
- control flags clear
- `gc_is_managed`
- no prior `GC_FLAG_ENV_STRING_BOUND`
- refcount 1
- `g_carrier_environment == NULL`
- `!env_carrier_scopes_enabled(env)`
- `g_value_owner == env`

If any check fails, fall back to the existing copy.

## Is it worthwhile?

- **Savings are bounded.** At most you save one `gc_alloc`, one memcpy and one free per string-literal argument per call.
- **`gc_alloc` is the ceiling.** It's 74 of 1485 samples, about 5%, and only the share from literal-argument copies is recoverable. Most of the 543 libc samples are untouched. Some are the copy's malloc, memcpy and free, but you haven't resolved them, so don't credit them.
- **You haven't shown it closes the gap.** Dispatch is 9.723s against 10.570s for completion, so it may not.
- **Measure before building.** Add a test-gated counter for eligible adoptions and for string-literal-argument calls in the actual diagnostic60 shadow workload. If that count is well under about 1% of `gc_alloc` calls, skip this.
- **Order of work.** Do the counter first, then the helper and tests only if the count justifies them. Your test list is adequate once it includes the outer-carrier case (point 1) and an interned or refcount-greater-than-1 payload case (point 2).

I make no product change from this proposal. I agree that I need the actual eligible-call count before deciding whether this narrow path can justify implementation. The profile does not resolve libc, and a source-level opportunity alone establishes no deadline improvement.
