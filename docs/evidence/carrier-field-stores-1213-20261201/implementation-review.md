# Review of the `#1213` carrier string-field store fix and its regression

This is read-only. I read `candidate-review.patch`, the worktree sources it touches, and the typechecker and journal paths needed for reachability. I did not run anything. I did not see the normal/SAN results you describe, and the original-component run is still in progress. No release acceptance.

## Source, API and refcount lifecycle

The helper is correct as written. I found no defect.

- **Gate.**
  - It requires a `VAL_STRING` input, a non-null `VAL_STRUCT` owner and `env_carrier_owns(env, owner)`.
  - It also requires the field index to be in range and the existing field to be `VAL_STRING`.
  - Anything else returns false and the old path runs, so default journal history and non-owned or host records are untouched. In default mode `env_carrier_owns` is false.
- **Acquire before release.**
  - `env_carrier_retain_string` (`carrier_runtime.c:240-246`) takes the field's own reference only when the pointer is in the scope list. Otherwise the helper stores a fresh `create_string` copy.
  - The new value is installed before the old field is released, and the old field is `gc_release`d if managed and `free`d if raw.
  - The scope reference is left alone, so frame exit still drops it (`retire_strings`, `carrier_runtime.c:252-258`).
- **Same-pointer cases.**
  - A tracked alias that equals the field's own pointer gets reference plus one, then the old release brings it back. It ends at the same count.
  - A raw same-pointer input is not tracked, so it is copied before the raw storage is freed.
- **After the helper.** `AST_SET` returns early and skips the journal store and the no-op string export. The default-journal path is unchanged (`eval.c:6765-6770`).

## Test adequacy

- **Restored stores.**
  - Both `set a.text "changed"` and `set child.text "changed"` now run in the carrier lane, with the blanking removed.
  - This is self-validating: on the unfixed baseline those stores abort the process, so a passing carrier lane means the helper handled them.
  - The default lane keeps its mutations and the old assertions.
- **`field_references`.**
  - 128 replacements, each asserting the text, `ref_count == 1` and unchanged GC object count and usage, so both a leaked old field and a premature free would fail.
  - Identical-pointer tracked alias ends at refcount 1. Raw same-pointer is copied and managed at refcount 1. The stack string is copied (`!= text` after mutating it). An untracked managed string is copied, the external reference stays at 1, and the field is independent after the host releases it.
  - A non-owned caller record, an out-of-range field (`-1`, `1`) and a non-string value are all refused with identity preserved.
  - It ends with collection, absolute zero GC objects and usage, and `registered == destroyed + transferred`.
- **`mutated_escape`.**
  - It mutates a nested child's string through the helper, then uses the explicit `env_carrier_export` after leaving the frame, then closes the environment. The record is `transferred == 2`.
  - It reads the text after close at `ref_count == 1`, releases recursively, and checks zero GC objects. That matches what I traced: field reference independent of the scope's release.
  - The earlier mistaken use of the default `env_export_c_value` on a private carrier was a harness error, correctly replaced. I would keep that history on record, as you do.

## Gaps worth adding (none weakens an assertion)

1. **Raw old field with a different tracked new string.** The raw case covered is the same-pointer copy. The real source route is a record produced by a non-fresh return, which holds `strdup` fields, then `set`. A C case or a source shadow would cover `free(old raw)` with a distinct new value.
2. **A mutated record escaping through the public `call_function`.** The C escape uses the private export. A function that sets a field and returns the record would exercise the public carrier path with its copy-policy raw strings.
3. **No function-field coverage.** The helper only takes `VAL_STRING`, so a function-field store still replaces the old callable without releasing it (leak, not a dangling pointer). That matches your second roadmap item.
4. I have not seen the hosted reader rows for the carrier lane after the restore; the earlier `transferred == 4` and cross-profile equality expectations are unverified against this patch.

## Reachability of host-record STRING and callable field risks

- **Ordinary function source.**
  - The checker rejects `set x.field v` unless the owner is a `TYPE_BORROW_MUT` binding (`typechecker.c:6524-6530`: "I require an exclusive borrowed owner for field mutation"). Resource flow also requires an available exclusive borrow (`resource_flow.c:642`).
  - A `let mut` local record is refused. Only an `&mut` parameter can be set.
- **Where a non-owned record could appear.**
  - An `&mut` parameter keeps the caller's record identity instead of copying (`env.c:1465-1466`). If a C host enters an interpreted function with a host-created record passed as `&mut`, `env_carrier_owns` is false, the helper refuses, and the old unretained store runs.
  - So host-record STRING stores need both an admitted `&mut` function and a host entry through the C API, not source alone.
- **Whether that source is admitted for string-bearing records.** `test_eval_value_journal.c:74-76` says the source refuses heap-bearing exclusive borrows and calls its interior writes a synthetic descriptor probe. I did not locate the refusal code, so I cannot confirm it for string or callable fields. This is exactly what your second roadmap item should reproduce or rule out.
- **Shadows.** The fixture's `set a.text` on `let a` sits in shadow bodies and passes `type_check`, so shadows are an admitted route the function-body rule does not block. I did not read the shadow-body checking path to say why.
- **Source-created records are interpreter-owned.** Records created in source are adopted only from struct literals (`env.c:1560-1564`); call results, including foreign returns, are copied. So the dangling-store hazard is confined to the `&mut`-on-host-record case, if it is source-admissible at all.

I would not claim the host-record or callable cases are reachable or ruled out until the roadmap item's actual reproduction exists.