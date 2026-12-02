# Review: STRING argument classification census

The change is sound as a diagnostic. I found one design gap that I'd fix before spending the run, and a few things I couldn't verify from the diff.

## Checks you asked for

**Numeric JSON.**
- The format string has 17 conversions: `%ld`, then `%llu` for managed allocations and string parameters, then 4 + 4 + 6 array slots.
- The argument list matches in count and order, and `unsigned long long` pairs with `%llu`.
- The output is valid JSON with bare integers.
- The reader's `raw_decode` on the exact `{"event":"fresh-string-census"` prefix, plus the single-row and child-PID assertion, is fine.
- `dict(**counts, ...)` has no key collisions, because `event` and `pid` are not reused.

**Short-circuit bounds.**
- `literal` is guarded by the node type, `i >= 0`, `i < arg_count` and a non-null `args`.
- Every later dereference (`origins[i]`, `node->…`, `func->params[i]`) sits behind `!literal ||`, so a NULL `literal` means a bounds failure.
- `kind` falls into bucket 3 safely when `literal` is NULL.
- The `else if` chain is exhaustive and exclusive, so `sum(owned) + sum(rejected) == string_parameters` holds by construction. This assumes `++nano_diag_string_parameters` and `++nano_diag_kind_parameters[kind]` sit under the same condition, and that condition isn't visible in this diff. Please confirm it.
- `func->params[i]` is now evaluated for non-literals too. That is safe only if `i < param_count` was already guaranteed upstream, which was true before only because the literal path ran first. Confirm.

**Globals and linkage.**
- The `static` counters must be in the same translation unit as the `src/eval.c` increments and the report. The first insertion's target file isn't shown. If it isn't `src/eval.c`, the build fails or silently gets per-TU copies.
- `memset` needs `<string.h>` in that file. Your syntax pass presumably covered this.
- The removed `nano_diag_literal_parameters` and `nano_diag_eligible_literals` must have no remaining references.
- The extern `nano_diag_gc_allocations` is unchanged.
- The counters are non-atomic. That's fine if the shadow runner is single-threaded in the child, since `is_async` callees are rejected anyway.

**Reader and schema.**
- The mode assertion, artifact name and output file (`string-kinds-census.json`, formerly `literal-census.json`) all changed. Grep for any step, doc or README still expecting `literal-census.json`, `literal-string-counts-*` or the `rejected_*` keys. The retained `literal-count-result/` evidence is a separate case.
- `owned <= parameters` is redundant but harmless.

## Design gaps

1. **Bucket "other" will hide the interesting cases.** It lumps identifiers, concatenation and other prefix-op results, and any other expression kind. Fresh owned strings are most likely to come from concatenation or formatting, which probably land here. Identifiers are probably the largest bucket by volume and are structurally ineligible. Add at least `AST_IDENTIFIER` and the prefix-op/concat kind as separate buckets, or you may need another run.
2. **Rejections are not broken down by kind.** `rejected[6]` is global, so you can't see why field and call arguments fail. A `[kind][reason]` matrix is cheap and keeps the partition check: the total across all cells must equal `string_parameters`. Without it, `rejected[0]` (shape or origin) will be a dominant cell you can't decompose.
3. **First-rejection counts depend on the order of checks.** Document this in the artifact. The per-kind owned counts are the order-independent figures.
4. **"Owned single-ref" is only an upper bound.** A refcount of 1 can still be a borrowed pointer, for example a field or array element that holds the string without a reference. You already state this. Name the JSON key `necessary_prereq_by_kind` rather than `owned_single_ref_by_kind` so nobody misreads it later.
5. **The run depends on reaching `report-start`.** The census is lost if the 60s deadline or the 300s command bound trips. The extra `gc_is_managed` and header reads on all 582k arguments are small, but the deadline is what issue #1298 is about. Consider also emitting the census on the timeout path.

## Verdict

Fix items 1 and 2 before running, and confirm the TU, the counter-site and the `params[i]` bounds points above. The rest can go as is.

I split identifier and prefix expressions from other, retain a six-kind/six-reason first-rejection matrix, and name successful guards necessary_prereq_by_kind. Each kind must independently reconcile accepted prerequisites plus first rejections with its population. I verify the increments/report are in eval.c and inside the original STRING branch of the param_count-bounded loop. All six source edits remain reversible; all three files pass Werror/format syntax checks. Missing census after a timeout remains an incomplete observation, not an inferred zero; I add no signal-handler reporting or deadline change. Actual source normalization and provider checks remain mandatory.
