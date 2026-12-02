I couldn't read the source in this session: only Docs, Drive, Sheets and Coursera tools were available, with no file or shell access. This review comes from the diff, test and workflow text you pasted. It found no clear correctness bug in the C change, but the items below should be fixed or confirmed before the push.

**Fix before push**

1. **The baseline comparison isn't isolated.**
   - The baseline is `30996…` and the candidate is HEAD, with at least four commits between them. The workflow hashes files but never proves that `src/eval.c`, the test and the Makefile are the only source differences.
   - Any other source change in between would be counted as adoption effect in the metadata and `journal_reclaimed` comparisons.
   - It also means the candidate `Makefile.gnu` is overlaid on source that didn't have it.
   - Add a check that `git diff --name-only 30996 HEAD -- src tests scripts Makefile.gnu` is exactly the expected set.

2. **The adopted binding can differ from the fallback.**
   - The fallback binds `param_value`, but the adopted path binds `args[index]`, and the code between them is invisible in the diff.
   - Bind `param_value` instead and require `param_value.as.struct_val == args[index].as.struct_val` as an eligibility condition.
   - Better still, route both paths through one helper. The adopted call passes `TYPE_UNKNOWN, NULL, false, …, true, true`, and I can't confirm that matches what `eval_define_runtime_var` passes.

3. **The ownership check is weak.**
   - The only check is `assert` on pointer equality. It is compiled out under `NDEBUG`, and it can't detect the new symbol registering the same pointer with the journal a second time. That would be a double free at env retirement.
   - Use an explicit `abort()` check, and assert that the journal entry count is unchanged across the bind.

4. **The controls miss the main risk, which is a call that isn't constructor-origin.** Add these cases, each expecting 0 adoptions:
   - An identity call `(arg_take_box (arg_id saved) …)` where `arg_id` returns its parameter.
   - A call returning a field of a named record, and a call returning a module-level record.
   - The same call result used in two arguments.
   - A callee that stores its adopted parameter into an array, a list, a global or a wrapping record, then returns. This tests whether `set` and container stores copy or take the pointer.
   - Argument evaluation that hits an early `return`.

5. **`borrowed-formal-api` may not cover real borrows.** It mutates `params[0].type` after type-checking. If real borrowed formals are represented some other way, such as a flag, the row passes without testing them.

**Verify, because these would fail CI or silently disable the feature**

- **`origins` type.** Confirm it is `unsigned char *`. If it is `bool *`, bit 2 collapses to 1, so nothing adopts and the string-ownership bit gets conflated with the record bit.
- **`env_journal_owns` cost.** If it is an O(n) scan, it makes recursion quadratic, because it now runs per struct argument.
- **`discard_copied_binding_literal`.** Confirm it keys on literal AST nodes and can't free an adopted `AST_CALL` value.
- **Carrier rows.** They expect 0 adoptions, which assumes `env_carrier_scopes_enabled` is true after `env_carrier_enable` plus `env_carrier_enable_collection(NULL,0)`. If it isn't, those rows fail loudly, which is a CI failure and not a false acceptance.
- **`eval_expression_with_record_origin`.** It now replaces `eval_expression` for every call argument. Confirm it has no side effects beyond setting the flag, and that it leaves `g_owned_string_result` intact.
- **SAN overrides.** The `CFLAGS=` and `LDFLAGS=` overrides replace the Makefile's flags, so they may drop `-lffi`, `-ldl`, `-lpthread` and module include paths. Diff them against the sibling `source-array-bounds.yml` recipe.
- **Baseline hash list.** The pre-overlay hash step reads `src/module_builder.c`. If that file doesn't exist at `30996`, the step raises `FileNotFoundError`.

**Acceptable as designed**

- The exact adoption counts in candidate mode and the 28-row key-set equality.
- The `adoptions == 0` rows requiring identical metadata and reclaim counts.
- The mutation of `caller` after the public call, which catches aliasing.
- ASAN leak detection.
- The `adopted` counter bumping only on a successful bind.

One weak point: `journal_reclaimed` going down is a proxy. It could drop for unrelated reasons, so I'd keep the metadata inequality as the primary signal.
