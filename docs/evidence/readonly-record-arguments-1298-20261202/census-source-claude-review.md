I reviewed only the text you pasted, with no tools and no builds. The measurement-only structure holds: the hook sits after the fresh-adoption refusal and before the original `eval_define_runtime_var`, so no copy is skipped. I found nothing that corrupts product behavior. There are several defects that could make the census give a wrong or unreadable answer, ranked below.

## Blocking

1. **A zero count can't be explained, and the controls skip the real entry path.**
   - The proof refuses on carrier, `g_value_owner != env`, tracing, shape and journal-private, and none of these is counted separately.
   - The controls reach the subject through `call_function`, the public entry. The workload reaches it through `run_shadow_tests_scope` inside the forked child.
   - If `g_value_owner` is only set by the public entry, or the seed enables carrier scopes during shadows, the census reports about 0 eligible. That would read as a legitimate "no-go".
   - Fix: add per-reason refusal counters to the JSON. Add a control that runs the subject through `run_shadow_tests` and asserts a nonzero eligible count.

2. **Tracing is not verified in the workflow.** The proof returns false for every call under `TRACING_ENABLED`, and the workflow never checks that macro is off. Emit a `tracing_compiled` field and assert it is false.

3. **The proof's selector is looser than your proposal.**
   - Dispatch and the proof share `eval_read_call`, so the proof admits any `list_*_get`, `_length` or `_capacity` suffix.
   - That includes `list_Item_with_capacity` (your own control expects `CAPACITY`), which you may not intend as a read.
   - Keep the shared function for dispatch parity. Give the proof an exact-grammar wrapper that rejects `with_capacity` and extra underscore segments.
   - Please also confirm the enclosing dispatch condition is exactly a `list_` prefix. The refactor only preserves behavior if it is.
   - `EVAL_READ_LIST_EMPTY` is unreachable under last-underscore parsing, since `is_empty` parses as `empty`. Your selector control expects `NONE` for it. That behavior matches the original, but the proposal says `is_empty` is implemented.

4. **The control fixture has gaps.**
   - The setter case has two statements, so it is refused by the `count != 1` check, not because it is a setter. The checker may also reject `set` on a non-`mut` parameter, which would fail the control before it runs.
   - No negative control exercises `nano_test_readonly_journal_private`: a shared, exported, array-held or unregistered handle. An always-true predicate would pass every current control.
   - No runtime control exercises list get, length or capacity. Only the selector table does.
   - There are no shadowed or colliding-name controls.

## Likely compile or API risks

I couldn't verify these from the pasted text. Check each before CI:

- **`shadow_json_escape`:** is it visible from `eval.c`, or is it static elsewhere?
- **Headers:** `getpid`/`getppid` need `<unistd.h>`.
- **Prototypes:** `nano_test_readonly_record_census_reset`/`_named`/`_emit` are non-static with no prototype in `eval.c`. `nano_test_readonly_journal_private` has none in `env.c`. This breaks under `-Wmissing-prototypes -Werror`.
- **Field names:** `prefix_op.args`, `concrete_func_name` and `contextual_func_name` need checking against `nanolang.h`.
- **`env_current_file` / `env_set_current_file`:** if the setter frees or duplicates the string, the saved `file` pointer dangles.
- **Checked-function bindings:** `eval_binding` returns NULL when `checked_function_name` is set. Your local-function-binding rejection is therefore dead code. The formal-name check still covers parameters.

## Semantic over-admission (census only)

`eval_read_value_type` treats `STRING`, `ARRAY`, `DYN_ARRAY` and `HASHMAP` as scalars. A bare `return p.items` or `return p.text` is admitted. That is looser than "scalar or an unchanged-copied container pointer". It is acceptable for an upper-bound census, but state that in the readback. Confirm the old constructor copies array payloads unchanged before trusting the go decision.

## Workflow and custody

- The census proceeds only with exactly one PID-bound event, and it fails closed otherwise. The raw stderr and identities are retained even on assertion failure. That part is sound.
- `census-readback.json` is skipped when an assertion fails. Write the parsed events before asserting.
- The existing `shadow-completion-diagnostic.yml` is rewritten in place, which loses the reproducer for the earlier retained evidence at HEAD. Use a new workflow filename.
- The test binary doesn't depend on `tests/test_eval.c`, so edits to it won't rebuild.

I'd fix items 1–4 before dispatching the workflow.
