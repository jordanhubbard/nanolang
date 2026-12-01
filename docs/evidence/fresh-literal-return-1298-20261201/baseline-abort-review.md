Actual Claude static review, session `b1dccb61-6f55-44e9-b98e-2f02d84d7616`. I distinguish this review from executed tests.

# Diagnosis of the baseline carrier-mode abort

**The unchanged original aborts because the carrier lane runs two `set <record>.text "…"` statements that carrier mode does not retain. The cause is not the GC teardown fix, and it is not the candidate diff.** The abort is a fault in the original baseline's carrier lane, not a harness-teardown error. I'd call the control's use of that statement in the carrier lane the harness misuse. The underlying behavior looks like a separate defect in the opt-in carrier engine at faeddf, but that is inferred and not yet pinned. All of this is by reading only, and the pointer arithmetic below is inference from the stack, not a confirmed trace.

## Evidence chain

1. **Where it aborts.** `baseline-abort-gdb/stdout` shows `free(): invalid pointer` at `carrier_values.c:340`. That is the `else free(value.as.string_val)` branch of `release_scalar`. It is reached through `destroy_value` for a `VAL_STRUCT`, then `carrier_destroy_slot` and `nl_carrier_heap_collect`, then `env_carrier_auto_collect` at the start of a statement inside `run_shadow_tests_scope` (`control.c:44`). The collector is correctly destroying an unreachable record. The record it destroys holds a bad string pointer.

2. **What kind of pointer.**
   - The freed pointer is `0xaaaaab513a18`, with chunk header at `…a08`. That is 8 mod 16.
   - `sizeof(GCHeader)` is 40 bytes: 4+1+1+2 for the first fields, then four 8-byte fields (`gc.h:36-45`). `gc_alloc` returns `malloc` base + 40 (`gc.c:265`, `281`), so every gc payload is 8 mod 16.
   - `release_scalar` only reaches `free()` when `gc_is_managed` is false. The pointer looks like a gc payload that was already `gc_release`d and unregistered, that is, a dangling string field. Ordinary `strdup` or `malloc` pointers would be 16-aligned.

3. **How a record can hold one.** `AST_SET` on a field does `record->field_values[i] = value` (`eval.c:6768`).
   - The value is the literal evaluated by `eval_create_string`. In carrier-scope mode `env_carrier_track_string` registers it as scope-owned (`carrier_runtime.c:218-233`, `eval.c:225-229`).
   - `env_journal_store_field` is the only place that retains it, and it returns early when the journal does not own the record (`value_journal.inc:347-348`). The journal is bypassed in carrier mode (`value_journal.inc:246`).
   - `retire_strings` releases the string at frame exit (`carrier_runtime.c:252-258`), leaving the field dangling.
   - Compare bindings: `env_define_var_impl` calls `env_carrier_retain_string` (`env.c:1482`). A field store has no carrier counterpart.

4. **Where `control.c` triggers it.** The shadows `leaf` (`set a.text "changed"`, line 12) and `nested` (`set child.text "changed"`, line 20) both mutate a string field on a carrier-owned record. The first automatic collection after those shadows returns reaches the stale pointers.

5. **Why it is not the V1/V2 GC issue.** `control-correction.json` is right that `gc_state` is process-global and that `gc_shutdown` resets it (`gc.c:248-251`). The default lane in V2 passes with `remaining_gc_objects:414`. The carrier abort is a different failure that only appears once the control reaches carrier collection.

6. **Why it is not the diff.** The baseline is unchanged `original-eval.c`, and the `set` path is not touched by the diff.

7. **Nothing else is implicated.** There is no sign of a missing-root early free. A prematurely collected live record would free valid gc strings and not trip `free()`. Existing carrier tests enable carrier before `run_program` (`test_eval_carrier_active_roots.c:19`, `test_eval_record_binding_ownership.c:517-520`), while `control.c:39` enables it after `run_ctx_init` has already run `run_program`. That is a deviation from the established pattern, but nothing in the backtrace points to it.

## Smallest evidence-backed correction

1. **Confirm which record and statement before editing, without retrying blindly.**
   - Run the baseline carrier lane under gdb or valgrind/ASan and stop at the abort.
   - Print `value.as.string_val`, `gc_is_managed` of it, and `*(StructValue *)object` (`field_names`, which `Leaf`).
   - Better: an ASan "bad-free … previously freed by `gc_release` ← `retire_strings`" report would settle the allocation and free stacks directly.
2. **Then change only the control.**
   - In the carrier lane, drop the two field-`set` statements: `leaf:12` (`set a.text …`) and `nested:20` (`set child.text …`).
   - Keep them in the default lane, where the journal retains the string.
   - Keep the independence checks that don't mutate carrier records. Those are the host-level distinct-pointer assertions at `control.c:48-51` and the assertions that read `b.text` and `box.child.text`.
3. **Align the carrier setup** with the established pattern as a secondary cleanup. Use manual tokenize/parse/type-check, then `env_carrier_enable` and `env_carrier_enable_collection`, then `run_program`.
4. **Gate order.** Prove the corrected baseline carrier lane passes before the candidate runs. A candidate carrier run on the uncorrected control would hit the same abort. That would not indicate anything about the diff.
5. **No original assertions, production code or deadlines change.** Do not retry the same control unchanged. The runner already refuses repeated labels, so the corrected control needs a new label.
6. **File the unrelated defect separately.** If the stack confirms the carrier field-store hypothesis, file a GitHub issue plus a `docs/ROADMAP.md` checkbox: unretained string stores into carrier-owned record fields in opt-in carrier mode. It is out of scope for #1298.

## Pre-registered expectations for the candidate (not results)

- **Representation flip.** In the default lane, `escaped_string_managed` should flip from `false` (V2 baseline) to `true`. The V2 baseline shows `false` because the outer call returns the inner call's raw `strdup`'d copy. If the candidate also prints `false`, the fast path did not engage.
- **Journal counts.** `journal_reclaimed` (baseline 421) and `metadata` (563) should fall for the same workload, by one entry per eligible literal return.
- **Carrier counts.** `registered` and `destroyed` should fall the same way.
- **Unchanged checks.** The balanced-metadata and zero-GC-survivor checks stay unchanged.

## Correction to my earlier gate wording

I previously said the emitter stage's `nanoc_c … -o emitter-program` only compiles the emitter and that a pass would not touch the 10 s shadow deadline. Your correction is accepted. The setup executes the original full dependency shadows with the default 10 s timeout before it publishes the emitter. A pass therefore does exercise the 10 s per-shadow deadline and the 300 s command cap. It does not execute the 12 methods of the Python native-emitter suite. I had inferred the old wording from `run-stage.py:52` alone and had not traced `nanoc_c`'s compile path. Attribution of any timeout to the diff still needs a same-load baseline comparison.
