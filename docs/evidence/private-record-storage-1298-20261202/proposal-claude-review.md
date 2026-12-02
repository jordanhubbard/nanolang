**Verdict: implementation may proceed once the corrections below are written into the design.** I found no blocker that needs a redesign. Three items are real defects in the described design and need explicit text. I reviewed from the source shown only and did not run anything.

## Required corrections

**1. Materialization must move `struct_name`, not just the two buffers.**
- `allocate_struct_carrier` points `record->struct_name` into the packed name text. A private slot does the same. If only `field_names` and `field_values` are moved, `struct_name` still points into the scratch slot.
- Use `allocate_struct_carrier` itself as the "public allocator", not `create_struct`. `create_struct` deep-copies strings, callables and nested records, which you want to avoid.
- Copy the Value cells shallowly. Then move `struct_name`, `field_names`, `field_values` and `packed_names=true` into the original header. Free only the temporary header.
- Do all of this in `env_journal_export_node`, after the `!entry->owned` early return. That return is what makes it idempotent.
- Do it before the resource loop and before any `owned=false` write. An allocation failure then aborts with nothing half-transferred.
- The walker already reads `fields` after `env_journal_export_node` (`env.c`, `env_transfer_shadow_graph`). It pushes children from the new array, so the ordering is correct today. Keep it that way.
- Identify a private entry by its explicit slot-token resource, never by pointer shape. `value_journal.inc` forbids that inference.

**2. One predicate must decide slot use and journal registration.**
- `env_journal_record` returns early when `!env`, `env_carrier_enabled(env)` or `!journal_key`. In those cases nothing owns the record except the carrier.
- A slot allocated in that situation would be freed with `free()` on an interior pointer. Carrier teardown calls `release_struct_carrier_names`, which frees `field_names`.
- Compute `private = runtime_binding && env && !env_carrier_enabled(env)` once in `env_define_var_impl`. Pass it down through the nested `create_struct_owned_impl` recursion and into `env_journal_record` as an explicit parameter.
- `journal_reserve_constructor_resources` and the recording code must take the same flag. Otherwise the `count != constructor_resources` exactness check fires.
- Private records then count as header plus slot token, instead of header, `fields` and `field_names`.

**3. The slot token needs its own release kind and an export exemption.**
- Add `JOURNAL_SLOT` to the `JournalRelease` enum and to the dispatch in `journal_retire_entry`.
- The export loop currently does `if (resource->field < 0) { resource->owned = false; continue; }`. That blanket must skip the slot kind, or the scratch slot leaks or is freed while old pointers are live.
- Put the header first and the slot second in the resource order. Slot release then happens before the STRING and signature releases, as you describe.
- Slot release must find the page from the slot header and use `page->owner` (NULL once detached). It must never take the arena from the `env` argument of `journal_retire_entry`. A shared body can be retired by a different environment than the one that created it.
- When the creator clears first, the last owner retires the body into a detached page. That case needs a test.

**4. Detach must unlink pages before the arena goes away.**
- In `env_journal_clear`, unlink each surviving page from both the all-pages list and its class-available list before clearing `owner`.
- The arena and journal are freed at the end of that function.
- Free empty pages at detach time. Free detached pages when `live` reaches 0.
- Journal clear also runs from `env_clear_variables` between evaluations, so repeated clear/reuse produces a new arena while old detached pages are still alive. That is already in your controls.

**5. Alignment and sizing.**
- Slot payload offsets and stride must be multiples of `_Alignof(max_align_t)`. Add a `static_assert` that `sizeof(Value)` is a multiple of `_Alignof(char *)`.
- Layout order: values, then name-pointer vector, then text.
- Run the checked-overflow arithmetic before any allocation. Keep the fail-stop on a NULL field name.
- For `field_count==0`, `field_values` must be non-NULL and distinct from `field_names` (and from the text region that `struct_name` points to). `allocate_struct_carrier` guarantees this today with `malloc(1)`.

**6. ASan: poison the right bytes.**
- Poison the whole page at creation. On acquisition, unpoison only the requested bytes, not the stride. Otherwise overflow into stride padding or into the next slot goes undetected.
- Keep the slot headers unpoisoned.
- Guard on both `__SANITIZE_ADDRESS__` and `__has_feature(address_sanitizer)`.

**7. Audit every non-journal release of record buffers.**
- Interior-pointer `free()` is the main new hazard. Grep all of `src/` for `release_struct_carrier_names`, `free(...->field_values)`, `free(...->field_names)` and `env_free_value` callers.
- In the code shown, the only ungated callers are `env_release_binding_value`, `env_release_array` and `free_tuple`.
- `env_release_binding_value` is gated by `env_journal_owns(env, …)` and `env_release_array` by `env_journal_owns(ctx->env, …)`, so they are safe. A record owned by a different environment's journal that was never shared would reach `env_free_value`.
- `env_module_rollback` frees a `retired` environment that has no journal. That path is safe only if no runtime binding can appear in the retired symbol suffix. Add a note or an assertion for it.
- The unseen part of `eval.c` and the builtins must be greped before the candidate is accepted.

## Interactions I checked that need no change

- **Journal keys and generations.** Keys are header addresses and headers stay ordinary, so slot reuse cannot alias a journal key.
- **Child tracking.** `record_children` and `discard_fresh` use only header pointers and generations.
- **History.** `journal_live_resource` compares live string and signature pointers against field cells. After materialization the cells are identical, so history semantics are unchanged.
- **Sharing.** The copy in `env_journal_share_node` resets the source handle, so there is exactly one slot token per body. The shared vector is never pooled.
- **Return path.** The shallow return copy (`eval.c:5464`) stays ordinary.
- **Adoption paths.** `adopt_record_literal` and `adopt_snapshot` never copy, so they never create a slot.

## Required controls beyond those you listed

- **Exported-while-bound.** A function returns a record whose nested field aliases a private binding's child. After the public-boundary export, clear the environment and free the result with the ordinary helper. Compare outcomes and allocation behaviour against the disabled baseline.
- **Scratch lifetime.** Export a record, clear the environment, then free the result. Run under strict ASan and confirm no access to the scratch slot.
- **Resource counts.** Private records have different resource counts and different pooled-vs-malloc thresholds. Identify any original test that asserts those counts or allocation counts for runtime-binding copies before implementing. Those need paired baselines, not edits.
- **Carrier-enabled environments.** Add a control proving that a carrier-enabled environment never creates a slot.
- **Memory floor.** A 64KB first page per touched size class costs memory when many record shapes appear. This is non-blocking. Consider a smaller first page per class.

With corrections 1–7 recorded in the design and those controls added, implementation may proceed.
