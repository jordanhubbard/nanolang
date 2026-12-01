I verified the fixes below and found one concrete remaining bug and a few test gaps. I did not execute or edit anything. I read the C reset sites, the borrowed and nano resets, the test, and the places that rebuild `nisa_names`.

**Fixes verified**
- **C ordinary:**
  - Every `local_count = 0` has a matching scratch reset (`codegen.c:3847/3848`, `4778/4779`, `5449/5450`, `5483/5484`, `5632/5633`, `5691/5692`).
  - The nested-function path saves the scratch at `:3816` and restores it at `:3924`.
  - The index type is taken before the operands compile (`:1587`).
  - The scratch is allocated after both operands (`:1592-1596`).
- **C borrowed:** the cache is reset in `borrow_compile_function` (`borrow_codegen.inc:1586`) and allocated lazily in `borrow_source_array_read` (`:395-405`). I found no code that lowers `b->count`, so a scratch allocated in an inner scope is not reused for another variable.
- **Nano ordinary:** the scratch is reset in `nisa_reset` (`:802`) and `nisa_emit_function_effects` (`:9406`), and saved and restored around nested functions (`:970`/`:998`). It is allocated after the operands and the optional `CAST_INT` (`:7826`).
- **Nano checked:** `nb_source_read_slot` is reset in `nb_reset_locals` (`:375`), with a shadow (`:386`), and allocated lazily at `:1910`.
- **Slot lifetime:** nothing runs between STORE and the final LOAD, so nested reads finish before an outer read stores its index.
- **Test and capacity:** the 300-site test would have exposed the old 256-slot refusal in the checked profiles, and the failed-shadow test now requires the bounds or assertion text.

**Concrete bug (medium): the globals emitter does not reset the scratch**
- `nisa_emit_globals` rebuilds `nisa_names`, `nisa_types` and `nisa_named_slots` at `nanoisa_codegen.nano:3351` and again at `:3364`, without touching `nisa_source_read_slot`.
- If any function was emitted first, a global initializer containing `at` would reuse that function's stale slot number, for example `"5"`.
- The header is built from `locals = (array_length nisa_names)` (`:3362`, `:3368`), so `STORE_LOCAL 5` would exceed the declared `__init__` frame. That fails verification or touches the wrong slot.
- The reverse also leaves the scratch set after `:3364`, which only the next function's reset clears.
- Whether it triggers depends on whether the driver emits globals after functions. I did not find the real call order, since the greps only show shadow callers.
- Reset the scratch at both points. Add a test with a global initializer containing `at` in a module whose earlier function also uses `at`, plus a module with two such initializers.

**Test gaps**
1. **Sharing in the ordinary profile:** `test_many_reads_share_function_scratch` (`:304`) can only detect per-site slots in the checked profiles, because of their 256-slot cap. In the ordinary profile 300 per-site locals still pass. Add an assertion on the emitted local count: the nasm text from the standalone emitter, or the frame header for `nano_virt`.
2. **Reads across scopes:** nothing tests a first read inside an inner block (an `if`, a loop body, a match arm or a lambda), followed by a new `let` and a later read outside it, to confirm no clobbering. I found no truncation that would cause this, but it is cheap and it is the invariant the shared slot depends on.
3. **Frame-header golden:** it expects two locals for two reads. A test with two nested or sibling reads plus a lambda would pin that nested functions get their own scratch.

**To verify (not demonstrated)**
- **`par` lowering:** if `par` branches run concurrently in one frame instead of being extracted as separate functions, one shared slot would be a race. The `nisa_has_par` handling suggests branches are separate, in which case the nested reset covers it. Confirm.
- **Metadata:** `local_name_begin(..., NULL, ...)` now runs once at the first read. Confirm `test-local-binding-metadata` still passes when that first read is in an inner scope.
- **`array_get` in checked profiles:** only `"at"` is handled (`borrow_array_builtin`, the FLOAT branch, `nb_expr`), and `array_get` there is untested. This is not new.

No release approval is implied.