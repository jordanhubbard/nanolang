I reviewed this by reading only and compiled or ran nothing. These are the remaining blockers, most serious first. Items 1 to 3 I'd fix before the hosted run. Items 4 to 7 are cheap to check first.

**Likely blockers**

1. **Use-after-free in `eval_read_argument_proof`.** `file = env_current_file(env)` keeps a pointer into the environment. If `env_set_current_file` frees or replaces its stored string (typical for a strdup-owning setter), the restoring call `env_set_current_file(env, file)` reads freed memory. `file` is read before the first set and passed back after it. Copy it first with a local strdup, or save and restore the raw field, and free the copy after. This runs on every admitted-shape call, so it would corrupt the census itself.

2. **Compile and link visibility of `shadow_json_escape`.** `shadow_json_escape` is used inside `eval.c`, but it normally lives with the shadow-observation code that `main.c` includes, not `eval.c`.
   - `eval.c` needs the declaration, and `getpid` and `getppid` need `<unistd.h>`.
   - The standalone test binary links `COMMON_OBJECTS` and `RUNTIME_OBJECTS`. Confirm that the object defining `shadow_json_escape` is in one of them, or the test link fails.
   - `readonly_record_calls.h` also uses `strncmp` and `strrchr` and relies on `call_dispatch.h` for `<string.h>`. Include it directly.

3. **False-positive admission for an extern or foreign callee.** The callee guard refuses `body`, `alias_of`, async, gpu and effects, but not `selected->is_extern`.
   - A user `extern fn at(...)`, or any extern named `list_X_get`, has no body and passes. The proof would then admit a call to a foreign function, contradicting the "invoke no foreign callable" comment.
   - Add an `is_extern` refusal. If builtins are registered as externs, refuse only externs that aren't in the builtin set.
   - Add a control for it.

**Fixture lifetime and typing**

4. **`owner_controls` allocator mismatch.**
   - `create_struct`, `env_create_owned_struct` and the exported value may come from different allocators. They may be GC-managed, or have names that are not carrier names.
   - The manual `release_struct_carrier_names` + `free(field_values)` + `free(record)` is only valid for `allocate_struct_carrier`-style records. Otherwise you get an invalid free or a leak.
   - Verify each value's allocator, or build all three with the same carrier allocator.
   - For `shared`, confirm that freeing both environments does not double-free the graph.

5. **`list-get` leaf custody.** If the eval `get` path returns the stored `StructValue*` instead of a deep copy, env cleanup frees `caller_leaf` and your later manual free is a double free. Check the copy semantics of that path before relying on the "freed after env" ordering.

6. **Typechecking of the controls.**
   - `list_CensusLeaf_*` is called with an `int` field, and no `List<CensusLeaf>` is instantiated in the source. The typechecker may reject the undefined or ill-typed call, so `ASSERT(type_check(...))` fails.
   - The setter control mutates an immutable parameter (`set p.number 7`). That is likely a typecheck error unless parameters are mutable.
   - A refused-at-typecheck control proves nothing about the census. Confirm both typecheck, or restructure them.

7. **Carrier-mode assumption.** The carrier pass asserts `shadow_calls>0` and `calls==bindings`. That presumes `eval_bind_fresh_record_argument` still falls through to the copy path under carrier scopes. If carrier mode takes the fresh path, the census hook is never reached and calls are 0.

**Smaller items to verify, not blockers**

- **Build wiring.** `override CFLAGS +=` in `census.mk` is appended after `Makefile.gnu` has been parsed. Any `:=`-derived flag variables won't see it, and hard-coded `obj/` paths bypass `OBJ_DIR`. Check the built objects with `nm`, or grep for the `nano_test_readonly_record_census_emit` symbol in `bin/nanoc_c`.
- **AST and token names.** Confirm the names I can't see: `TOKEN_PERCENT`, `TOKEN_AND`, `TOKEN_OR` and `TOKEN_NOT`, `prefix_op.args` and `arg_count`, `concrete_func_name`, `contextual_func_name`, `eval_binding`'s signature, and `handle->owners.count`.
- **List dispatch guard.** Confirm that the surrounding list branch in `eval.c` is still gated on a `list_` prefix, so `eval_read_call`'s `strncmp` doesn't change which names reach it. `EVAL_READ_LIST_EMPTY` can never be returned, which matches the old dead `is_empty` branch.
- **`ASSERT_EQ` with `size_t`.** It prints through the test macro's format; confirm it tolerates `size_t` and `int` operands without warnings under `-Werror`.

The counting and accounting logic holds up. Each non-admitted call increments exactly one refusal reason, the hash probe terminates, and the row sums reconcile with the totals.
