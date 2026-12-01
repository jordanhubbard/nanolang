# Review of the final candidate patch (`final-candidate-review.patch`)

This is read-only. I read the patch against the worktree sources and checked the callable-ownership paths. **I found no correctness blocker to publishing this isolated draft for exact-head CI.** No release acceptance.

## The callable branch (`eval.c`, new lines 28-36)

- **Narrow gate.** It runs only when the new value is `VAL_FUNCTION`, the existing field is `VAL_FUNCTION`, and `env_carrier_owns(env, owner->value)`. It runs after the STRING helper returns false.
- **Order.** It assigns the new callable, then discards the previous one with `discard_array_callable`, which frees the name and the signature (`eval.c:1150-1153`). The replacement is a distinct fresh object, so there is no aliasing hazard.
- **Falls through otherwise.** A non-owned record, or a field that was not a function, takes the existing path unchanged. The default journal path is untouched. The skipped `eval_export_shadow_value` is a no-op for non-aggregates.
- **Single owner.** Scopes track only strings, so the new callable has one owner (the record). Carrier destroy frees the current field's metadata and the branch frees the replaced one, so nothing is freed twice.

## Evaluated-callable ownership across expression paths

In every path I read, an expression producing a function value yields independent, freshly allocated metadata.
- **Function identifier.** The identifier branch builds a new `create_function` (name `strdup`ed, `env.c:3225-3234`) with a copied signature.
- **Variable holding a callable.** It goes through `eval_borrowed_value`, which copies (`eval.c:1157-1160`).
- **Field read.** `AST_FIELD_ACCESS` returns `eval_borrowed_value(field)`, a copy (`eval.c:6296-6297`). `eval_record_field_value` has only that one caller, so its raw return of a stored callable is never exposed.
- **Array element read.** It uses `copy_array_callable` (`eval.c:1260`, and `:6906`).
- **Builtin accumulators.** The `reduce` accumulator is copied (`eval.c:2885`).
- **User call returning a callable.** The callee's own return expression is one of the fresh paths above. The callee's local callable symbols are freed afterwards, separately from the result.
- **Not read:** effect-handler resume values and match-arm payload bindings. I did not trace them. The default journal already registers a stored callable's name and signature as owned resources (`value_journal.inc:353-355`), so a non-fresh value would already double-free in default mode. The carrier branch relies on exactly the same contract and adds no new assumption.
- **Hooks.** The new discard sits in `eval.c`, which the test builds with the metadata hook, and the allocations are in hooked `env.c`. Both sides of the name accounting are therefore observed, consistent with your balanced 433/433.

## Tests

- **Shadow additions.** `set a.action fresh_return_target` (identifier) and `set a.action a.action` (field alias) run in both lanes. The default lane goes through the journal and the carrier lane through the new branch. Two extra callable creations explain the metadata going from 431 to 433.
- **Not covered:** a variable holding a callable, a call returning a callable, an array element callable, and a C-level callable control with a non-owned refusal. All use the same copy contract, but they are cheap to add.
- **STRING tests.** They are unchanged from the earlier review: repeated replacement, aliases, raw and untracked inputs, and the escape control. This patch adds a distinct raw-old-plus-tracked-new case (`:134-137`), which closes the gap I listed.

## Evidence scope to keep straight

- **Which source passed what.** The original strict-SAN 134-method, parser, spread, storage and 12-neighbor results belong to the STRING-only variant. The final callable source has only the combined new-target normal and strict-SAN passes with rebuilt changed objects. Do not attribute those neighbor results to the final source. CI's cold build is the first run of the original targets against it.
- **Pinned counts change.** Any reader or receipt that pinned the earlier numbers needs re-deriving, since the metadata count is now 433. I did not check whether the carrier row and the cross-profile equality still hold.

## Reachability of host-record STRING or callable field stores

- **Ordinary function source is closed.**
  - The checker allows `set x.field` only on a `TYPE_BORROW_MUT` owner (`typechecker.c:6524-6530`).
  - Parameter admission for borrows is limited to service declarations or `resource` records whose fields are all int, float or bool (`nominal_types.c:174-190`). That matches your reading.
  - So a `&mut` parameter cannot carry a STRING or callable field, and a host record in that position cannot reach these stores from function source.
- **Remaining routes.** Shadow bodies, which the fixture shows can `set` on a `let` record, and synthetic or private C APIs. I did not read why shadows bypass the checker rule, so I would keep your open roadmap item (reproduce or rule out) as written.

## Other notes

- **Left unchanged.** Non-owned records keep their old store behavior, including the old callable going unreleased, as the roadmap items state.
- **Wording.** The commit and PR text should name the STRING and callable repairs separately, each tied to its own evidence.