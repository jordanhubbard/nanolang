# Review of the explicit record-origin diff (branch `work/5.1-fresh-call-record-origin-1298-20261201`)

This is read-only. I read `candidate.patch`, the live `eval.c` call chain (`eval.c:261-280`, `3638-3658`, `5481`, `5710-5725`, `5793`, `5888`), and the adoption and journal paths in `env.c`. I did not run anything. **I found no semantic blocker.** There are specific negative controls I would add before whole-factory timing, and one API-surface check.

## The flag's lifecycle

- **Reset and scope.**
  - `eval_expression_with_record_origin` clears the flag on entry (`eval.c:56`). Only the `AST_CALL` case forwards the pointer (`:5888`), through `eval_call`, `eval_call_impl` and `eval_evaluated_call`.
  - Every other expression form, including conditionals and borrow-mode calls, uses `eval_expression` with NULL and so stays false.
  - Argument evaluation (`:5700`) uses NULL too, so nested calls cannot set the let's flag.
- **Where it is set.** The only writer is the end of the ordinary user-function path (`eval_evaluated_call`, patch lines 149-152). The async, extern, first-class (`func_expr`) and builtin paths return earlier and leave it false.
- **Per-expression, not global.** The flag is a stack local per `let`, so it is safe across reentrancy, coroutines and C-API callbacks. Builtin callbacks and the public `call_function` use `call_function_at`, which never touches it.
- **Post-call code.** After `eval_evaluated_call`, `eval_call_impl` returns the record unchanged (`:5711-5724` only touches STRING results).

## The origin rule

- **Setting the flag.** `fresh_record_snapshot` requires a top-level `AST_RETURN` whose value is a struct literal, or a call whose own flag was set. It also requires a completed `VAL_STRUCT` without control flags and `eval_has_tracked_record` true. At the end it is exposed again only if the result is still a non-returning, tracked struct.
- **Shallow copies are excluded.** When the copy path runs (identifier returns, call returns without the flag), `fresh_record_snapshot` is false and the flag is false. So a non-literal root is not adopted, and a forwarding chain only stays fresh if every link is a literal or a forwarded flagged call.
- **Constructor guarantee.** The literal's root is created by `create_struct_owned_impl`, which deep-copies nested records, strings and callables (`env.c:2162-2177`). The root is therefore unaliased from callee locals, apart from array, union and tuple fields. Those were already shared by the old binding copy, which used the same constructor, so adoption does not change what they alias.
- **Cleanup and ownership.** Callee cleanup frees only strings and callables (`eval.c:5433-5456`), never records, and the journal or carrier already owns the root. The adopted binding therefore has one owner, the same model as the existing literal adoption (`evaluated_record_is_fresh`).

## The adoption gate (`env.c:26-41`)

- **Required conditions.**
  - A runtime binding (`runtime_binding`, i.e. `g_value_owner == env`).
  - `expression->type == AST_CALL`.
  - A struct value without control flags and a non-borrow declared type.
  - `env_carrier_owns(env, value) || env_journal_owns(env, value)` on the binding environment.
  - Together these keep global lets (which clear `g_value_owner`), C-owned, unregistered and cross-environment roots on the copy path.
- **False negatives are safe.** The end-of-call `eval_has_tracked_record` runs after `g_value_owner` is restored to the caller's value (`eval.c:5469-5471`). If the caller's owner is NULL or another environment, the check is false and the old copy runs.
- **Binding sites left conservative.** Only `AST_LET` passes the flag. `set x (call)`, parameters, loop and match bindings, and argument evaluation still copy.
- **Reachable effects.** The adopted binding then holds the root directly. Later `set a.field` mutates the root, which is unaliased. `let b = a` and `array_push` copy through the usual paths. `List_T_push` stores the binding's own record pointer, as before.

## Evidence consistency

The deltas are exactly consistent with this rule. Journal entries fall by 140 (288 to 148) and carrier registrations by 140 (294 to 154), while callable metadata falls by 137 (433 to 296). The three-entry difference matches three `Box`-typed adoptions, which carry no top-level callable. That supports the flag engaging only where intended. I am making no timing claim.

## Targeted negative controls to add before timing

These are all new cases; none changes an existing assertion. Run each in default and carrier lanes, normal and strict sanitizers.
1. **Shallow nested copy.** `fn mk() -> Box { let b: Box = Box{ child: … } return b }`, then `let x = (mk)`. It must not be adopted, so the entry counts must equal the unchanged baseline, and mutating `x` must leave the next `mk` result independent.
2. **Forwarding through a binding.** `fn f() -> T { let t: T = (g) return t }` where `g` returns a literal. `t` is adopted but the identifier return copies, so the caller must see a non-snapshot result. Check there is no double free of the shared nested child.
3. **Conditional, first-class and module-qualified calls.** `let x = (if c (g) (h))`, `((choose) arg)` and `Mod.make` must stay on the copy path (counts equal baseline).
4. **Global let and `set`.** `let G: T = (make)` at top level and `set a (make)` must still copy.
5. **Early unwind by an effect handler.** A callee `return Leaf{ x: (perform Op) }` where the handler returns early must produce no adoption and no leak under LSan.
6. **Distinct roots.** Two calls produce distinct host-visible roots. Mutating one leaves the other unchanged.
7. **Collection pressure across a forwarding chain.** `let a = (f)` with `f -> g -> h` and a 128-iteration allocation loop in an argument. The root must survive collection between return and adoption.
8. **C boundary.** A host function that `let`-binds a call result then returns it, escaped to C after close with `ref_count == 1`. Also a host-created record passed as an argument alongside an adopted binding.
9. **Aliased array, union or tuple field.** A literal sharing a caller array: mutations visible through both, array freed exactly once (like the borrowed-array escape control).
10. **Async.** An `async fn` returning a literal, run through the scheduler, must not adopt and must not leak a flag across coroutines.

## One API-surface check

The patch adds `env_define_evaluated_runtime_var_with_record_origin` to `nanolang.h` (`:1049-1050`). I did not check whether any public-API or exported-symbol inventory test (for example the public C literal API tests) pins the header's symbol set. Confirm that before the CI cycle, because a pinned inventory would fail on the new symbol.

I found no change to the original 10/300 limits or any assertion in the patch.