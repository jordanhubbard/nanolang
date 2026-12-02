Yes, all three are resolved on the source you pasted. I can't identify a bypass from it.

**1) Setter ownership: resolved.**
- `env_set_current_file` (`src/env.c:1632-1634`) only assigns `env->current_file = path`.
- The `nanolang.h:1030` comment says "borrowed, not copied", so a `strdup` in the setter would contradict the documented contract.
- Any lifetime requirement falls on callers. They must keep the path alive while it is installed. Your census code can only be wrong here if it passes a short-lived buffer, and the pasted source doesn't show it doing that.

**2) `shadow_json_escape` and `unistd.h`: resolved.**
- The function is defined static at `eval.c:149` and the census include is at `eval.c:3706`, so it is declared before use in the same translation unit.
- `unistd.h` is included at `eval.c:39`, not near line 41 (that line is `libgen.h`). It is still included, so the point stands.
- One condition remains: this only holds while `readonly_record_census.inc` is textually included from `eval.c`. If `tests/test_eval_readonly_record_census.c` or anything else includes the `.inc` directly, `shadow_json_escape` would be undeclared there. I can't see that file, so leave it to the hosted compile.

**3) Extern metadata versus FFI: resolved.**
- The `list_int_*` handlers (`eval.c:4270-4310`) and the generic `list_` branch (`4534-4656`) return directly. All of them sit before the async dispatch at `5334` and the `is_extern` foreign call at `5359-5364`.
- Selecting an intrinsic by `call_name` or `list_` prefix therefore never reaches `eval_foreign_call`. `is_extern` on a selected function doesn't imply an FFI call on those paths.
- This assumes `5334` is in the same function as `4270` and `4534`. The locals (`func`, `args`, `node`) suggest it is, but I didn't see the function boundaries.
- The `named_func` lookup at `3712-3725` doesn't include the `list_*` names. A user-declared `list_X_get` therefore doesn't get a chance to override the generic branch. That is existing behavior, not something your census introduces.
- That makes the "declared bodies/aliases refused" guard in the census code load-bearing. It lives in `readonly_record_census.inc`, which wasn't shown, so I can't confirm it from here.

I'm not asking for a setter `strdup` or a blanket extern refusal. The remaining items (compile, lifetime and typing, the `.inc` inclusion above) are correctly deferred to the hosted controls, as you said.
