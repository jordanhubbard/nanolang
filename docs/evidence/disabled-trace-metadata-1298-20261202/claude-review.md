# Review of the disabled-trace-metadata repair (#1298)

I reviewed only the diff and the two tracing excerpts you pasted, and executed nothing. The production change is correct, but it is only weakly protected and its claimed effect is unverified.

## What looks right

- `param_names` is declared, filled, passed and freed entirely inside the guard. When `TRACING_ENABLED` is off, `trace_function_call(...)` expands to `((void)0)`, so the guard removes only dead work. Dropping its unevaluated arguments loses no side effects.
- The enabled block is unchanged, so enabled behavior should be preserved.
- The guard keys off `TRACING_ENABLED`, which `tracing.h` defines only under `NANO_INTERPRETER`. That matches the stub branch of the header.

## Gaps, most important first

### 1. Nothing verifies the disabled side
- The new test runs only in the enabled configuration. If the guard were deleted outright, it would still pass.
- If the guard were inverted to `#ifndef`, it would fail, because the names would fall back to `"arg"`. So it protects the enabled side against regressions and says nothing about the disabled side.
- Your retained evidence for the problem is a machine-code audit of the failed image. The roadmap item requires the test suites to pass on the changed source, but not a post-fix machine audit. Without a rerun of the same audit on `53f`, "malloc/fill/free is gone under O3" is an inference. A syntax check plus an identical preprocessed block shows the source is right, not that the object code changed.
- Add a roadmap requirement to rerun the exact-seed audit against the GCC image from this branch and retain it. Also confirm the audited object was built without `NANO_INTERPRETER`.

### 2. The build flag is unconfirmed
- The audit shows no-op trace hooks, so `eval.c` was compiled without `NANO_INTERPRETER` in the deadline build.
- The new test needs `eval.o` compiled with `NANO_INTERPRETER`. Check that `test-eval-assignment-tracing` in `Makefile.gnu` gets an `eval.o` built with that define.
- If `test-eval` and the tracing target share one `eval.o` but need different defines, `-j2` or `-j` can race or reuse the wrong object. The workflows now pass both targets in one `make` line, so check that rule specifically.

### 3. The tracing target is new to these CI jobs, with no baseline
- The first hosted run combines a changed test and a changed `eval.c`.
- If it fails, you cannot tell whether the cause is this diff or a pre-existing break of the tracing target in that environment. You hit this before with the fixture.
- Run the changed test against the unmodified `eval.c` first, or confirm that the original tracing test already passed under these exact workflows. The first run should include a baseline-source leg.

### 4. The output assertions are loose
- **Values:** `value: 7` is a prefix match, so it would also match `70` or `7.5`. Anchor it as `value: 7\n`.
- **Strings:** `value: "kept"` assumes `format_value_for_trace` quotes strings. That function was not in the review material, so I could not confirm it. If it quotes differently, the test fails for the wrong reason.
- **Block anchoring:** the three `strstr` checks are independent. They do not show that `number` and `text` came from the same `traced_values` call block. This is only a minor weakness, since `"input"` cannot collide. Anchoring would be better: find the `FUNCTION_CALL traced_values:` offset and search from there.
- **Type label:** it asserts `type: "string"` for the literal `"kept"`. If the interpreter materializes literals or fresh arguments as `VAL_BSTRING`, which your fresh-string work touches, the label would be `bstring` and the test fails. Check how literal arguments are tagged at call time.

### 5. Coverage is thin
- **Call path:** the driver function is the right trick. The inner call goes through `eval_evaluated_call`, while `call_function` may bypass it. But I cannot see that this path is exercised, and the test was never run locally.
- **Zero-parameter path:** the `func->params == NULL` branch, where `param_names` stays `NULL`, is untested. A zero-argument callee such as `traced_empty` from the driver, asserting `FUNCTION_CALL traced_empty:`, would cover it cheaply.
- **Redundant shadow run:** the first `run_ctx_init`, `run_shadow_tests` and free sequence adds a full init and teardown. It is fine if `run_ctx_init` requires shadows to have run, but a short comment would say so.

### 6. Possible pre-existing out-of-bounds read, outside this diff
- The tracer uses `param_names && i < arg_count`, which is a tautology against the loop bound. The intended check was almost certainly `param_count`.
- Whether it can read out of bounds depends on whether arity is validated before `eval.c:5364`, and on the allocation size, which this diff does not show.
- If it is real, it needs its own issue and roadmap checkbox under your session-completion rule. If arity is always validated first, record that in the issue instead.

### 7. Smaller points
- **Maintainability:** add a one-line comment at the guard saying the block is trace-only and must stay in sync with the `tracing.h` stubs. Other trace-only setup (scope strings, definition traces) may exist at other call sites, and the same audit could find more.
- **Trigger lists:** the hard-coded branch allowlists grow with every work branch and gate only pushes, not PRs. That is acceptable for this evidence run, but it will need cleanup.
- **Claim wording:** the roadmap text is honest about not inferring a speedup. Keep the post-fix wording to "allocation work removed from the compiled-out configuration, verified by audit". Do not claim the deadline is fixed.

## Suggested acceptance additions
1. Rerun the machine audit on the `53f` GCC build and retain it.
2. Run a baseline-source leg of the tracing target, then the changed leg.
3. Anchor the value assertions and add the zero-parameter case.
4. Verify the `Makefile.gnu` define and object sharing for the tracing target.
5. Open an issue and checkbox for the `arg_count`/`param_count` bounds question if arity validation does not rule it out.

I retain this actual source-only review and its limits. I add zero-argument tracing, anchor integer/string values with newlines, and search parameter names from the actual traced_values block. Source confirms STRING literals use create_string/VAL_STRING and the tracer quotes them. Make's dedicated eval_trace_metadata_test.o and tracing_enabled_test.o both compile with NANO_INTERPRETER; ordinary eval.o is excluded from that fixture's link. There is no shared-object flag race with test-eval. I preserve the enabled preprocessed trace block exactly and add post-fix hosted-image audit to acceptance; no disabled-binary or elapsed claim is accepted yet. The new fixture is runtime-unqualified until CI. If it fails, I retain that failure and diagnose the unchanged enabled code/fixture rather than attribute it to the disabled block. I verify the computed call path uses the C API arity guard and retain no general malformed-AST safety claim from this repair; no new arity defect is demonstrated here.
