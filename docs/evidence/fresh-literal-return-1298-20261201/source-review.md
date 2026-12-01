Actual Claude static review, session `b1dccb61-6f55-44e9-b98e-2f02d84d7616`. I distinguish this review from executed tests.

# Review of the candidate diff, controls and stage runner

**Diff: it obeys the narrow rule, and I found no blocker in it. Controls: they are adequate for no-regression only, with gaps in aliasing, C-escape depth and collection pressure. I recommend bounded acceptance, with the conditions at the end.**

I did not byte-compare the files or the baseline build. I compared by reading, line counts and grep only. `candidate-eval.c` is 7820 lines against 7814 for `original-eval.c`, which matches the six added lines. The patch lines appear at the same line numbers (5371, 5379, 5409) in both `candidate-eval.c` and the lane's `normal/source/src/eval.c`.

## Diff conformity (`candidate.diff`)

Each element of the rule is present:
- **Declaration and assignment:** the flag is declared once before the loop (`:7`) and assigned only inside the top-level `AST_RETURN` branch (`:14-18`), which then breaks.
- **Guard order:** the value-node type is `AST_STRUCT_LITERAL`, the result is `VAL_STRUCT` with a non-null record, none of the return/break/continue flags is set, and `eval_has_tracked_record` is true.
- **Copy block:** only the `VAL_STRUCT` copy branch gains `&& !fresh_literal_record` (`:27`).
- **Strings:** the string branch is untouched.
- **Return flags:** the later `is_return`/`return_target` recomputation is unchanged.
- **Cleanup loop:** nothing changes in the cleanup loop, `call_function_at`, the public API or `env.c`.

The guard is evaluated after `eval_expression` has restored `g_value_owner` to `env`. That is the same owner the constructor registered under (`eval.c:5337`, `279`). The skipped `env_journal_record` and `env_carrier_track` (`eval.c:5421-5422`) only registered a copy. The original is already registered and held, as in my earlier analysis. Everything outside the fast path keeps the old copy:
- identifiers
- call returns
- returns nested in an `if`
- unions
- anything with a control flag set

## Provenance in `source-base.json` and `run-stage.py`

- `run-stage.py:7-18` checks every non-`docs/` tracked file against faeddf blob ids and the single changed file against the sha256 `604ef187…`. It re-checks after each stage (`:57`).
- Nothing ties `candidate-eval.c` or `candidate.diff` to that sha. Compare `sha256(candidate-eval.c)` with `604ef187…` yourself.
- Untracked extra files in `source/` would not be detected, since only listed tracked files are hashed.
- `run()` refuses to repeat a command label (`:22`). That is good against cherry-picking.

## Control assessment (`control.c`, `control.mk`)

**Build symmetry.**
- The baseline compile line in `control.mk:5` copies the `Makefile.gnu:1910` rule. The only difference is that `$(DEPFLAGS)` is dropped, which only affects dependency files.
- Both binaries use the same `FRESH_COMMON` set, so they differ only in `eval.o`.
- I could not check whether the baseline's quoted includes resolve from outside `src/`. The build will show that.

**What the controls do cover:**
- **Eligible literal return:** `leaf` is a top-level literal return.
- **Negative paths that must keep the copy:** bound identifier (`bound`), call return (`forwarded`) and a return nested in an `if` (`branch`).
- **Callables:** a callable field is invoked after return.
- **Array aliasing:** the array in `nested` stays aliased. `array_set` on the caller's array is visible through `box.items`. That is the one real alias probe.
- **Parameter cleanup:** string parameters are freed after the call, and results are read afterwards.
- **C escape through the changed path:** `escape` calls `call_function`, which runs `(leaf ...)`, the changed path. It then checks:
  - `!env_journal_owns` after export
  - callable name and signature after `run_ctx_free`
  - balanced metadata allocated/released
  - gc object count and usage back to baseline
- **Carrier accounting:** at teardown, `live == 0` and `registered == destroyed + transferred`.
- **Both modes:** it runs in default and carrier mode.

**Gaps, in order of importance:**
1. **No engagement or difference evidence.** Nothing shows the fast path fired. If the guard were silently false, baseline and candidate would pass identically. Add numeric observations from both builds:
   - `env_journal_reclaimed_values()` deltas in default mode
   - `env_carrier_stats` `registered` and `destroyed` in carrier mode
   - the metadata allocation count
   
   For N eligible calls, the candidate should show one fewer entry per call.
2. **Collection is not forced where it matters.**
   - Collection only runs when `auto_collect` decides to, which is `depth <= 2` or 16–64 new objects (`carrier_runtime.c:402-405`). With one pass of tiny shadows, a collection while a fresh result is in flight is not guaranteed.
   - Add 100+ iterations through a nano caller, as in `test_eval_carrier_active_roots.c:25-30`.
   - Add an in-flight case such as `(pair (leaf s) (busy_loop))`, where the first fresh result must survive allocations in the second argument.
   - Add explicit `env_carrier_collect` after calls.
3. **The record alias check is weak.** `let a = (leaf …)` copies or adopts at the binding, so `set a.text` and `b.text == "second"` pass even if two results shared a record. Add a host-level probe. Call `escape` twice and check that the record pointers and the string and callable pointers differ, then release one and read the other.
4. **C escape covers only a flat `Leaf`.** The nested case (`Box` with `child` and the shared array) is never escaped. Add an `fn esc_box() -> Box { return (nested "x" arr) }` path and check:
   - child ownership transfer
   - array identity
   - recursive release
5. **`release_record` accepts raw and gc strings.** It can't tell if the representation changed. Print `gc_is_managed(text)` for both builds. In the eval_call path, strings in returned records change from raw `strdup` to gc-managed. That is consistent with the public path (`test_eval_value_journal.c:96`) and with the cleanup code (`record_carrier_cleanup.inc:11-12`). A C host that `free()`s field strings would notice.
6. **`!env_journal_owns` is vacuous in carrier mode.** The journal is bypassed there (`value_journal.inc:246`). Carrier correctness rests on the retired-stats assertion only.
7. **Missing literal shapes:** spread, nested callables, and a lexical `return` inside a field expression are not covered. Spread is eligible; the other two should keep the copy.
8. **`candidate.diff` hunk offsets** (`-5368,12 +5368,18`) are consistent with the line counts.

## Interpreting the original gate

- The `emitter` stage runs only `bin/nanoc_c tests/selfhost_shadow_emitter.nano -o emitter-program` under a 300 s cap (`run-stage.py:52`).
- It records `shadow_seconds: 10` but never runs the emitter shadow phase itself.
- A pass therefore shows only that the candidate-built C seed compiled the emitter program. It does not satisfy the 10 s shadow deadline.
- Every artifact carries `qualification: false` and `private: true`. Keep that framing.

## Bounded acceptance

I would accept the diff for running the original gate, with these conditions:
1. The control reports baseline and candidate counts side by side, so a no-op patch is visible.
2. The control gains gaps 2–4, or the results are stated as covering only the scenarios listed above.
3. The sha of `candidate-eval.c` is confirmed against `604ef187…`.
4. A passing component or emitter-setup run is described as private evidence only. It says nothing about the 10 s shadow deadline, which the setup stage does not exercise. Once the real emitter run happens, compare it against a baseline run under the same load, and don't attribute a 10 s miss to the diff without that comparison.
5. A control failure or timeout in either build blocks interpretation. The runner already treats nonzero exits and timeouts as failures (`run-stage.py:32`).
