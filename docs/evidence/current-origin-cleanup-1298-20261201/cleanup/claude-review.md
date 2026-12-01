# Review: origin-clear phase observation and the per-argument constructor-origin hypothesis

This is read-only. I read `phase-readback.json`, `source-proof.json`, `terminal-guards.json`, `result.json`, `build.json`, the derived `env.c` clone bodies (lines 1020-1097), and the current `eval.c` and `env.c` call and binding paths in the worktree. I did not run anything, and I did not read the `main.c` derivation or the link-input file.

## Observer and conclusions

**The observer is sound, and the stated numbers are arithmetically consistent.**
- **The clone really is the cleanup.** `origin_observe_clear` runs the original order: symbol-index invalidate, array reclaim, symbol/binding release, then the journal clear (`env.c:1080-1097`). The proof file says the bodies equal the originals once phase calls and renames are removed, and the terminal guards say link inputs and derived source bytes did not change. Phase calls are fixed names with at most 20 stderr writes. The journal include itself is unchanged.
- **Numbers check out from the event times.**
  - Reporting at 8.126532 s.
  - Cleanup from `cleanup-start` to `cleanup-end` is 2.950 s, about 26.6% of the 11.0765 s dispatch.
  - Array cleanup 0.0786 s, bindings 0.00269 s.
  - Journal 2.8687 s in total: retire 2.7828 s (94.3% of cleanup, about 1.81 µs per entry), chunks 0.0516 s, table free 0.0343 s.
  - The phases account for the full cleanup interval.
- **The 10 s deadline is on a different clock than these phases.** The reap is 11.5667 s, 0.4902 s after `flush-end`. That gap is uninstrumented. It plausibly includes process teardown and the parent's 10 ms polling, but I cannot attribute it. `main.c` counts a late reap as a timeout (`main.c:638-641`), so that interval matters to the cap.
- **What it does not show.** The run used an empty private cache, so it is not paired with the warm 5.69 s sample or the hosted Darwin run (reporting at 16.39 s). Because Darwin already exceeds 10 s before cleanup begins, cleanup reduction alone could not satisfy Darwin. Any repair there must also cut the evaluation phase. The breakdown inside the 2.78 s retire (frees versus `gc_release`) is not observed here. Original 10 s still fails, and I see no paired claim in these files.

## The hypothesis in current source

**Parameter copying is real, and for a fresh call-result argument it is redundant in default (journal) mode, with one important caveat on what it saves.**

- **Call path.**
  - Arguments are evaluated with no origin proof (`eval.c:5700-5709`).
  - In the ordinary user-function path, `eval_evaluated_call` binds each parameter in a loop (`eval.c:5346-5365`).
  - Non-string, non-callable values go through `eval_define_runtime_var`, then `env_define_runtime_var`, then `env_define_var_impl`. For a non-borrow struct without adoption it executes `env_create_owned_struct` (`env.c:1466-1472`). That deep-copies every nested record, string and callable, and registers one journal entry per record.
  - The argument's own root is left journal-owned until environment teardown.
- **Literal arguments already have a copy-then-retire path.** `discard_copied_binding_literal` retires the original literal root immediately after the copy (`eval.c:5362-5364`, helper near `:5746`). So a literal argument ends with one persistent entry. A fresh call-result argument ends with two (the argument root plus the parameter copy), because nothing retires the root. That asymmetry is where the redundancy is.
- **Why adoption is a real work saving, not a reordering.** Adopting the root removes the copy's construction and its eventual retire. By contrast, copy-then-retire-early would only move retire work earlier. I do not endorse an eager-retire variant: it saves nothing in total, and it is unsafe when the callee returns the parameter, because the shallow return copy shares nested records with the parameter record.

## Hazards and what is conservative

- Only the ordinary synchronous user-function path is a candidate. Async callees bind in the coroutine from borrowed argument copies, `func_expr` and public `call_function` go through `call_function_at`'s own binding loop (`eval.c:7650-7660`), and extern calls bind nothing. All stay copying.
- Borrowed parameters (`&T`, `&mut T`) already keep caller identity (`env.c:1466-1467`), so they are out of scope.
- The origin proof must be per argument: a stack array sized by `arg_count`, like the existing `origins` array (`eval.c:5693-5695`), reset on each evaluation.
- Between producing the root and binding, later arguments can run effects and allocate. In default mode the root is journal-owned; in carrier mode the frame holds it. A propagated return from a later argument leaves the root journal-owned, as today.
- The callee may store the parameter (`List_T_push` stores the binding's own record pointer and exports custody) or return it (a shallow copy sharing nested children). Adoption keeps the same ownership model as a copied parameter, as with let-adoption.

## A stronger or alternative narrow option: no, two are blocked by original tests

- **Literal-argument adoption** has the proof already (`evaluated_record_is_fresh`), but original `test_eval_value_journal.c:244-251` pins the immediate-retirement counts for `(consume Holder{…})` (3 immediate, 5 after close). Adopting literal arguments would change that original assertion, so it is not available.
- **A single-block record layout** (record, field array and names in one allocation) would cut frees per entry. Original helpers such as `release_result` in `test_eval_result_lifetime.c:55-58` free `r->field_values` and `r` separately, so the layout is pinned.
- **Identifier, field-access and global arguments** share the caller's record pointer, so eliding their copies is borrow- or COW-like. You excluded that.
- So call-result adoption is the narrowest option left, but its payoff is unknown.

## Before implementing: bound the payoff with aggregate counters

You do not have a census of how the 1,537,492 entries split. I would add only per-site aggregates at the parameter-binding site, not per-constructor logging: count struct arguments by class (literal, snapshot call, non-snapshot call, identifier, field access, other) and the journal-count delta their copies create. If snapshot-call arguments account for a small share of entries, the hypothesis cannot matter. This also confirms whether identifier-argument copies dominate, which would point at a borrow-style change you have ruled out.

## Minimum discriminating controls (before any implementation)

- **Counts.** `(consume (make))` where `make` returns a literal: journal entries and callable-metadata acquisitions fall by one root plus its children. All of these must show no change: identifier, global, field-access, conditional, module-qualified, non-snapshot call, first-class (`((choose) (make))`) and async arguments. A borrowed parameter keeps identity.
- **Aliasing.** The callee stores the parameter via `List_T_push` and the host reads it after close with `ref_count == 1`. The callee returns the parameter and the caller's later results stay independent. Two calls produce distinct roots.
- **Ordering and failure.** Two effectful arguments evaluate in the same order. An effect handler unwinding during the second argument leaves no leak under LSan. A propagated return from an argument releases cleanly. An arity or lookup failure leaves no leak.
- **Pressure.** In carrier mode, the first argument's root survives 128 allocations in the second argument's evaluation.
- **Existing pins.** The original count-sensitive suites must be run as a pre-check (`test_eval_value_journal` immediate retirement, `test_eval_result_lifetime`, cross-environment, record-binding, carrier active roots). I did not check which of them have shapes where a fresh call result is passed as an argument.
- **Both lanes, normal and strict sanitizers.**

None of this is a demonstrated performance cause; it is a hypothesis the counters can bound.
