Actual Claude static review, session `b1dccb61-6f55-44e9-b98e-2f02d84d7616`. I distinguish this review from executed tests.

# Assessment: V4 controls, scopes and the emitter-setup question

**The corrections are sound and V4 has now run.** The candidate diff passes both control lanes, and the numbers show the fast path engaged. I would allow one original untraced 10/300 emitter setup as private evidence, with the conditions at the end. This is read-only, based on the files you listed plus `run-stage.py`, `state.json`, `readback.json` and the original-test outputs.

## V4 results

| | baseline | candidate |
|---|---|---|
| exit / stderr | 0 / empty | 0 / empty |
| default lane: `metadata` | 563 | 424 |
| default lane: `journal_reclaimed` | 421 | 281 |
| default lane: `remaining_gc_objects` / bytes | 414 / 20254 | 414 / 20254 |
| default lane: `escaped_string_managed` | false | true |
| carrier lane: `registered` / `destroyed` / `transferred` | 424 / 422 / 2 | 284 / 282 / 2 |
| carrier lane: `remaining_gc_objects` | 0 | 0 |
| carrier lane: `metadata` | 563 | 424 |

I counted the eligible top-level literal returns from the fixture source after seeing these numbers, and the count matches.
- **Journal and carrier entries.** There are 139 `leaf` calls plus one `Box` literal in `nested`, so 140 eligible returns. The 140 fewer journal reclaims and 140 fewer carrier registrations match.
- **`leaf` calls (139).** They come from `leaf` (2), `bound` (1), `forwarded` (1), `nested` (1), `pressure` (2), `join` (1 + 128), `escape` (1) and the two host `escape` calls (2).
- **Callable metadata.** The `Box` copy would not have duplicated a callable, so only the 139 `leaf` calls drop one. That matches `metadata` falling by 139.
- **`branch`.** Its literal is nested in an `if`, so it correctly stays on the copy path.
- **`escaped_string_managed`.** It flips false to true, which is the representation change I predicted for returns that go through an inner call.

## Is the hook correction legitimate?

Yes.
- `control.mk:5` compiles the same `src/eval/carrier_values.c` with the existing `eval_frame_metadata.h` hook. The 20 frees at `carrier_values.c:342` were previously unobserved because the ordinary object was linked. That is what produced 563 versus 543.
- Both controls link that one object (`control.mk:2`), so the observation is symmetric.
- V4 baseline balances at 563 and 563. No numeric assertion was removed, and the product C seed is untouched.
- I have not read `tests/support/eval_frame_metadata.h`.

## The carrier-lane scope

The `#1213` pin is confirmed by the gdb trace.
- The `OBSERVED_FIELD_STORE` line shows record `0xaaaaab503890`, field 0, string `"changed"` at `0xaaaaab513a18`.
- Two `gc_release(0xaaaaab513a18)` calls then come from `retire_strings` via frame exit.
- The final abort is `destroy_value(object=0xaaaaab503890)` freeing that same pointer.
- The candidate's V2 observation also exited -6 after lane 0. I have not read its stderr, but it is consistent with the bug being independent of the diff.

The two blanked stores (`control.c:42-45`) are an exact-match `strstr` with `ASSERT(p)` that overwrites the text with spaces. That is a tight, honest scope. Keep a note to restore them once `#1213` is fixed. Until then the carrier lane makes no mutation claim.

## What the controls do cover now

- **Carrier collection.** The `pressure 128` loops and `join (leaf "inflight") (pressure 128)` hold a fresh in-place result while another argument allocates heavily. The candidate lane completes and leaves 0 gc survivors, so a root held only by the frame stack survived collection. `env_carrier_collect` runs after the escapes.
- **C escape.** Two distinct escaped roots are released one at a time, then the other is read. The callable metadata balances and `transferred` stays at 2.
- **Aliases.** The host-level distinct record, text, name and signature pointers, plus release-one/read-other, are the real alias probes.

## Remaining gaps, to state plainly

- **No nested C escape.** The `Box` with an in-place child is only exercised internally (via `nested`, with `journal_reclaimed` dropping by 140 including it). Export of a nested fresh graph to C is not tested.
- **The zero-GC assertion is vacuous.** `control.c:65-66` runs after `gc_shutdown()`, which resets the stats. The meaningful signals are the pre-shutdown survivor counts. The carrier lane's are 0 and identical. The default lane's 414/20254 are identical in both builds and not explained by this diff.
- **No sanitizer.** Without ASan or valgrind, a use-after-free read could still return "escaped". String refcounts are not asserted either.
- **`!env_journal_owns` is vacuous in carrier mode**, since the journal is bypassed there.
- **`state.json` evidence hygiene.** `failed_phase` still says `fresh-control-baseline-v3` although V4 later passed, so the final record should explain the v3 failure.

## Original cohort evidence

- **Passes.** Parser (exit 0), spread (exit 0, `spread-repeat` ran 128 iterations), storage (exit 0) and the 13-target set all passed.
- **The one rerun was legitimate.** The first 13-target run failed with `/usr/bin/ld: final link failed: No space left on device` at `original-interpreter-ownership/stderr:63-69`. The rerun after space recovery passed with a new label. The `Shadow test 'main' FAILED` line appears in both runs, one exit 2 and one exit 0, so it is expected output and not a failure.
- **`bin/nanoc_c` is unchanged.** `readback.json` and `cseed-image.json` record the same sha256 `b8b23836…`, and `source_guards_equal` is true.
- **Limited discrimination.** The original `test_eval` record cases I read return bound identifiers (`return spread`, `return local`), so they do not exercise the fast path. Passing them shows no regression, not engagement. The engagement evidence comes from the V4 deltas.

## Corrected earlier wording

The emitter setup runs the original full dependency shadows with the default 10 s timeout before it publishes the emitter. It does not run the 12 methods of the Python native-emitter suite. A setup pass is therefore evidence about the 10 s shadow cap and the 300 s command cap, and nothing about those 12 methods.

## Allowing one emitter-setup run

I would allow it, as one private candidate sample, with these conditions:
- **Pre-register the outcome rule.** A failure or timeout stands. Do not repeat the label until it goes green.
- **Re-check the C seed hash.** `run-stage.py:78` does not verify the `bin/nanoc_c` sha before running. Confirm it equals `b8b23836…` immediately before, or record it right after.
- **Raise the free-space margin.** The existing checks (`>192MB`, then `>96MB` per command) did not prevent the earlier ENOSPC. A false failure on disk space would waste the single run.
- **Claim only the absolute outcome.** Without a same-condition original-seed measurement, one candidate run says whether it completed within 10/300 here, not that the diff caused any improvement.
- **File the evidence.** Add the gdb trace and `control-v2-field-store-repro.c` path to `#1213` as an evidence comment, per the repo's ledger rules.

Nothing here closes `#1213`, `#1298`, or any SAN, platform or release gate, as you said.
