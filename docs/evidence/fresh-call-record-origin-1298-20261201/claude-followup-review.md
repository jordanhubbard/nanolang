# Review of the record-call-origin tests, Makefile target and workflow step

This is read-only. I read `tests/test_eval_record_call_origins.c`, `src/eval/evaluated_binding.h`, the Makefile target (`Makefile.gnu:1896-1901`), the `parser-ownership.yml` additions and the normal-profile baseline and candidate stdout. I did not run anything and I did not read the SAN outputs. **I found no correctness blocker to the draft push.** The weaker spots are in how well the negative controls fail, not in the source.

## Observed numbers match the claims

Normal-profile stdout shows baseline and candidate agree on `shallow-local`, `conditional-return` and the survivor counts. They differ only where adoption is intended:
- `forward-through-binding` goes from 5 to 4 callable-metadata copies.
- `forward-chain-pressure` goes from 260 to 259.
- Default-lane pre-shutdown survivors are identical in both builds (7, 10, 7 and 399 objects), and carrier lanes leave 0 objects and 0 bytes. So adoption removes copies without changing survivors.

## Source scope

- **Private helper.** The helper now lives only in `src/eval/evaluated_binding.h`, included by `env.c` and `eval.c`; `nanolang.h` is unchanged. The function still has external linkage in `env.o`, so it is private by header only. I did not check whether any symbol-inventory test enumerates object symbols.
- **Module-qualified calls.** They stay on the copy path today, because the flag is passed only from `AST_CALL` and the gate requires `AST_CALL`. That is safe and conservative; nothing requires it to change.

## What the tests establish

- **Source cases (`:36-53`).** The four source shapes each run in both lanes. They check the escaped nested record's text, the `ref_count == 1`, the callable name and signature, and balanced metadata after release. The carrier lane also checks zero GC objects and `registered == destroyed + transferred`.
- **C guards (`:74-88`).**
  - A registered-less caller root with the proof flag true is still copied, and the copy is independent.
  - An owned root without the proof stays a copy.
  - A `TYPE_BORROW_MUT` binding keeps the caller's identity.
  - Cleanup ends at zero GC objects.
- **Workflow checks (`:197-201`).** The verify step pins the origin-case order (four cases, two lanes), `metadata == [4,4,4,259]*2` and both C-guard completion lines. So the count discrimination exists in CI.

## Weaknesses worth fixing before relying on these as negative controls

1. **The counts are pinned only in the workflow reader, not in the test.** A local `make test-eval-record-call-origins` passes on both baseline and candidate sources. If shallow or conditional results were wrongly adopted but stayed memory-safe, only the workflow assertion would notice. Asserting the expected per-case `metadata` inside the test would make the control self-contained. That adds an assertion; it does not weaken any.
2. **The C guards lack the positive and some negative cases.**
   - Missing: a registered root with proof true, `AST_CALL` and a runtime binding, which should adopt (`binding record == root`).
   - Missing: the same call with a non-`AST_CALL` expression, `runtime_binding == false`, and a value with `is_return`, `is_break` or `is_continue` set. Each should copy.
   - These are the gate's remaining conditions (`env.c:26-41`).
3. **The pressure case does not stress call-result adoption.** The 128-iteration loop in `pressure` binds a struct literal, not a call result (`:46`). Add a variant `let value = (leaf …)` in the loop so adoption under carrier collection is exercised.
4. **Cases I listed earlier that are still absent:**
   - an effect-handler early return across a snapshot call;
   - an `async` callee;
   - a conditional-expression or first-class-call binding, and a global `let` or `set`;
   - mutation after adoption with two calls producing distinct roots;
   - a literal sharing a caller array, to check the array is freed exactly once;
   - an adopted binding escaped through `List_T_push` and read after close.

## Workflow step

- **Two targets in one `-j2` make run (`:168`).** The two tests may run concurrently. Their output lines go through one `tee`, but each row is a small single write (the origin test is unbuffered, the other flushes at exit), and the readers filter by prefix (`{"carrier":` versus `{"origin_case":`). The earlier reader checks remain valid: the fresh-record row order, the single compile line for the carrier object, and the link-line tokens.
- **Image and artifact list.** `obj/test_eval_record_call_origins` is added to the image loop with the same sanitizer marker assertion, and to the upload paths.
- **Build.** The target defines `NANO_TEST_RECORD_ORIGIN_API` on the compile-and-link line. Header changes trigger rebuilds through the dependency files. Only the guards depend on the define; the source cases run either way.

No timing acceptance is claimed, and nothing here changes the original 10/300 limits.
