# Review of the parameter-journal census

This is read-only. I read `census-readback.json` and the instrumented `eval.c` (lines 5355-5391 and 5726-5730, plus the counter definitions). I did not read `source-proof`, `build`, `link-inputs`, `terminal-guards`, `canonical-after` or `phase-readback`, so I cannot confirm those proofs.

## Counter correctness

**The instrumentation measures what it says, within a narrow scope.**
- **Site and delta.**
  - It wraps only the ordinary parameter binding (`eval_define_runtime_var`) for struct values. The class is chosen from the argument expression node and the origin bit.
  - `added` is the growth of `journal->count` across the unchanged copy call, with an `abort()` if the count ever falls.
  - The snapshot bit comes from `eval_expression_with_record_origin` per argument (`:5726-5730`). The existing string-origin test in the alias loop (`:5742-5746`) cannot see the new bit, because snapshot is never set for a string.
- **Classification is exclusive** and in a fixed order: async, borrowed, literal, call (snapshot or not), identifier, field access, other. That is why `other`, `borrowed` and `async-fallback` read 0.
- **What it undercounts or omits.**
  - The vector count is a slot count, not a constructor-event count. `journal_new_handle` reuses a retired slot when the same address is reallocated, so a copy can add 0 entries. Literal-argument and nested-literal retirement make that possible.
  - Paths not instrumented: first-class and public `call_function_at` bindings, builtin callbacks, and the coroutine trampoline.
  - Other copy sites are not counted: let-binding copies, return copies, and constructors.
  - An entry is not a unit of cost, since records differ in string and callable resources. I note it only as a caution on using these fractions.
- **Denominator.** For cleanup, the final vector count is the right denominator, because the retire loop iterates the vector. For evaluation cost it is not.

## What the numbers show

- **Snapshot-call arguments:** 3,525 added entries is 0.229% of the 1,537,492 final entries, matching the reported fraction.
- **Counted parameter copies overall:** 599,382 entries, about 39.0% of the final vector. Almost all of it, 590,980 entries (38.4%), is identifier arguments (587,760 copies, so a typical copy adds about one record). Field access adds 3,034, other calls 1,838, and literals 5.
- **The other 61% is unattributed**: constructors, let and return copies, and so on.

## Is setting aside fresh-argument adoption justified?

Yes, as a deadline repair. Its entry share is about 0.23% of the vector. As a rough arithmetic scale only, not a timing bound: the observed journal retire was 2.78 s over 1,537,492 entries, so those 3,525 entries would have to cost about 16 times an average entry to account for 0.1 s. This census gives no reason to expect that. The effect on the evaluation phase is unmeasured, and I would not claim more than "small by this weighting". It could remain a hygiene change but should not be pursued as the main repair.

## What this census does not license

- **The dominant class is the one you excluded.** Identifier-argument copies are about 98.6% of the counted parameter-copy entries. Removing them would require the callee to hold the caller's record, which is exactly the identifier aliasing, borrow or COW change you ruled out. The census shows only where copy volume lies. It does not show those copies are redundant, and I do not endorse acting on it.
- **No timing attribution.** The counters perturb the run slightly, so none of this is a paired or causal timing claim.

## The pending fixture-limit decision

That is yours. The only thing I can offer is that this census leaves no sanctioned narrow fix that would close the gap, and that the existing 10 s limit stays mandatory until your explicit reply, as you say. I make no recommendation to loosen it.
