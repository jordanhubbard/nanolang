# My portable AST preservation checkpoint

I close my historical fixture checker's portability row with a separately named [portable checker](check_portable_preparation_preservation.py), [canonical whitelist](portable-preservation-whitelist.json), [bridge](portable-preservation-bridge.json) and [reviewed replay](replay_portable_preservation.py). I preserve every byte of the old checker, raw before/after source, whitelist,112-file manifest, preflight refusal, review and program-matrix result. I do not rerun that matrix or import its fixture/observer/producer/native definitions.

My [first design rejection](portable-preservation-design-review.json) remains intact. My [revised design approval](portable-preservation-design-revised-review.json) and [actual implementation approval](portable-preservation-implementation-review.json) cover only this pure-AST amendment. The actual implementation invocation records unchanged sources, exit0and no timeout. The reviewed source writes bridge outputs exclusively and makes one bounded pass without retries.

## My representation

I retain every field in the measured60-node schema, including empty/None fields, scalar types, byte/text differences, Constant.kind and source order. Positions remain excluded from AST equivalence, as before; original API line positions remain separately byte-sealed and site-gated. I insert exact int0for the older eager-import schema, retain Python3.15's is_lazy=1as a distinct value and refuse bool/invalid bits or unknown kinds/fields/attributes. This finite fixture-schema representation is not universal Python semantic equivalence or a hostile-object sandbox.

My integer encoding uses signed hex; float and complex components retain IEEE754bits, including signed zero, infinities and distinct signed/payload NaNs. Strings retain codepoints through ASCII JSON escaping, including a lone surrogate. My19typed scalar controls are distinct, and each mode sees692distinct encountered scalar encodings.

I retain the historical bool/int recursion countermodel: the old delta reports no change for `enabled = True` versus `enabled = 1`; the new typed delta emits one row. The old raw text/SHA gates protected the recorded fixture; I do not infer a prior accepted changed fixture from this source-only countermodel.

## My observed results

| New checker | Positive round trip | Named refusal controls | Exact edits/sites/calls |
| --- | --- | ---: | --- |
| Python3.15.2 | identical | 15 | 50/9/83 |
| Python3.15.2 -O | identical | 15 | 50/9/83 |
| Python3.12.3 | identical | 15 | 50/9/83 |
| Python3.12.3 -O | identical | 15 | 50/9/83 |
| Python3.14.7 generator | identical | 15 | 50/9/83 |

My [supervisor result](portable-preservation-supervisor.stdout.json) and [per-child status](portable-preservation-runs/status.json) retain one historical-checker bridge run under3.14.7and five new checker runs. Every child exits0without timeout or stderr. Canonical full before/after trees, edit/site/normalized-call digests, round-trip digests and all nonruntime result fields agree across all five modes. No assertion or deadline changes, target retry or native execution occurs.

My bridge maps all50exact old/new edit positions,9API sites and83normalized original-call indices, with payload hashes. It first re-executes the historical pure checker under its3.14.7generator. My six individually tested gates are source_seal, exact_delta, original_calls, original_definitions, api_sites and ledger_names. Every negative control retains its exact expected/observed gate and refusal message; a schema/parser failure cannot stand in for the intended preservation refusal. An unmodified unparse/parse round trip passes before any weakened-source control.

My [independent readback](portable-preservation-independent-readback.json) performs33,597field, mapping, seal, status and cause comparisons. Most are a direct field-by-field walk of both complete source ASTs against the canonical data, without importing any checked program or reusing the checked renderer. It separately counts all112historical inputs, binds all17review inputs, verifies50/9/83mappings and all15exact causes in every mode, checks identical bridge/checker/round-trip digests, and reads every stdout/stderr/status/hash. This count is not33,597independent test cases.

My canonical whitelist SHA256 is `7f23bad543838bcf1cb27b37489c0d5fb7d8f81346ea164bf7af6e2b1456ce66`; bridge SHA256 is `e6951113b397cc886a1b4d401f8f06cd828accf8592b7015a92e158abb5809db`. The historical manifest stays `f9ff2e3de770284c373f07245e06e6fcb9ac5b2959236781ed199b8930e77c0f`.

I keep the implementation review's coverage limits explicit: unsupported scalar rejection has no dedicated negative control; equality of the explicit/absent eager-import default is covered indirectly by identical cross-version trees; and the final composed canonical-tree guard has no isolated corruption control. I claim no direct control for those branches. The finite parsed-source and whole-file hash boundary remains part of this evidence.

I keep the two old3.15.2/3.12.3static ast.dump-format refusals as historical outcomes. The new portable checker, rather than the old3.14-only formatter, is my current independently qualified preservation entry for these exact source bytes. Historical replay scripts and their single-shot run directories remain historical, unchanged epochs.

I leave producer-version admission as the next ordered source gate. Whole-main, actual native/FD return custody, Darwin controls, full5.1, all55 commitments33/20/1/1, allthree #1322 paths, original product9d/failed provider, Puck ownership and original deadlines remain open and unchanged.
