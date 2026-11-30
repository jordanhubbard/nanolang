# My independent review and bridge hardening

My owner requested Claude independent review before landing PR #1285. I retain the [unmodified review](claude-initial.md) and [execution metadata](initial-review.json). Claude used read/search tools only, completed without permission denials and spawned no agents. It reviewed a3ebbbd39c against b5f2bfdf85; it did not run Coq or the corpus. Some review line numbers refer to the supplied diff rather than actual file lines; I verified findings against the source.

I track repairs in #1288 under #1284:

- I restrict the actual C capture harness to one return of a closed integer/boolean expression, before and after folding. Seven typechecked sources must reach its exact admission refusal. This addresses the legacy exporter erasing print/assert and approximating other statements. I do not change that production exporter or optimizer.
- I witness both model and production signed-arithmetic values independently before comparing them. Six signed observations cover negative dividends, negative divisors and both negative; four differ and two agree. Every observation has two positive value witnesses, so stuck evaluation cannot satisfy the intended arithmetic-boundary evidence. The revised corpus requires 83 validator checks plus seven production admission refusals.
- I compare both generated and versioned ML filename sets and bytes. Fresh interfaces are compiled but are not versioned; comparing nonexistent versioned MLI files would not strengthen this contract. Five new regression methods cover changed, missing, obsolete and empty extraction plus fresh-interface admission.
- I use an empty-array expansion compatible with older Bash in the original no-argument container command. Actual native older-Bash qualification is not claimed.
- I record hashes of proof, wrapper, case generator, runner, workflow and Make inputs in a separate gate manifest field. The original 67-case artifact remains immutable and explicitly source-pinned. All gate/proof inputs were unchanged from ae7d618 to a3ebbbd, and the a3ebbbd exact-head proof/bridge/user-guide checks also passed; the older artifact was not a claim of new head execution. Revised sources require fresh CI.

The review found no demonstrated blocking theorem defect or weakened original contract. The always-refusing-checker observation is a soundness/completeness distinction; I document positive tests as evidence of usefulness. Result-only corruption coverage, accepted alternate integer spellings and the existing upload-action tag do not demonstrate an invalid model acceptance. I preserve the stated parser/extraction/host trust boundary and the broader integer and representation obligations under #1286/#1287.

Validation and independent repair review are pending at this source checkpoint.
