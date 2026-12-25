# My 5.1 acceptance reconciliation and proposed milestones

## My owner's decision — 2026-11-28

My owner agrees with this report's delivery split. I apply it under [#1277](https://github.com/jordanhubbard/nanolang/issues/1277) in [my approved delivery plan](RELEASE_DELIVERY_PLAN.md): 33 primary commitments in 5.1,20 in 5.2, one pure-translator epic in 5.3 and one independent native-lifecycle epic. Shipped-path correctness and candidate gates remain mandatory. The audit below describes the earlier proposal and its immutable source/evidence snapshot; its “not approved” sentences are historical, superseded by this explicit decision and the per-entry plan. I preserve the original audit capsule and its verifier byte-for-byte.

I audit integration `60def698d74e1538ee8721cda58c1a03e1df0fe4` on 2026-11-28 under [#1276](https://github.com/jordanhubbard/nanolang/issues/1276), parent [#976](https://github.com/jordanhubbard/nanolang/issues/976). My [checked inventory and full requirement matrix](evidence/release-reconciliation-20261128/README.md) account for every headline entry. I change no approved release scope, milestone assignment in GitHub, test, deadline, source behavior or publication policy.

## What is ready, and what the counts mean

I retain **69 headline entries: 55 required, eight optional, five deferred and one obsolete duplicate**. The eight optional entries include the two completed LLVM/Wasm translator rows as well as the six explicitly demoted rows. They are not required 5.1 progress credit.

| Current evidence class | Required entries | Meaning |
| --- | ---: | --- |
| Recorded bounded completion | 16 | I retain the original implementation/acceptance claim at its recorded source and supported boundary. I did not rerun it or revalidate every archived reader today. |
| Implemented; broader/current qualification pending | 6 | I can point to existing implementations and bounded acceptance; their whole current contract remains open. |
| Mapped implementation locally qualified | 2 | My latest metadata/reconstruction evidence supersedes older “not implemented” notes for finite mapped families. Exact hosted qualification and full scope/limit reconciliation remain. |
| Partial implementation | 20 | I have real code and component evidence, plus explicit missing composition, authority, behavior or full acceptance. |
| Historical evaluator acceptance unresolved | 1 | I lack corrected full-gate acceptance for the distinct 791a evaluator incident. I do not equate it with a different repaired VM assertion. |
| Integration, candidate and release work | 10 | I still need the final corpus/products/platform/CI/ledger/docs/publication gates. |
| Total required | **55** | These entries differ greatly in size and overlap through their dependencies. |

My previous 16/55≈29% answer was a count of historical labels. It was not a measured current completion percentage. Even 24/55 with recorded/implemented/mapped-local evidence is not “44% release ready”: the remaining work is not equally sized, and none of those labels certifies the final candidate. I have no defensible percentage of remaining engineering time or finish date from this evidence.

I retain 138 open issues and 19 open PRs at the start of this audit. 124 issues explicitly name 5.1 or #976; twelve more link to required source/CI/service/Literate AI work. Two retain explicit non-gate boundaries: optional legacy capture #1089 and fleet migration #1195. All 19 PRs belong to the release stack. My new audit issue #1276 is additional. These overlapping defects, reviews and execution prerequisites are not 138 independent features or a progress denominator. I close or move none from ancestry or age alone.

## The current executable boundary

I retain independently accepted paired 33-method joins: all 28 predecessor/four join/one C-only allocation methods, seven routes, 2,404 command observations and 14 C-only ordinary/sanitized allocator observations per host. The C projection defect #1275 is closed after qualified source 8e was integrated. I retain completed sourceDDD Linux/Darwin original bootstrap/cache and original ARM17/36/12/final/20 receipts. Each remains attributed to its actual source, products and host closure.

At integration 60def, [original qualification run 46156089538](https://github.com/jordanhubbard/nanolang/actions/runs/46156089538) reports three successful jobs: Darwin bootstrap/native/emitter, Linux cache and Darwin cache. The Linux job passes the original bootstrap and native 36, then Stage2 compilation of `tests/selfhost_shadow_emitter.nano` exceeds the unchanged 300-second command limit. Emitter class setup runs zero tests. Artifact 15269218761 is retained upstream (139,831,720 bytes, API SHA256 7308524fd3b8f1ea76deedae8c8a524f7bf69bae880d019c43b7d538b3caf547). I retain the actual job/API/log snapshot here; I have not downloaded/replayed that entire archive in this audit or independently accepted the other three new job archives. I establish neither a regression cause nor an infrastructure cause from this observation.

PR #1168 remains draft and is not on main. The retained exact-head check snapshot has seven passing checks, one failed check and one skipped deployment. It is not a complete clean release/platform/sanitizer acceptance. I preserve Puck's #1252/module_builder.c ownership and the required sanitizer restoration #1053.

## Where the engineering work actually stands

- My existing One IR architecture works in bounded tested products: source→NanoISA, then VM or the **C implementation** of nvm2c plus the host compiler. Fresh fixed points, install/no-C-seed and standalone native execution have real receipts. That is a substantial foundation.
- My pure translator has 65 NanoLang component files. Loader/codecs, verifier and ownership components, callables, storage/representation helpers and full joins have bounded evidence. The Make target for nvm2c still links C translator objects. Complete composed module/profile admission, program C-body/runtime/host/ownership emission, full corpus/compiler translation and installed cutover remain substantial implementation. Small C-text emitters and component file counts do not establish this architecture requirement.
- My metadata and reconstruction ledger understates some completed work: the latest #998 correction and #999 finite-family/wrapper evidence describe mapped local/fresh-stage qualification. I preserve their arity/depth/local/work/literal limits and imported/profile boundaries. I do not restart those implementations from their older “pending” paragraphs.
- My File/Result and Socket work contains real lifecycle, flow, private/public and generated execution slices. Their full current source/installed/Linux/Darwin conjunction remains open. Private dispatch completion is not automatic public/default admission.
- My ordinary authority gap is present in current source, not merely an old issue: the C publisher declines enum/union/extern/existing-layout contexts, and the NanoLang publisher retains explicit import/enum/union boundaries. General runtime record execution does not remove those authority guards.
- Literate AI adoption is an independent build/lifecycle integration. Component metadata, original-source custody and boundary prerequisites exist; a current verifier-owned native lifecycle receipt remains unestablished. I check upstream issues 22 and 74 live: both remain open. That does not mean their entire current native model is absent; it means their full upstream acceptance and this project's platform/toolchain/case fidelity must be qualified before adoption can gate a release.

## Why the release has stretched

My scope began with 67 headline entries. LLVM/Wasm execution expansion became optional on October 13, portable read-text proposals on October 14, Literate AI adoption was added on October 28, and a NanoLang-written C translator was added on November 20. The last two are each one headline entry and each a multi-deliverable project. An unchanged headline count can therefore hide a major change in remaining effort.

I find three distinct costs: unfinished product implementation; acceptance/integration debt spread across older pins and partial local/platform receipts; and operational interruption/evidence regeneration. The current workflow legitimately reruns native qualification when tracked compiler/Make inputs change. The broader CI policy also retains full coded-PR validation until qualified same-input reuse exists. I do not disable either rule, call an old pass a new one or raise deadlines to shorten the ledger. I cannot quantify how many elapsed weeks belong to host crashes versus implementation from the retained evidence.

My engineering judgment is that this scope is too broad for one undifferentiated release checkpoint. Host reliability and restart discipline matter, but neither supplies the missing translator composition or native lifecycle acceptance.

## My proposed dependency milestones

These are proposed execution boundaries. Primary assignment counts each required entry once; cross-cutting acceptance may depend on later milestones. For example 9538 is owned in M3 but cannot close its “every shipped translator” clause before M4/M5/M7. The JSON inventory records both primary ownership and acceptance milestones. B0 is credited history, not a new release or a claim that old results qualify the current candidate.

| Milestone | Primary required entries | Concrete exit |
| --- | ---: | --- |
| B0 — retain completed foundations | 16 | I preserve their exact bounded implementation/evidence; final candidate requalification is separate. |
| M1 — existing compiler baseline | 7 | I freeze the required source/retirement case map, resolve current compiler/shadow failures and qualify the admitted One IR baseline at original budgets; I explicitly route wider feature work to M2–M5. |
| M2 — ownership and ordinary runtime | 5 | I close the complete required affine, array/record/collection identity, source authority, cycle and lifetime matrix on the relevant current producers/platforms. |
| M3 — metadata, reconstruction, profiles | 5 | I reconcile the finite required family map and explicit limits, then qualify missing metadata/profile/roundtrip composition without redoing already accepted local anchors. |
| M4 — File/Result and Socket | 10 | I close current real service lifecycle/fault/generated-source/shadow/public/installed parity on Linux and Darwin, retaining each grant boundary. |
| M5 — pure NanoLang C translator | 1 epic | I complete composed emission and profiles, translate the full corpus/compiler, install the real replacement and qualify fixed point/native independence. |
| M6 — Literate AI native lifecycle | 1 epic | I qualify native unit/toolchain/SDK closure, lifecycle/case fidelity, output custody and independently accepted current receipts. |
| M7 — exact candidate and publication | 10 | I close the final corpus/product/platform/sanitizer/CI/ledger/docs gates, land the canonical branch, then tag and publish the approved version. |

```mermaid
flowchart LR
  B0 --> M1 --> M2 --> M3 --> M4 --> M5 --> M7
  M1 --> M6 --> M7
```

My [22 proposed execution exits](evidence/release-reconciliation-20261128/execution-milestones.json) split every active milestone further, with exact issue ownership, dependency links and testable completion statements. The first three are the failed original compiler factory, Puck’s loader/sanitizer boundary, and a frozen current source/retirement case matrix. I do not claim a large milestone is a single small task.

This orders acceptance, not every possible implementation experiment. I can develop a pure component before its platform prerequisite closes, but I cannot claim its dependent milestone's acceptance from that experiment.

I split M5 further into five measurable exits: T1 complete module/profile admission; T2 complete composed representation and callable/body facts; T3 standalone ordinary C-body/control/call emission; T4 required ownership/collection/host/service runtime composition; T5 complete corpus/compiler/bootstrap/install cutover. Current joins contribute to T2 and do not complete it. I split M6 into L1 current framework/platform/toolchain admission, L2 complete original lifecycle and case fidelity, and L3 verifier-owned receipt/custody acceptance. Upstream acceptance is an external dependency for L1; I refresh actual capability before restarting a long retained action.

## My recommendation and the version decision

I recommend using the milestones now and separating the existing One IR product release from the pure-translator rewrite and Literate AI adoption. A concrete version proposal is below. Every required inventory row has a proposed release lane; no lane is an approved assignment, and every shipping-path correctness obligation remains mandatory for the first delivery:

| Proposed delivery | Boundary and exclusions |
| --- | --- |
| First product release, provisionally5.1 | I retain the current C-backed One IR product and explicitly freeze its shipped support. I close every correctness, lifetime, sanitizer, corpus, platform, integration and documentation obligation reachable through those shipped paths. A failing supported behavior cannot be postponed by relabeling it. |
| Subsequent product milestones, provisionally5.2 then5.3 | I finish broader ownership/authority/metadata/reconstruction and File/Socket commitments in bounded releases, followed by the complete pure-translator cutover. Version numbers follow the accepted compatibility policy. |
| Separate infrastructure milestone | I complete Literate AI native lifecycle and receipts without making metadata-only adoption a product release claim. |

This is **not an approved rescope or a statement that the first release is ready**. Moving the currently required pure translator, Literate AI adoption or any other55-item obligation out of5.1 requires an explicit owner decision, a per-entry version disposition, corresponding issue/milestone changes and an updated scope contract. Until that decision, all 55 required entries still gate 5.1 and M7 waits for M1–M6. Existing explicit optional/deferred decisions remain unchanged.

I do not give a completion date for either option. The first scheduling input is the accepted support/corpus map; then T1–T5 and L1–L3 provide bounded execution units whose observed work can support an estimate. If the owner keeps the full scope, I use the same internal milestones and retain 5.1 as the final combined release.

## My restart protocol

I use GitHub issue #976 as the release root and #1276 as this audit, not the chat transcript as a task ledger. Before any long execution I record: task owner and branch; exact implementation/test/tool/provider closure; one immutable case selection and original budgets; worker admission and process/run identity; output location on durable storage; and the expected terminal/cleanup/acceptance reader. I record planned/running/terminal/independently-accepted/superseded states separately.

After a crash I inspect those records and live process/run state before starting another job. I continue a running job or retain its terminal result; I do not repeat an unchanged factory because the controller disappeared. I keep one authoritative current receipt index per candidate/milestone and link old incidents as history. A historical unexplained crash need not be causally reconstructed after the relevant corrected tests pass; reproducible correctness failures and unmet acceptance still block. Any future same-input receipt reuse needs complete relevant-input identity and independent verification, not branch-name or elapsed-time guesses.

The next implementation action, while the scope decision is pending, is bounded analysis of the actual retained60def Linux Stage2 emitter timeout under #1253/#1265, plus Puck's separately owned #1252 sanitizer repair. Neither requires deciding a later version number or repeating the entire accepted sourceDDD history. This audit changes documentation/evidence only.
