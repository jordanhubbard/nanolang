# My approved release delivery plan

My owner approved the split on 2026-11-28: “I agree with the suggestions.” I apply [audit #1276](RELEASE_5.1_RECONCILIATION.md) under [#1277](https://github.com/jordanhubbard/nanolang/issues/1277). [My machine-readable per-entry plan](RELEASE_DELIVERY_PLAN.json) is the current scope/disposition index; my old 69-entry audit remains immutable historical evidence.

| Delivery | Primary commitments | Tracking |
| --- | ---: | --- |
| **v5.1.0 — existing One IR product** | **33** | [Release #976](https://github.com/jordanhubbard/nanolang/issues/976), milestone 3 |
| **v5.2.0 — broader ownership, metadata/reconstruction and services** | **20** | [Program #1278](https://github.com/jordanhubbard/nanolang/issues/1278), milestone 4 |
| **v5.3.0 — pure NanoLang C-translator cutover** | **1 epic** | [#1142](https://github.com/jordanhubbard/nanolang/issues/1142), milestone 5 |
| **Native lifecycle infrastructure** | **1 epic** | [Literate AI #1039](https://github.com/jordanhubbard/nanolang/issues/1039), milestone 6 |

I retain all 55 commitments across these deliveries, plus the unchanged eight optional, five deferred and one obsolete headline entries. Counts are primary ownership, not equal task sizes, completion percentages or an estimate. Final candidate gates reapply at every product release.

## My 5.1 support and safety boundary

I release the existing source→verified NanoISA→NanoVM path and the existing C-backed nvm2c→host C compiler→standalone native path. The pure NanoLang translator is a 5.3 architecture/cutover requirement. Literate AI native lifecycle admission is independent infrastructure; original source and native Make/bootstrap/install/release entry points retain authority in 5.1.

I preserve existing supported source behavior, admitted profiles, host ABI, ownership/lifetime rules and explicit unsupported/refusal boundaries. I do not remove accepted source behavior, change an original test/assertion/deadline, accept a failing native route or skip a sanitizer to fit the smaller scope. I correct documentation that overstates support; that does not grant permission to turn a supported program into a refusal.

Every 5.1 shipped-path correctness, lifetime, cleanup, nominal/refusal/prior-output, sanitizer, corpus, exact-platform, CI, canonical integration and publication obligation remains mandatory even when discovered in a 5.2/5.3/framework test. An unknown or mixed failure stays 5.1 pending specific reviewed evidence. Deferral is for broader completion and new architecture, not a waiver for a shipped defect.

For example, moving the complete ordinary-authority parent #1001 to 5.2 preserves current nominal-boundary issues #1179/#1197/#1199 in 5.1; moving Literate AI #1039 leaves compiler long-path failure #1055 in 5.1. Puck still owns #1252/module_builder.c. I keep mixed PRs #1143/#1144/#1168 in 5.1 because they contain current compiler/runtime fixes alongside future translator components. Pure metadata/retained-execution PRs #1040/#1052 move to infrastructure. I neither merge nor close a PR because of its milestone.

## My bounded execution order

For 5.1 I execute M1.1 original compiler/shadow reliability, M1.2 the affected sanitizer/loader boundary, then M1.3 the frozen current source/retirement selection, followed by the existing M7 product/corpus/platform/CI/docs/publication gates. My 33 primary entries are listed below. The 10 final gates use the approved C-backed architecture in 5.1; they do not require the 5.3 replacement or an infrastructure receipt.

For 5.2 I retain M2 ownership/runtime, M3 metadata/reconstruction/profiles and M4 File/Result/Socket completion, with the previous finite sub-exits and downstream evidence boundaries. For 5.3 I retain T1 full module/profile admission, T2 composed representation, T3 ordinary C emission, T4 ownership/collection/host/service emission and T5 corpus/compiler/bootstrap/install cutover. For infrastructure I retain L1 native unit/toolchain/SDK admission, L2 original lifecycle/case fidelity and L3 verifier-owned current receipts.

These are ordered acceptance boundaries. A tested component may already exist on a mixed branch; its future completion contract does not automatically become a prerequisite to shipping the current product. Current product tests and failures retain their gates. I keep source/host/case identities and actual run terminals when restarting, rather than replaying an unchanged long factory after a controller crash.

## My complete approved primary allocation

| Delivery | Requirement IDs |
| --- | --- |
| v5.1.0 | 9511, 9563, 9564, 9565, 9707, 9879, 9882, 9902, 9941, 9978, 10055, 10068, 10153, 10260, 10262, 10264, 10266, 10269, 10272, 10278, 10280, 10282, 10494, 10680, 10684, 10685, 10686, 10687, 10688, 1033, closeout-1, closeout-2, closeout-3 |
| v5.2.0 | 9538, 9547, 9549, 9551, 9558, 9559, 9560, 9561, 9566, 9572, 9575, 10400, 10407, 10409, 10419, 10618, 10623, 10643, 10648, 10669 |
| v5.3.0 | NANOISA-NANOLANG-C-001 |
| Native lifecycle infrastructure | LITAI-001 |

My per-entry JSON retains original requirement text, baseline evidence class, issue links, primary destination and the shipped-path overlay. An issue milestone alone never establishes readiness; explicit approved dispositions supersede historical release mentions only for the listed broader/future contract. The [release-readiness skill](../skills/release-readiness/SKILL.md) retains a conservative default for everything else.

## My current next action

My qualified-source checkpoint is ba3309aa87a after the reviewed Coq bridge lands in PR1285. I inspect existing original run46328777603: all four Linux/Darwin bootstrap/cache jobs are terminal successes. My [four-job receipt](evidence/current-platform-original-ba3309-20261130/README.md) now independently verifies all309398211 ZIP bytes/all5272 members with actual native/source/tool/storage checks and refusal controls. I preserve Linux34/Darwin26 cache skips without claiming bound reasons or cross-platform equivalence; final-candidate, SAN/source/ARM/publication acceptance remains separate. [My current ledger](RELEASE_5.1_STATUS.md) records these observations, Puck-owned1252 and the unchanged downstream gates. Under1289 my owner keeps new formal follow-ons1286/1287 in the future formal backlog. My [separate scope supplement](RELEASE_SCOPE_SUPPLEMENT.json) binds their exact reviewed identities and the unchanged original plan; I change no primary allocation or product gate.

The following recovered-source099 results are historical foundation evidence, not the current integration identity.

At my earlier recovered-source checkpoint, product099e8db9 recovers all known missing C/header corrections from qualified sourceDDD; its only remaining C difference is the newer checked qualified-record projection. [My recovered-source receipt](evidence/current-product-recovery-20261129/README.md) verifies14 ordinary targets,11 isolated leak-enabled ASan/UBSan targets and all three projection methods. Original four-job Linux/Darwin qualification46235499184 runs at exact099e8db9. Superseded root-only run46234343131 is deliberately cancelled/incomplete after preserving its API/job state; it contributes no union acceptance. The established original hosted ARM17/36/12/final/20 observer is now pinned to099e8db9 with execution functions/default policies preserved. I inspect those existing runs across restarts. Puck retains #1252; no owner repair has been identified.

I now retain [complete current Linux original-gate results](evidence/current-linux-original-099-20261129/README.md):17 bootstrap steps, raw equality/native/install/no-C-seed,36 native/12 emitter/2 line methods,284 cache methods discovered with34 original skips,3 workers and6 array methods. Both Linux jobs succeed at exact099e8db9; this does not accept a different platform or the whole candidate. The additional [whole237 C-produced native audit](evidence/junit-seed-aot-original237-20261129/README.md) runs at observerd93d02ca8d with product sources unchanged:219 pass,18 fail, zero skips,237 terminal compiler receipts and stable guards. I track its14 ABI/adapter,2 result-kind,1 AGG_GET and1 worker-prerequisite refusals in #1282. Darwin and hosted ARM remain pending until their complete original reports are accepted; I do not restart their current handles.

I retain #1252 and blocking sanitizer restoration #1053, the full current source/retirement/corpus qualification, exact Linux/Darwin gates and canonical PR #1168 landing. Version allocation closes none of those obligations. My raw fixed point/install/no-C-seed/native-independence/corpus checks still apply to the actual 5.1 candidate. Release notes/user/contributor/deck/narrative checks and tag/publication follow implementation and qualification.

My checked application evidence is under [delivery-split-20261128](evidence/delivery-split-20261128/README.md). The next operator starts with issues #976/#1277 and this plan, verifies remote ancestry/dirty state, then inspects the recorded run/process terminal before acquiring a worker. Historical all 55/all 69-in 5.1 paragraphs and old issue bodies remain provenance; this approved plan is current authority.

My actual release script now uses one shared scope classifier under issue #1279. Only matching approved/live dispositions can override old release mentions. Current labels, mixed/current or unregistered work, stale destinations, missing approval and GitHub query failure remain blocking. I retain all nine original release-gate tests and add16 shell-level scope regressions; all25 pass after the sparse checkout restores its unchanged presentation inputs. This is release-control plumbing, not a compiler/runtime or existing native-test change.

Before the final tag, [#1280](https://github.com/jordanhubbard/nanolang/issues/1280) must establish an exact qualified-candidate publication handoff that preserves the release goal through publication. I keep the current unqualified release root blocking; I introduce no early-close or blanket-root exception in the scope-gate repair. This is a final M7 prerequisite, not a reason to repeat or pause unrelated compiler repair.
