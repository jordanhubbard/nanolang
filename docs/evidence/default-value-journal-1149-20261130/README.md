# My unaccepted default value ownership prototype

I preserve this measured prototype on **work/5.1-default-value-journal-1149**, separate from the pushed d0def2aa89e checkpoint on work/5.1-default-shadow-lifetime-1266. I do not integrate or release it. Independent Claude review1f022b46 identifies unresolved correctness and lifetime boundaries. My roadmap items remain unchecked; passing selected native checks does not override that review.

## My change and current measurements

I add constructor-proven resource snapshots for default runtime records, unions and tuples, explicit runtime-binding provenance, activation/global masking, existing free-site participation, typed export walks and reusable nonrecursive environment-clear retirement. Struct/union strings and function copies have their actual constructor release kinds; tuple and evaluated-call shallow-copy strings use plain allocation. I retain old replaced resources independently of mutable fields. Export transfers one live reference per field while history remains owned. Raw C constructors and checked global bindings remain outside default journal registration; opt-in carriers stay opt-in. I register no opaque integer as a pointer and add no global GC root.

My base is d0def2aa89e9fc782e3091c8ddd0231a759cf2f8. The original full evaluator and prior record-binding ownership unit are byte-identical, and the approved delivery plan is unchanged. I add a mandatory test-eval-value-journal unit. [Final physical source hashes](final-source.json) bind the native runtime and fixture overlays. Both original profiles retain their flags, assertions, registrations and600-second component budgets.

| Executed control | Unchanged prior runtime | Latest prototype |
| --- | --- | --- |
| New local/parameter/match/union/tuple callable metadata |49 allocations /27 releases |49 /49 |
| New strictSAN local-control result |5922 bytes /198 allocations leaked |Pass,0 /0 |
| New caller-retained replacement, reused-address and50001-node retirement/export controls |No new baseline claim |Normal and strictSAN pass |
| Original ownership/REPL/public-entry/partial/depth/width/refusal, binding, temporary-array, scalar-projection and opt-in STRING units |Earlier receipts retain their own inputs |Normal and strictSAN pass |
| Original full parser |Earlier receipt |Normal and strictSAN pass |
| Original full effect/handler suite |2326 /67 leaked |Normal and strictSAN pass,0 /0 |
| Original full134-method evaluator |127337 /3377 leaked |Normal pass; strictSAN still fails934 /9 |

These are physical teardown observations, not GC reachability or source-review substitutes. The new reused-address control preserves replaced-field history while differentiating a raw C replacement from explicit fresh-constructor registration. The50001-node tuple-chain tests require actual retirement count50001, or zero with all exported nodes still caller-readable and manually retired. The C-return probe checks a borrowed STRING written twice has exactly one remaining managed reference after environment teardown, then releases its known returned graph. I do not infer broad managed-STRING leak freedom from those controls.

I preserve the initial fixture refusal: ordinary field mutation on a heap-bearing local is rejected because the frontend requires an exclusive borrowed owner. I do not widen source admission. The admitted fixture keeps real source local/parameter/match/union/tuple controls and tests interior replacement with explicitly synthetic runtime AST descriptors, restoring the checked body before freeing it. The declared original give shadow matches the admitted original source; I do not execute it after injecting the synthetic descriptor.

My first broader prototype also fails the unchanged global-escape array assertion:1 retirement versus2. It incorrectly transfers array custody while normalizing a global/C binding. The corrected snapshot transfers journal record/union/tuple resources separately and preserves the existing environment-owned array policy; the entire unchanged ownership inventory subsequently passes. This is a code correction after a retained failure, not an unchanged retry seeking green.

[Current broader controller](current-broader.json) records every actual original command and result. I retain [initial](initial-controller.json), [admitted](admitted-controller.json) and [array-custody refusal](array-custody-refusal.json) stages separately. The original Make target removes successful normal evaluator/helper images; I retain their actual compile/execution logs and providers and do not claim those removed images are archived. The existing external assembler-capture helper retains the original Makefile sanitizer-filtering boundary.

## My unresolved acceptance

Actual Claude source review [1f022b46](claude-review.json) is **not approval**. I retain its complete critique. Before integrating I still must resolve or prove, with concrete controls:

- Known-fresh literal and empty-union discards currently defer to environment clear. I need journal-aware nonrecursive retirement at those earlier immediate-discard sites; general binding-pop destruction would break aliases.
- AST_FIELD_ACCESS alone is not proof of fresh STRING ownership: its qualified-global branch borrows. Field-store freshness/reference handling needs the actual origin and a qualified-global counterexample.
- Constructors, guards and exports can refer to different environments. Real cross-environment handler/public/container/REPL retention needs proof and controls.
- Accepted FFI argument/result shapes and module Result-helper C versus internal return lifetimes need complete source and runtime classification. I do not assume every review hypothesis is reachable or every raw helper is safe.
- Coroutine cached results, global aliases to constructed union/tuple/array values, partial cleanup and retained borrowed/scalar/C inputs need the remaining original and focused controls.

The latest complete report's [actual remaining stacks](remaining-stacks.json) account for934/9: constructor-owned HashMaps852/6 under #1295 and a copied record-literal input inside original test_eval_static_array_alias_reclaim82/3 under #1149. I do not adopt a raw integer as an owned HashMap or weaken any test to remove these failures. Full exact-source SAN and independent source acceptance still block integration.

My verified permanent archive is `/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/evidence/default-value-journal-1149-20261130/observations.tar.gz`:580220739 bytes, SHA256 `d07dd8dfafa19a22bed2ef96996178034ed97f0088ec84c6adcb5a5d98511e31`. I verify all17917 members/2741557781 raw bytes, including1004 ELF objects/images, not1004 executables. The prior provider archive is8e669902; all prototype/source/native providers and refusal evidence remain retained. [Seal result](seal-result.json) and [worker receipt](worker-end.json) bind completed retention and explicit worker132 release after all native/controllers/review/sealing jobs terminate.

The prior d0def2aa89e Formal Proofs run46462447305 succeeds. All four canonical17eb original platform jobs in46442581976 now succeed, but their new artifacts are not downloaded/accepted yet. Neither proves this prototype or the final release candidate. Puck1252, source-retirement, final source/platform/CI/documentation/presentation/publication gates and the approved33 commitments remain unchanged. No release tag or publication follows.

Separately, I confirm the reported Sparky MAC discovery failure and record it on [WebMux848](https://github.com/jordanhubbard/webmux/issues/848#issuecomment-7285115926). Active local services and reachable hub health do not prove authenticated browser integration. The existing worker-reader fix and Boris deployment do not establish Sparky acceptance; I change no service, configuration or credential during the observation.
