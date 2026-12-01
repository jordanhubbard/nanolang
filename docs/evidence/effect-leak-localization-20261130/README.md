# My effect-leak localization and public-call array repair

Under #1149/#1266/#976 I qualify a private Linux ARM64 correction over prototype `a8bcc022ae81d4c56e1f276763d84249d762657f`. I change one ownership assignment in public `call_function`: fresh array constructors use the current environment instead of a null owner. Existing result export and saved-context restoration remain intact. I retain these temporaries until environment clear; I do not claim per-call reclamation or a new memory bound. Unregistered C inputs remain borrowed, and returned/escaping values cross the existing export paths. Public `run_program` and REPL constructor contexts are unchanged.

## My measured source split

I isolate unchanged original effect methods without changing a body, assertion or sanitizer profile. Every selected method reaches its completion marker. Immutable prior `bbff85ada6424ecd4857a9f3548c8f8088c15171` and current prototype use fresh independent leak-enabled ASan/UBSan builds and original600-second component observation limits.

| Original methods | Prior bytes/allocations | Current bytes/allocations |
| --- | ---: | ---: |
| Partial literals | 2145/63 | 2145/63 |
| Higher order | 112/4 | 112/4 |
| Expression order | 766/18 | 569/16 |
| Other nine together | 0/0 | 0/0 |

The current failing slices sum exactly to the original2826/83 effect failure. The197/2 prior difference is the independently repaired parser spread allocation. Source review attributes retained record/union failures to popped bindings and discarded temporaries; it finds no test-owned allocation in this effect report. The nested-destructor/callable hypotheses alone do not explain the measured failure. Original C API tests require nested record survival after environment teardown; I apply no blanket recursive destruction.

The source audit's reference to `run_program` at eval.c7077 is mistaken: that location belongs to the shadow scope. I verify the actual public wrapper, which remains unchanged. The admitted trace names `isolated-original-final/san-obj` because its retained controller explicitly selects that output directory. Fresh independent slices supply their own source/image bindings; I infer no corruption from directory names.

## My bounded correction

My additive mandatory `test-eval-public-temporary-arrays` executes the entire original higher-order method through the public C entry: map/filter/reduce, static/dynamic caller inputs and handler escape/non-escape. No original selector, fixture, assertion or deadline changes. The permanent regression itself fails on old runtime with112/4, then passes under the correction.

Corrected ordinary O2 and leak-enabled ASan/UBSan O1 profiles pass the existing ownership aggregate, original legacy record-binding/caller-survival controls and the new regression. Both execute all four slices. The unchanged complete original parser passes in both profiles with genuine Stage1 prerequisites; complete original evaluator/effect targets pass normally. Source, output and library trees are independent per profile.

Corrected sanitizer higher-order and the other nine slices are0/0. Partial2145/63 and expression569/16 remain failures. The complete original effect target now fails at **2714/79** and complete evaluator at **5251/135**, reductions of112/4 and297/12. I retain these terminal failures and their actual images. I claim no full sanitizer acceptance or identical remaining frames from equal totals. The normal evaluator recipe removes its successful executable; I claim recorded execution rather than retained bytes for that removed file.

Actual installed Claude source audit `a7a2a9ad-b83c-4806-8ac8-b59cde27fde7` and candidate review `503bc1f5-1a5e-41eb-8dce-4dc00578baf0` are retained losslessly. The candidate review finds no blocking defect. Existing ownership/caller/reentry controls exercise its proposed boundary checks; no broad representation proof is inferred. The environment-retention boundary above addresses its per-call wording concern.

## My retained boundary

My permanent fleet-volume archive is `/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/evidence/effect-leak-localization-20261130/observations.tar.gz`: **230703181 bytes**, SHA256 `fb67f2960a6b96ffdf9e7b8aed7b72ea609234621eb9df92e70167321aa500c6`. I reread all **173 members /1075778451 raw bytes /46 actual ARM64 ELF images**, checking each member hash and size. Images include regressions, slices, Stage1 products, units/providers and remaining full-suite failures;46 images do not mean46 accepted cases. This Git receipt retains identities/reports; native bytes remain on the permanent mounted volume.

Independent source comparison binds3951 prior and3962 current Git inputs, plus one diagnostic driver each. Baseline-regression and corrected profiles have3964 unchanged base-plus-overlay inputs. Their inputs differ only in src/eval.c; `overlay.json` binds that source, additive Make rule and regression. Full streams, source tars, guards and executed controllers remain archived. The executed sealer is provenance, not a maintained runner. Original Make3754-3758 deliberately builds external bin/nano_as_capture.so without sanitizers; I preserve that provider exception and its actual bytes. I record the compiler driver/operator library path and make no hermetic-host, complete external-provider or signed-attestation claim.

#1149/#1266 remain open for remaining original/runtime/SAN/platform and integration requirements. This is not canonical runtime landing. Puck retains #1252/module_builder.c; approved55 commitments/33-20-1-1 allocation, future formal1286/1287 placement and full final-candidate/CI/documentation/publication gates remain unchanged. No5.1 release is cut.
