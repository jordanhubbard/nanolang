# My current whole-child CPU diagnostic (#1298)

I observe unmodified production candidate `1a1a03fd7c414ed6cc14e01560a94170d8b3bec5` with the maintained `stage2_cpu_sampler.py` and bounded emitter observer. My approved diagnostic deadline is60 seconds, with outer300; the original release deadline stays10. My compiler and actual supervised child run with all four UID slots1000. Only the perf observer and its calibration run privileged. Calibration captures71 samples in the intended busy function; completion, nonzero and timeout controls pass.

I launch once from a clean declared environment through Make and retain every exported value. I bind4762 present canonical non-document Git blobs and875 provider source/header inputs to the candidate, and verify5652 input/image/tool files unchanged before/after. The41 omitted Git paths are all `.github` files, enumerated separately. The compiler image is ELF64 ARM64. I configure a new empty `NANO_BUILD_CACHE`; this does not establish that every cache is cold. The compiler also uses existing `obj/nano_modules` state. Provider module files are outside this observation's before/after guards. This is one diagnostic, with no paired speedup or Darwin inference.

My command exits0 after45.245887seconds. All1139 fixture shadows pass. Reporting returns9.186580seconds after dispatch starts; dispatch returns12.229073seconds and the parent reaps at12.617418seconds. These are product CLOCK_MONOTONIC phase differences. The original10-second acceptance is not established.

Perf retains4579 samples over the whole command. I isolate the actual supervised child PID3315887:594 samples and29,426,019,265 variable cycle periods. I decode physical stacks separately and require their complete sample identities and periods to equal the inline-expanded view of the same events. I retain both decoded streams compressed and the raw50MB perf data privately, with its exact digest. My public reader recomputes child selection, physical leaf weights, source-guard equality, phase identities and control outcomes.

| Physical leaf | Percent of sampled child cycle periods |
| --- | ---: |
| eval_expression_impl |17.16 |
| gc_is_managed |8.80 |
| gc_alloc |8.74 |
| journal_new_handle |8.25 |
| strcmp |6.20 |
| malloc_consolidate |6.08 |
| symbol_lookup |5.96 |
| unlink_chunk |4.21 |

Inclusive stacks include `env_clear_variables`27.94percent and `journal_retire_entry`26.23percent; these overlap and are not additive exclusive costs. Sampling changes timing, stacks are bounded8192bytes, the selected PMU may omit other core types and no CPU affinity is pinned. Perf's default clock is not equated to CLOCK_MONOTONIC, so I make no cross-clock sample/cleanup partition. I convert neither samples nor cycle periods into elapsed seconds. These data supersede transferring cost attribution from an older candidate; they do not establish a release pass or the benefit of any repair.

Actual Claude review checks child selection and leaf attribution, and identifies additional limits. My8192-byte stack capture can truncate deep evaluator stacks; inclusive percentages for outer frames are incomplete. My near-equal GC/journal leaf shares are not a reliable ranking at594 samples. User-only cycles exclude kernel page-fault and exit-teardown work. The glibc allocator attribution applies to this Linux host. I do not adopt its estimate of a sufficient deadline improvement or treat cross-run phase agreement as causality.

I checked the proposed GC lookup reuse against my earlier [negative experiment](../gc-release-single-lookup-1298-20261201/README.md): that exact approach was already tested atfaeddf and missed the original deadline. My earlier [full-pointer keyed-slot experiment](../journal-slot-key-1298-20261201/README.md) also missed10 and doubled slot storage. I repeat neither unchanged experiment. Claude proposes a compact key-tag/index layout, but that requires a preserving fallback for indices beyond32 bits and evidence that dependent probe loads dominate. I next inspect instruction/caller attribution in the already captured data before selecting a distinct implementation. No new layout, index cap, allocator policy or source change is approved by this receipt.

Recompute the retained evidence with `python3 docs/evidence/origin-whole-child-cpu60-1298-20261201/verify.py`. The private raw perf data and producer images remain at the paths recorded in the receipt. No original assertion, method, ownership boundary, release deadline, Puck-owned loader file or accepted release scope changes.
