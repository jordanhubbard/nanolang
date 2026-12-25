# My canonical original platform cohort

I accept the recorded original cohort at `e48781c122273e945a80f3afdb2577ae2f146872`, run [46401852366](https://github.com/jordanhubbard/nanolang/actions/runs/46401852366), attempt1. All four hosted jobs complete successfully. Canonical integration `0ed2e3b6717213f9f57f09635864fbd2f87a855c` differs only by documentation; my [comparison](canonical-equality.json) records the exact paths. This is component/platform evidence for that source, not final5.1 or unmerged prototype acceptance.

| Cohort | Job | Original result |
| --- | --- | --- |
| Linux x86_64 bootstrap |141790043059 |17 bootstrap steps,36 native tests,12 emitter tests,2 line-boundary tests |
| Darwin ARM64 bootstrap |141790043144 |17 bootstrap steps,36 native tests,12 emitter tests,2 line-boundary tests |
| Linux cache |141790042701 |284 methods reported,34 existing skips;3 worker and6 array/record methods pass |
| Darwin cache |141790043097 |284 methods reported,26 existing skips;3 worker and6 array/record methods pass |

I do not count skipped methods as executed. Darwin's four-method cache block is entirely skipped. Its132-method block takes6294.897seconds within the existing150-minute step; I do not infer a hang or change a budget. I preserve the original successful terminal instead of restarting it.

My [portable reader](verify-current-cohorts.py) checks all four run/attempt/source/job bindings, artifact names/timing/API sizes/digests, safe unique ZIP names and CRC, exact Git tree, selected tool and production-image hashes and their unchanged before/after maps. For each bootstrap it checks all17 phase labels/statuses/log hashes, recorded1800/30 limits, raw Stage1/Stage2 equality, installed Stage2 identity, no-C-seed execution, six host libraries **as recorded by the run**, and1386 recorded Git inputs plus generated `modules/index.json`. The native Stage2 bytes establish Linux ELF x86_64 and Darwin Mach-O ARM64. I do not claim an independent dynamic-loader closure completeness proof or a physically bundled full Git source checkout.

I byte-compare six native-test/helper files to frozen source6e09c07a9f1651294e4669282cdc17ee14126775 and three GC files to c8bd5c821ac6361e6bbdef2d1750721bfaa2ba22. Other inputs are pinned by the recorded tree and source maps. My [separate policy check](check-workflow-policy.py) checks the current pinned workflow's180-minute job,150-minute cache/bootstrap,30-minute native and10-minute build/line step declarations, absent workflow/job budget env and the unchanged emitter fixture's configured300-second setup argument. These source declarations are distinct from an observed timeout. I change no original fixture, assertion, selection, profile or deadline.

Mandatory regression evidence includes ten exact caller-root reclaim controls, six declaration-allocation failure recoveries, twelve GC working-set epochs, nine split-lifetime cases, original root lookup/allocation budgets and old/mutation countercases in ordinary/sanitized profiles. Shape logs report1800 semantic cases per variant, host-relative digest equality, all original root-work budgets, collision and omitted-flag controls, and3890 passing shape constraints. I verify the reported values, not a new proof of those assertions. I remove the inherited unverified48-failure and observed300-second report literals.

My initial inherited root-group reader mistakes later shape prefixes for new root groups and refuses. I retain that reader/terminal and [the correction](reader-correction.md). The corrected parser restricts starts to actual roots records without weakening any budget. Real wrong-artifact-digest and wrong-job-source controls refuse before publishing a report. Actual Claude review `05b97f72-5e9e-4aab-b1a3-6a5857bbe199` finds no blocker for a scoped receipt; I retain it losslessly. Its wording/check recommendations lead to explicit step, source, architecture and per-method checks and the narrowed claims here. My portable reader executes no product and makes no worker-lease assertion.

I retain all four complete original ZIPs on the permanent volume:

`/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/evidence/original-cohort-e487-20261130/`

Their total is309460320 bytes and5272 members. [API identities](downloads.json) bind each ZIP; [my full member manifest](member-manifest.json) records every member's byte count/hash, including1155 native object/image headers. That count includes object files and selected tools, not1155 distinct product executables. Every member is read and hashed after download. The full raw archives and metadata stay outside Git; this receipt retains the reader, reports, APIs, source comparison and review.

Run `python3 verify-current-cohorts.py --root /path/to/permanent/archive-directory --repo /path/to/nanolang`. The pinned Git commits must be locally available. The optional workflow policy replay uses system Python with PyYAML. Independent validation does not rerun the native factory.

#1149/#1266 supported-path sanitizer failures, Puck-owned#1252, current source/private/translator routes, final candidate/platform/CI and publication remain separate. These archives do not qualify the newer unmerged `c484387a44e` ownership prototype. The approved delivery split and all mandatory release gates remain unchanged; I publish no release from this receipt.
