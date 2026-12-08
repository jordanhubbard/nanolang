# My release-gate inventory and removals

I apply my owner's #1360 rule: I remove duplicate release gates and gates with
no documented product-bug discoveries. Missing history counts as zero. I count
an incident at its documented discovering gate, not once per failed job, log
message, later recurrence or regression test. Seeded rejection tests and bugs
in gate machinery earn no product-discovery credit. These are documented
minimums, not a claim to have recovered every historical bug.

## My inventory boundary and counts

I froze my release candidate at `180f8a52c37bf2c0f99cdad4938fd8441705e24c`
and observed main at `82c0f4f8097bfe41f4fc64f8f887865a43d85fa4`.
[My complete catalog](workflow-catalog.md) lists every job in all 53 candidate
workflows. [My machine-readable inventory](inventory.json) retains their exact
commands, triggers, conditions, dependencies, matrices, permissions and input
hashes, and separately inventories main's six workflows.

| Source | Workflow files | YAML job definitions | Declared possible legs | Distinct check names |
|---|---:|---:|---:|---:|
| Frozen 5.1 candidate | 53 | 82 | 151 | 130 |
| Observed main | 6 | 21 | 35 | 32 |

I count a validation job once before expanding its matrix. I report each
OS/compiler/profile combination separately as a leg. For expressions with
literal JSON alternatives I enumerate the union of declared choices; they need
not execute together. Arbitrary caller-supplied values are outside this static
count. I include documentation aliases in structural counts; they execute no
product validation and are mutually exclusive with the real jobs.

For example, my main CI Build and Test job has three platform legs; its
nonexecuting documentation alias has three names but adds zero tested legs.
My qualification workflow has four distinct corpus scenarios and two operating
systems: eight real validation legs, plus eight conditional alias names on the
candidate. My original C-repair job has two suite scenarios (bootstrap/cache)
and two operating systems: four legs. A matrix leg is not another unique bug.
I do not wait for another presentation preference to finish this inventory.

My live ruleset has **11 required contexts**. The old candidate proposed **25**;
those were not 25 live requirements. My replacement candidate declares **14**:
three builds, two strict examples, one sanitizer consumer and eight native
qualification legs. Prerequisite jobs need not also be separate required
statuses. My observed repository has no classic main protection; its two
environments add no review approval gate. GitHub Pages retains its deployment
branch restriction. Copilot review is automation, not a required approval.

## My discovery and disposition ledger

| Gate or family | Documented product discovery | Decision |
|---|---|---|
| Build and Test: Linux x64, Linux ARM64, Darwin ARM64 | [#982](https://github.com/jordanhubbard/nanolang/issues/982): GCC rejects a potentially uninitialized native borrow payload. I credit one incident, not each downstream build failure. [#1282](https://github.com/jordanhubbard/nanolang/issues/1282) separately records real C-produced native-route ABI/result/aggregate defects. | I retain the original source, bootstrap and regression coverage and target-platform acceptance. A pass on one architecture does not substitute for another. |
| Strict examples: x64 and ARM64 | [PR #241](https://github.com/jordanhubbard/nanolang/pull/241): x64 gate discovers missing PIC needed to link the shipped session library. | I retain this productive job and its supported platforms. It starts from the C seed; I do not assume Stage 2 example execution is the same input. |
| Memory Sanitizers | [#185](https://github.com/jordanhubbard/nanolang/issues/185): invalid Boolean loads and misaligned closure accesses after a build blocker is fixed. Multiple reports are not 21 unique bugs. Focused SAN also found the ephemeral-array leak under #1266. | I retain sanitizer validation. I keep #1053 blocking restoration open. |
| Immutable instrumented image; Memory Sanitizers Stage 1 | No separate product discovery; these construct the sanitizer consumer's inputs. | I retain necessary construction as dependencies and remove their separate proposed required statuses. I do not count a missing tool in an image as a product bug. |
| Fast gate: GCC/clang strict compiles | No unique documented discovery; introduced after #982, which the existing source build found. | I remove its extra compile pass and proposed context. I keep conservative change classification as routing only. |
| Code Coverage; Coverage compiler generations | Zero documented unique product discoveries. Coverage is informational; the #982 gcov fixture link failure is test machinery. | I remove both CI jobs and their required/proposed contexts. I retain developer coverage tools. |
| Docs link check | Zero documented product discoveries. A reviewer noticing a link that would fail the checker is a review discovery. | I remove this CI job and required context. |
| API Docs (nanodoc) | Zero documented product discoveries. Generating documentation is not discovery evidence. | I remove the CI gate and required context; documentation generation remains available. |
| Code Quality | Zero documented product discoveries; `clang-tidy ... || true` did not block on its findings. | I remove the job and required context. |
| Concurrency (clang + libdispatch) | Zero documented discoveries. Enabling a counter example and later passing it are not discoveries. | I remove the CI job and required context. Product concurrency tests remain developer/regression inputs. |
| Benchmark measurement check | Zero documented product discoveries. PR #241 fixes its missing Make target/dependency, not a measured compiler defect. | I remove the CI job and required context. |
| Performance Benchmarks | Zero documented product discoveries. Native deadline failures are not findings of this benchmark job. | I remove the job and proposed context; benchmark tools remain available. |
| Qualification: retirement | [#980](https://github.com/jordanhubbard/nanolang/issues/980) records original Darwin source-snapshot refusals; their cause is not proved by the timeout label. | I preserve the expressly required complete source-retirement/native acceptance and #1049, without claiming all refusals are proven product defects. |
| Qualification: compiler-contracts | This is required native/compiler product acceptance; I do not double-credit #1057 after the effects corpus split. | I preserve original tests, platforms and assertion/deadline requirements. |
| Qualification: contract-effects | [#1057](https://github.com/jordanhubbard/nanolang/issues/1057): repeated gate worker losses lead to a focused reproduction of 7.3 GB use on a tiny malformed effects source. The worker loss alone was insufficient attribution. | I retain the productive effects corpus and its platforms. |
| Qualification: record-maps | No separately attributable first discovery established. This is an expressly retained native product acceptance corpus, split because the combined job exceeded its budget. | I preserve mandatory product acceptance. It is not duplicate execution merely because its bootstrap setup matches another corpus. |
| C repair original bootstrap/cache gates | [#1298](https://github.com/jordanhubbard/nanolang/issues/1298), including run 47976547797, retains an unresolved original native emitter deadline failure. | I retain both suite scenarios on both operating systems, original ten-second child and all native/cache assertions. I do not credit the recurrence as a new bug. |
| NanoCore proof gate; implementation bridge | Zero documented release-gate product discoveries. Seeded axiom/refusal tests, bridge construction and repairs to its observer are not production compiler findings. | I delete the automatic workflow and publication requirements. Formal source, proof build tools and developer bridge tests remain available; I make no new proof claim. |
| Backend Matrix: riscv/c/ptx | Zero documented product discoveries attributed to this compile/grep workflow. | I delete the automatic workflow. Backend implementations and tests remain available. |
| Documentation and presentation freshness/count gate | Zero documented product discoveries after introduction. Earlier manually found stale prose/slide-count defects motivated the gate; replaying them later is not a new gate discovery. | I delete the Make target, script invocation, freshness checkers, acknowledgement mechanism and tests of the removed gate. I remove separate publication attestations for prose/deck freshness. |
| Parser ownership profile statuses in publication | No documented first discovery attributable to these publication-required statuses. | I remove their additional global publication requirement. The scoped regression workflow and original product tests remain available. |
| Consolidated independent source/security review | [PR #69](https://github.com/jordanhubbard/nanolang/pull/69), commit `613c8d25e5ce1354e18b5ffda2010a1d90e73e60`, explicitly attributes shipped loader/runtime/VM safety fixes to security review, including section-offset overflow. | I retain one consolidated independent review and security acceptance. Design/evidence/adoption re-reviews do not receive this product credit. |

I retain target-platform legs within productive validation families; I do not
claim that each leg independently discovered a unique bug. This explicit
counting assumption avoids removing supported-platform acceptance merely
because a shared failure first appeared on another runner. Original mandatory
native/corpus/security acceptance remains required by the current task even
where a separate first-discovery incident is unproved. I do not convert those
remaining acceptance obligations into successful results.

## My other release boundaries

| Surface | Classification and action |
|---|---|
| Approved delivery plan, scope classifier and release-readiness triage | Mandatory product-scope acceptance, not a bug-discovery filter. I keep the 5.1 commitments and approved 5.2/5.3/infrastructure split. An open correctness failure cannot become complete through this audit. |
| Clean build/test invocation in `scripts/release.sh` | Product correctness acceptance. The script already captures one `make test` result and passes it to publication, rather than running it twice. I retain it; I do not add another full run for this policy change. |
| Exact-input source/tool/image/hash checks and artifact readback | Mandatory identity/integrity controls. I reuse only evidence with matching inputs. Corrupt/missing evidence is not a new product discovery. |
| Refusal/prior-output, standalone install and source-corpus acceptance | Explicit product requirements. I retain their original assertions and exact-candidate evidence. |
| Publication handoff and recovery | I retain candidate identity, review/security custody, authentication, non-force tag/release collision refusal and recovery checks. I remove retired CI status names and prose/deck attestations from its fixed requirements. The wrapper itself has no product-discovery credit. |
| GitHub ruleset | I preserve deletion/non-fast-forward protection, PR settings, bypass actors, branch conditions, retained check producer bindings and unrelated contexts. Applying the exact replacement still needs the owner approval required by #1051. |
| GitHub Pages / Google presentation publication | Publication operations and prerequisites, not extra merge acceptance. Existing explicit publication permission, destination identity and deployment restrictions remain. |
| Other 46 candidate workflows | Scoped tests, historical experiments, transport qualifications or diagnostics. My catalog lists every job and its commands. Their presence is not a release-blocking requirement; I do not promote them into one or delete product regression tools under the name of gate removal. |
| Make test targets | Individual assertions and regression groups are inputs to validation, not 1,521 independent release gates. Repeated setup or a dependency edge alone does not prove equal compiler/profile/input execution. I retain original product tests and remove only the retired release-freshness wrapper. |

## My retained failure and history

My original four-job run at candidate `180f8a52` completed with failure after
5,357.6 seconds. Darwin bootstrap job 147175225654 fails the original emitter
setup; the other three jobs succeed. My retained artifact verifies its official
digest, 1,394 source comparisons, 17 bootstrap results and 36 native methods.
The automatic diagnostic records 1,150 shadow starts and completions, zero case
failures, and `report-returned`, but no dispatch completion before the parent
kills the child at the ten-second limit. The remaining interval includes final
environment cleanup; the precise slow Darwin operation is unproved. This is an
unmet product deadline, not an established infrastructure failure or a passing
emitter result. I run no replacement full matrix for this audit.

[My retained classification](current-native-failure-classification.json) links
the failing job and prior readbacks. I keep original failure logs and reviews
in their existing evidence trees. The separate Linux artifact transfer timeout,
CLI terminal-escape refusal and malformed review access are machinery failures;
they do not earn product-discovery credit.

My bounded history includes 1,357 issues/PRs, 4,297 discussion comments, 205
inline comments, 556 normalized retained review records, 28 source-review
candidates and 27 proof-related commit candidates. I reuse those findings;
I do not expand historical review to choose a table granularity. My inventory
records hashes and sizes for the retained inputs under
`/vol1/nanolang/release-gate-audit-1796704645421136286`.

## My enforcement state

The local workflow/script/instruction changes retire the gates above. My
[observed ruleset](observed-ruleset.json) remains the 11-context live snapshot.
The concrete replacement payload and independent review are recorded alongside
this inventory when ready. I do not claim remote retirement until settings are
approved/applied and the relevant source changes land. I keep #1360 open until
that work is complete. I do not merge the unqualified 5.1 product stack into
main to deliver a gate-only change.
