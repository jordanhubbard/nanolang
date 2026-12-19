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
those were not 25 live requirements. My replacement candidate declares **11**:
one build, one strict example, one sanitizer consumer and eight native
qualification legs. This is the retained 5.1 proposal, not eleven currently live
requirements. The gate-retirement-only payload removes nine of the eleven live
contexts and retains the productive x64 build and x64 strict examples. It adds
no requirements. The remaining native/sanitizer merge-policy restoration stays
under #1049/#1053/#1051; its larger proposal is not applied by this audit. Prerequisite jobs need not also be separate required
statuses. My observed repository has no classic main protection; its two
environments add no review approval gate. GitHub Pages retains its deployment
branch restriction. Copilot review is automation, not a required approval.

## My discovery and disposition ledger

| Gate or family | Documented product discovery | Decision |
|---|---|---|
| Build and Test: each of Linux x64, Linux ARM64, Darwin ARM64 | [#982](https://github.com/jordanhubbard/nanolang/issues/982): GCC rejects a potentially uninitialized native borrow payload. I credit one incident, not each downstream build failure. [#1282](https://github.com/jordanhubbard/nanolang/issues/1282) separately records real C-produced native-route ABI/result/aggregate defects. | I retain the productive x64 CI leg; I remove the other two zero-discovery CI legs. Original final target-platform acceptance remains required. |
| Strict examples: x64 and ARM64 | [PR #241](https://github.com/jordanhubbard/nanolang/pull/241): x64 gate discovers missing PIC needed to link the shipped session library. | I retain the productive x64 leg and remove the zero-discovery ARM64 CI leg. It starts from the C seed; I do not assume Stage 2 example execution is the same input. |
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
| Qualification: contract-effects | [#1057](https://github.com/jordanhubbard/nanolang/issues/1057): repeated gate worker losses lead to a focused reproduction of 7.3 GB use on a tiny malformed effects source. The worker loss alone was insufficient attribution. | I credit only the productive effects/Linux leg; the Darwin leg remains solely as mandatory native acceptance. |
| Qualification: record-maps | No separately attributable first discovery established. This is an expressly retained native product acceptance corpus, split because the combined job exceeded its budget. | I preserve mandatory product acceptance. It is not duplicate execution merely because its bootstrap setup matches another corpus. |
| C repair original bootstrap/cache gates | [#1298](https://github.com/jordanhubbard/nanolang/issues/1298), including run 47976547797, retains an unresolved original native emitter deadline failure. | I retain both suite scenarios on both operating systems, original ten-second child and all native/cache assertions. I do not credit the recurrence as a new bug. |
| NanoCore proof gate; implementation bridge | Zero documented release-gate product discoveries. Seeded axiom/refusal tests, bridge construction and repairs to its observer are not production compiler findings. | I delete the automatic workflow and publication requirements. Formal source, proof build tools and developer bridge tests remain available; I make no new proof claim. |
| Backend Matrix: riscv/c/ptx | Zero documented product discoveries attributed to this compile/grep workflow. | I delete the automatic workflow. Backend implementations and tests remain available. |
| Documentation and presentation freshness/count gate | Zero documented product discoveries after introduction. Earlier manually found stale prose/slide-count defects motivated the gate; replaying them later is not a new gate discovery. | I delete the Make target, script invocation, freshness checkers, acknowledgement mechanism and tests of the removed freshness gate. On my 5.1 candidate branch I retain the unrelated original scope tests unchanged in tests/test_release_scope.py, with their Make wiring; the older main file contained only freshness tests, and preserve the existing link/document-pair unit controls. I remove separate publication attestations for prose/deck freshness. |
| Parser ownership profile statuses in publication | No documented first discovery attributable to these publication-required statuses. | I remove their additional global publication requirement. The scoped regression workflow and original product tests remain available. |
| Consolidated independent source/security review | [PR #69](https://github.com/jordanhubbard/nanolang/pull/69), commit `613c8d25e5ce1354e18b5ffda2010a1d90e73e60`, explicitly attributes shipped loader/runtime/VM safety fixes to security review, including section-offset overflow. | I retain one consolidated independent review and security acceptance. Design/evidence/adoption re-reviews do not receive this product credit. |

I evaluate **each OS/compiler matrix leg separately**, following my owner's
explicit answer. [My leg ledger](matrix-leg-decisions.md) lists all 151 declared
candidate legs and records discovery credit, removal or the retained mandatory
boundary for each. My machine-readable inventory does the same for main.

I retain Build and Test **Linux x64** for #982 and Strict examples **x64** for
PR #241. I assign no sibling discovery credit to Linux ARM64 or Darwin Build
and Test, or to Strict examples ARM64: I remove those three zero-discovery legs,
their conditional aliases and global publication/status requirements. I do not
claim that the platform-matrix coverage survives that removal. Mandatory final
native/target-platform/source-corpus acceptance, including the supported Linux
ARM64 route under #1282, remains open and required on its original terms.
Seven nonproductive legs of the four-corpus/two-OS qualification matrix remain
only because the current task explicitly preserves original native product
acceptance; I give them zero discovery credit. The productive effects/Linux
leg keeps its own #1057 credit. The original C-repair four-leg matrix likewise
keeps its original acceptance requirements; only Darwin bootstrap receives the
documented #1298 discovery credit. I do not waive a missing product result.

## My other release boundaries

| Surface | Classification and action |
|---|---|
| Approved delivery plan, scope classifier and release-readiness triage | Mandatory product-scope acceptance, not a bug-discovery filter. I keep the 5.1 commitments and approved 5.2/5.3/infrastructure split. An open correctness failure cannot become complete through this audit. |
| Clean build/test invocation in `scripts/release.sh` | Product correctness acceptance. The script captures one `make test-quick` result (the CI-qualified suite; `RELEASE_TEST_TARGET=test` selects the full suite, which exceeds four hours and is not CI-qualified under #1378) and passes it to publication, rather than running it twice (#1380). I do not add another full run for this policy change. |
| Strict `make examples` build | Pre-release product acceptance outside the PR path (task 01a287cb). `.github/workflows/pre-release-examples.yml` runs `make examples` on Linux x64 (`ubuntu-24.04`), Linux ARM64 (`ubuntu-24.04-arm`) and macOS ARM64 (`xcode-27`) on demand, on `v*` tags and on `release/**` and `qualify/**` branches; it has no pull-request trigger. `scripts/examples_qualification.py` classifies each failed leg as build, test or infra and writes a leg receipt; the receipt job joins them into `examples-qualification-<release>.json` and passes only when every platform passes on the same commit. An infra failure is re-run, not waived. The per-PR `Strict examples (x64)` context stays, because the live ruleset requires it, but it now runs only `make test-examples-regressions`. `tests/test_pre_release_examples.py` keeps `make examples` out of every per-PR workflow. v5.2.0 receipt: [`examples-qualification-v5.2.0.json`](examples-qualification-v5.2.0.json), run 50247892769 at 5c023d77, 180 examples on each platform, pass. |
| Full `make test` suite | Product correctness acceptance outside the PR path (#1378). Serially it takes more than four hours, longer than one hosted job may run, so `.github/workflows/full-suite.yml` runs it daily and on demand: `test-units` in eight shards that `scripts/ci_test_shard.py` balances by the seconds in `scripts/full_suite_weights.json`, and the rest of `make test` (`make test TEST_IMPL_GOAL=test-impl-tail`) as a ninth job. Budget: every job fits 360 minutes as 25 minutes of setup, 120 to build and 210 to test; the rest job's 200-minute `TEST_TIMEOUT` alarm fires inside that step. The jobs run in parallel, so a run takes about one job's wall time. The `Full Suite` job passes only when all eight shard reports exist and both halves pass. It is not a required PR context. |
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

My owner approves the exact retirement-only payload. I apply it to ruleset
21250292 and read back the live settings: eleven required contexts become two,
nine are removed and none are added. Every editable field matches the approved
payload. The deletion, non-fast-forward, PR, Copilot, branch-condition and bypass
settings, and both retained producer rows are unchanged. My
[application receipt](ruleset-application-receipt.json) records that result.

My [observed ruleset](observed-ruleset.json) remains the historical eleven-context
snapshot; it is not the current live state. The exact
[retirement-only payload](retirement-only-ruleset.json) is now applied. My separate
[5.1 proposal](proposed-ruleset.json) retains eleven future contexts; its nine
additions remain outside this removal operation. I retain my
[initial review](review-initial.json) and [consolidated correction approval](review-final.json),
with [focused controls](validation.json):105passes/one optional authoring skip.
The earlier report's main-side scope-test wording is corrected above.

Main landing and application to the active 5.1 integration branch remain pending.
I keep #1360 open until the source changes land. I do not merge the unqualified
5.1 product stack into main to deliver a gate-only policy change, and I do not
count this settings operation as native, emitter or full-release acceptance.

The approved delivery-plan archive still contains the old freshness command in
its historical prose. I preserve that signed/pinned plan rather than changing
its identity; the owner's #1360 direction supersedes that mechanical command.
My current skill, Make targets, release script and narrative generator remove
it. Historical roadmap and QA-ledger observations remain provenance.

## My main CI toolchain correction

The retained PR#1361 run uses Ubuntu26.04 with GNU binutils2.46. My unchanged
production admission accepts only GNU assembler2.40/2.42, so both required
checks refuse module capture after the POSIX build fix. Focused controls of
the compiled production predicate accept2.40/2.42 and reject2.46 and malformed
2.420. I pin only these two productive CI jobs to the existing supported
Ubuntu24.04/binutils2.42 profile. Their historical required context names remain
stable; those names are identifiers, not claims to run Ubuntu26.04. No capture
guard, compiler flag, assertion or deadline is relaxed. This main-policy
prerequisite does not qualify or replace separate5.1 native/current-platform
or Darwin emitter acceptance.
