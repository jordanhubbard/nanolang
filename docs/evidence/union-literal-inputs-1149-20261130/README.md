# My copied union-input lifetime repair

I retire completed fresh record-literal inputs after `create_union` copies their owned fields. I add the same existing helper to success and handler-return exits in both evaluator routes. I exclude the returning slot, leave identifiers/call/field/conditional values under the existing helper exclusion, preserve borrowed arrays, and keep private carriers opt-in. This is a production constructor correction under #1149; it does not implement the remaining default binding allocation journal.

My base is pushed0588a3ff808 (runtime8a0509caeaa; C test cleanupcc6632812fe). All420 prior binding-unit lines remain in order; the full original evaluator source is byte-identical. I preserve the approved delivery plan989aa828 and every original assertion, registration, deadline and sanitizer profile. [Preservation](preservation.json) and [profile equivalence](source-profile-equivalence.json) record those boundaries.

## My actual observations

| Control | Unchanged runtime, each route | Corrected runtime, each route |
| --- | --- | --- |
| Fresh record input plus identifier input; callable metadata |12 allocated /10 released |12 /12 |
| Handler return after a completed literal; callable metadata |8 /4 |8 /8 |
| StrictSAN success control |518 bytes /14 allocations leaked |0 /0 |
| StrictSAN handler control |852 /28 leaked |0 /0 |
| Record returned through the current nested-literal field, including first field and identifier prefix | Not used as a baseline claim |28 /28 callable metadata; normal/strictSAN pass |
| Opt-in carrier success with actual shadows and restored managed-storage counts | Not used as a baseline claim |Normal/strictSAN pass |

Route1 is the parser-produced `AST_UNION_CONSTRUCT`. Route0 is a deliberately synthetic dotted-name `AST_STRUCT_LITERAL` compatibility probe; I restore the checked AST before teardown. My C success/returned-record controls retain their actual public results, check owned strings/callables after environment teardown and then release their known C-owned graphs. They do not execute their declared result-producing shadows. The scalar unwind and optional-carrier controls do execute actual shadows. I read shared array71 while its environment remains live, and never read that array after teardown.

The printed counters count only the selected target callable name, not all record/string storage. Actual leak-enabled sanitizer runs separately establish the stated raw-allocation results. Call, field and conditional input exclusions are source-reviewed helper properties rather than additional native alias controls. My destructor is specific to the record/int shapes constructed here, not a universal union destructor. Failed test assertions exit the test process; AST restoration is the successful teardown path.

I retain both initial and final prior-runtime red controls. Fixture refinements add optional-carrier and returned-current-record controls, clarify route/metric labels and preserve existing controls. Both final routes still reproduce the same failures on unchanged providers. I execute44 recorded native command stages in total; all are terminal. Both final complete ownership units pass normally and with strict leak-enabled ASan/UBSan. The original ownership/REPL/entry/partial/depth/width/refusal and public temporary-array controls pass in both profiles. Original normal parser, effects and all134 evaluator methods pass; original parserSAN passes. The complete original evaluator still fails **127337 bytes /3377 allocations**, and effects still fail **2326 /67**, with no address/UB report in these qualified runs. This repair does not reduce those existing original-suite failures.

[All controller results](qualification.json) retain original600-second component deadlines, exact commands, flags, exit statuses and measured results. I copy source/provider trees independently, verify old providers before/after, and preserve source maps. My3324 checked existing tracked source inputs match the base except the two declared overlays. Both normal/SAN tracked source maps agree. Final fixture qualification uses the same unchanged profile providers with the final external C entry; the full original suites use their unchanged original entry. The original Make target deletes its successful normal evaluator/helper images; I retain their actual compile/execution logs and providers and do not claim those deleted images are archived. The external assembler capture helper keeps the original Makefile sanitizer-filtering boundary.

## My independent review and retained evidence

Actual Claude source-only reviews [6c82b0e9](review.json) and [2c216ce1](followup-review.json) find no material source correctness blocker. The first identifies missing coverage and ambiguous claims; I add private/current-record controls and retain the original critique. The follow-up accepts the final code and teardown within this fixture boundary. Neither review is native, formal or release acceptance.

My permanent archive is `/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/evidence/union-literal-inputs-1149-20261130/observations.tar.gz`: **321349600 bytes**, SHA256 `8e669902a3bcc4c143abeb64a785cd6dbea64f84289f571dbfe21af088cdb3ec`. I verify every byte of all9116 members (1583698087 raw bytes), including510 ELF objects/images:458 relocatable objects and52 linked images, not510 executables. [Seal result](seal-result.json) binds final source hashes. The previous provider archive is733dc5d4; its own earlier provider chain remains retained. I release worker130 only after all native/controllers/reviews and sealing terminate, as recorded in [my worker receipt](worker-end.json).

Broader default local/parameter/match/record/array/union/tuple/map ownership, Puck1252, source-retirement and final exact-candidate/platform/CI/documentation/presentation/publication gates stay open. No release tag or publication follows this component checkpoint.
