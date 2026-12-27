# I reconcile required reconstruction acceptance against actual producer paths

I record this read-only inventory at9b8667ae9 under #999. My scope authority is `RELEASE_5.1_SCOPE.md`: row9538 preserves verified ownership through module/linker/reconstruction/shipped translators; row10409 recovers structured if/while/return. The historical numbers are identifiers, not current file offsets. `RELEASE_5.1_STATUS.md` still marks both unclosed. Issue999 requires an explicit producer/ownership map, exact identities, once-only evaluation, structured source and atomic refusal; it forbids substituting a VM/goto dispatcher. It does not add original-shadow recovery.

I distinguish three things: implemented bounded behavior, an actual accepted-source gap, and a profile boundary that still needs an explicit release disposition. No unsupported opcode alone creates a new requirement. Conversely, a refusal is not successful reconstruction of an already accepted source path. I do not infer unrestricted CFG, recursion, arbitrary generic specialization or every possible signature from the broad row wording.

## I retain implemented bounded acceptance

| Existing family | Reconstruction/evidence checkpoint | Remaining qualification |
| --- | --- | --- |
| Exact scalar signatures, direct calls, if/while/return, including loop-body returns | `NANOISA_SCALAR_RECONSTRUCTION.md`, its arithmetic/rotation/comparison contracts, `evidence/reconstruction-loop-returns-20261018` | Exact candidate/platform gates; broader producer paths are not implied by scalar success. |
| Resource locals, once-only consuming calls/results, VOID calls/ASSERT, branches and carried-owner loops | Owned local/calls/branches/loops/VOID contracts and aggregate receipts | Full ownership row is not closed by those slices. |
| INT/BOOL resources with mixed/depth-three consuming children | Mixed/depth-three contracts and `owned-depth-three-aggregate-20261019` | Explicit shape/depth and resource-only descriptor envelope retained. |
| Shared/exclusive helper leaves, extracted children and exact three-reference calls | Shared/exclusive/extracted/multi contracts and aggregate receipts | Helper CFG, other signatures and other scalar tags are not automatically admitted. |
| Three disjoint nested projections and two shared alias paths | Nested/shared path contracts; root reports fresh shared/nested/golden24 methods352.096s | Root retains the exact aggregate receipt; component evidence is not substituted for it. |
| Shared observation/wrapping pretests and exact one v2[2,2,1] reference-call pretest | Observation/wrapping contracts;9b receipt has actual128/31 anchor,120/29 early-return tree and21 old neighbors174.118s |9b integration/fresh aggregate gate pending at this inventory; root has a frozen compiler bootstrap. |

## I inventory actual accepted-source families still outside, or not yet reconciled with, reconstruction

The positive source gate is `tests/test_source_borrow_emission.py`. Its seed/emitter/Stage1/Stage2 comparisons, verifier execution, VM/native checks and retained logs establish producer paths; they do not themselves establish reconstruction. I group related paths so that closeout is not an indefinite sequence of untracked examples.

| Producer family and concrete anchor | Current reconstruction mismatch or unresolved mapping | Evidence/disposition |
| --- | --- | --- |
| Shared helper diamond on one nested path: `source_borrow_control_shared.nano` | Prior9b refuses v2 arity1 and helper branches. The reviewed shared-control component now admits only exact one-shared-path total forward diamonds, with inline caller ADD; retained unchanged-anchor products measure101/5 and shadow60/5. | Existing `test_control_flow_preserves_exact_joins_and_effects`, paired-source.log line8. Component qualification is retained; fresh integration/platform gates remain separate. See `NANOISA_OWNED_SHARED_CONTROL_DESIGN.md`. |
| Exclusive helper structured control/returns: `source_borrow_control_flow.nano`, `source_borrow_returns.nano` | Helper loops/branches/returns and single-path capability profile are excluded. This is more than the preceding shared-only diamond. | Same control gate plus `test_return_paths_preserve_ownership_and_fallthrough`, paired-source.log line40. Map as one helper-control family before claiming broader recovery. |
| Explicit break/continue/range and owner reassignment: `source_borrow_loop_exits.nano`, `source_borrow_range_for.nano`, `source_borrow_resource_paths.nano` variants | Current loop grammar retains one unconditional backedge and exact carried owner identities/used destinations. It does not establish arbitrary break/continue targets or reuse of consumed slots. Some lowered range cases may already fit; no blanket claim of rejection. | Positive tests `test_loop_exits_preserve_exact_owners_and_innermost_targets`, `test_range_for_preserves_bounds_scope_and_exact_edges`, `test_consumed_owner_reassignment_preserves_paths_and_names`; retained paired-source.log lines3/18/36. Needs per-family lowering/admission map, not inferred general CFG widening. |
| Borrowed helper owns independent local resources: `source_borrow_helper_owners.nano` | Current helper whitelist has no OWN_PACK/MOVE/UNPACK. | `test_helper_owned_locals_preserve_formals_and_shadows`, paired-source.log line13. Actual owned-helper composition, not reference escape authority. |
| String-bearing resources/scalar forwarding and observable printing: unchanged `examples/language/nl_affine_resource_demo.nano` | Owned facts/layout/scalar gates currently admit INT/BOOL fields, not STRING; PRINT/PRINTLN are absent from the owned reconstruction grammar. | `test_owned_string_unchanged_affine_example`, exact-byte/forward/order controls; paired-source.log lines25–28; `NANOISA_OWNED_STRING_FIELDS.md` and source string contract. Concrete producer family, not an arbitrary untyped heap extension. |
| FLOAT locals inside owned/unsafe control paths | Owned reconstruction local declarations remain INT/BOOL/resource-only. | `test_float_local_unsafe_original_pattern` and its control cases; `NANOISA_OWNED_FLOAT_LOCALS_UNSAFE.md` retains54 GCC tests, five focused Clang tests and six runtime targets with initial failures. This is local binary64 storage, not FLOAT resource-field admission. |
| Temporary owned arguments, transitive wrappers and nested owner results | Consuming reconstruction already handles some nested layouts/calls. I have not established which unchanged fixtures now fit; original examples also combine STRING/printing, empty resources or other independently excluded forms. I must not label every wrapper a new missing implementation without exact facts. | `test_temporary_owner_actuals_preserve_order_and_roots` and retained paired-source.log; `NANOISA_SOURCE_TRANSITIVE_OWNED_WRAPPERS.md`/`evidence/source-transitive-owned-wrappers.md`; nested-owner-result source gate. This row is an acceptance-map audit, not authorization for a new profile. |
| Broader parameter cardinalities and repeated CALL_REF conditions | Exact existing source gates include multiple parameters, while new9b source controls actually execute two calls per pretest before reconstruction refusal. | These are real accepted cases, but current profiles deliberately bound cardinality/count. Release must explicitly reconcile those bounds; the broad row alone does not require limitless arity or all graphs. |

The table records known accepted-source families and honest unknowns. It is not proof that these are the only possible unrepresented source programs. It is a finite starting inventory tied to the existing producer suite; closing #999 needs an explicit disposition for each row, not a declaration that all unsupported APIs are mandatory.

## I keep separate obligations separate

- The scalar reconstruction contract explicitly retains full high-level roundtrip, other producer families, remaining arithmetic, host imports and frontend facts as parent obligations. I cannot silently demote those sentences. Where they map to services/imports/metadata already owned by other release issues, closeout must link their exact accepted transport/reconstruction contract rather than duplicate work or infer execution from declarations.
- Ownership versions/layouts, canonical assembly/binary transport and verifier-first admission are mandatory authority boundaries. Metadata-only effect/service declarations do not establish executable source support and therefore do not alone justify a new reconstruction implementation slice.
- Original mandatory-shadow recovery is not a new #999 gate. Generated consistency shadows and independently specified semantic oracles remain distinct; checker-proved helper coverage is not claimed.
- The128-local cap, two-function borrowed profile, path/depth bounds, literal witness limits and target-specific output refusals are explicit contracts. The9b130/155 and c76 repeated-MUL157 cases remain honest refusals, not completed roundtrips. Scope reconciliation must decide which existing required anchors must fit; merely raising every bound is not a completion strategy.
- Exact release-candidate Linux/Darwin generation, canonical VM/C equivalence and hosted gates remain pending independently of local component tests. Optional LLVM/Wasm and deferred GPU work remain outside the5.1 required gate as explicitly demoted in the scope document.

I recommend reviewing the finite family map first, then the single-shared-path/helper-diamond contract. I make no implementation or closeout claim in this design-only checkpoint.

## I retain the later aggregate checkpoints

The table above is my historical 9b8667ae9 inventory. Subsequent combined 282d7a9f1 qualification completes the bounded shared-control and call-pretest rows locally; the exclusive-control aggregate passes sixteen methods, and consumed-owner reassignment now passes fifteen aggregate methods through NanoVirt and both fresh stages. I retain `evidence/checked-field-write-bootstrap-20261019/`, `evidence/owned-exclusive-control-aggregate-20261019/` and `evidence/owned-reassignment-aggregate-20261019/`. This supersedes those specific implementation gaps, while keeping exact platform qualification separate. The break/continue/range part of the combined row, STRING/printing, FLOAT local control and other unresolved producer-family mappings still require their own explicit dispositions. I do not treat those remaining rows as completed by reassignment.

The later structured loop-exit aggregate now passes nineteen methods through NanoVirt and both fresh282d stages, including the unchanged break/continue/range anchors and old byte controls. I retain `evidence/owned-loop-exits-aggregate-20261019/`. This completes that bounded part of the historical combined row locally; exact platform qualification remains separate. I clarify the next unchanged string-print demo has an INT resource field: its concrete missing reconstruction path is STRING parameter/literal forwarding and PRINT/PRINTLN alongside owner/VOID calls, not evidence that this demo requires STRING resource fields. FLOAT-local and helper-owned composition rows remain independently open.

## Later STRING forwarding/output qualification

The bounded immutable STRING parameter/literal and PRINT/PRINTLN slice now
qualifies the unchanged nl_affine_resource_demo ordinary and independent
original-shadow executables. The resource retains its INT field; this does not
claim STRING resource fields or mutable STRING locals/results. The
[aggregate receipt](evidence/owned-string-reconstruction-aggregate-20261019/README.md)
records fourteen passing methods through seed and both installed stages. FLOAT
locals and independently owned locals inside borrowed helpers remain separate
required composition work; exact platform gates and full #999 stay open.

## Later FLOAT and helper-local composition qualification

The exact FLOAT local/unsafe anchor now passes fresh3446 bootstrap plus16 FLOAT/STRING aggregate methods; see `evidence/owned-float-reconstruction-aggregate-20261019/`. Finite literal transport and arithmetic remain distinct from intentionally refused nonfinite owned Nano literal output. The two-formal helper-local component passes18 aggregate methods, and the single-exclusive former-refusal composition integrates at765a698d4 with seven aggregate methods39.911s, actual127/29 and consistency-shadow60/29. See `evidence/owned-helper-local-reconstruction-20261019/` and `evidence/single-exclusive-helper-reconstruction-20261019/`. These supersede those specific historical gaps without closing full #999 or platform qualification.

The existing accepted Empty{} source is a concrete next finite baseline: current facts/analyzer require nonempty layouts. Temporary arguments, transitive wrappers and nested results still need exact unchanged qualification mapping; ordinary wrapper spelling is not a missing authority claim because current producers retain transitive resource authority03. Eight borrowed formals, repeated reference-call pretests, consuming FLOAT loop exits and explicit target refusals remain separate scope/disposition boundaries; I do not silently promote every unsupported profile into a new implementation requirement.


Current borrowed-empty checkpoint (`b160fde5a`): the previously accepted independent Empty{} local beside one nonempty exclusive helper now qualifies all six aggregate methods in38.645s. Ordinary30/12, original-shadow29/12 and generated-shadow18/12 counts preserve exact nominal identity and consumption; swapped layout order, strict ISO C, all-three producer/native paths, actual128/estimated129 atomic refusal and transport independence pass. Receipt: `evidence/borrowed-empty-local-aggregate-20261020/`. This supersedes the concrete borrowed-empty refusal, without admitting arbitrary empty borrowed signatures/layout graphs. The historical required anchors now have bounded local implementations; wrapper original-producer/original-shadow evidence still needs explicit reconciliation and exact hosted candidate gates remain open.


Current wrapper evidence completion: `evidence/owned-wrapper-complete-20261020/` closes the preceding seed-original-only qualification limit. All three unchanged temporary-argument/transitive-wrapper/nested-result methods pass60.842s, with all three current original producers plus separately pinned C-hosted original-shadow inputs, both reconstructed outputs, exact observable byte order and all-three regenerated VM/native paths. No admission change is needed. Together with consuming FLOAT exits, borrowed FLOAT locals, double-call/loop-first pretests and borrowed empty locals, the finite mapped accepted anchors now have local qualification. Explicit arity/depth/local/work/literal-output bounds remain contracts, not claims of unrestricted source coverage; exact final-candidate hosted gates and issue acceptance remain open.

## I map the reconstruction and transport checks to v5.2.0

I use [my delivery plan](RELEASE_DELIVERY_PLAN.md) for rows 10409 and 9538.
My #1756 receipts qualify the seven reconstruction targets on fresh Ubuntu and
Darwin generations at the repaired shared pin `71f0b215b24f` and separately
at the PR #1720 merge checkout `4d2b34469989`. Each leg passes 334 methods
and nine provider checks. These are historical checkout pins.
[Shared Ubuntu](https://github.com/jordanhubbard/nanolang/actions/runs/51446030746/artifacts/17719587825) ·
[Shared Darwin](https://github.com/jordanhubbard/nanolang/actions/runs/51446030746/artifacts/17721371090) ·
[Integrated Ubuntu](https://github.com/jordanhubbard/nanolang/actions/runs/51028468169/artifacts/17546127156) ·
[Integrated Darwin](https://github.com/jordanhubbard/nanolang/actions/runs/51028468169/artifacts/17547890788)

| Required path | My reconstruction and transport checks | My open gate |
| --- | --- | --- |
| 10409 closed scalar source with a nested return inside a pretest loop | My `test_pretest_return_from_actual_source_producers` checks byte-identical canonical dump and assembly, a retained backedge and an in-loop return. It compares the original VM run with sanitized reconstructed C and reconstructed NanoLang on the C seed and both self-hosted stages. My assembled terminal-body and graph-refusal controls remain in the same suite. | I require paired qualification of this test on the exact candidate under M3.2. [#1849](https://github.com/jordanhubbard/nanolang/issues/1849) tracks my distinct accepted-source gap for ordinary scalar formals, which my self-hosted producer can serialize as unknown tags. |
| 10409 and 9538 bounded owning, borrowed and composed source | My owned suites retain the families and bounds above. `test_actual_producers_preserve_nominal_moves_fields_and_snapshots` checks exact layout identities, resource authority bytes and moves in the rebuilt module. `test_corrupt_ownership_and_regions_preserve_prior_output` exercises both source publishers on corrupt authority, nominal and lifetime inputs. The #1756 paired receipts include the module-derived owned matrix. | I require the exact candidate with the original owned selections and paired platforms under M3.2. |
| 9538 ownership and verifier profiles through linked and translated consumers | My `test_ownership_contracts` and `test_verifier_profiles` cover bounded transport, execution and refusal. My original verifier authorizes resource and region facts before source emission. Advisory names and frontend metadata carry no ownership authority. | I require linked-consumer and shipped-translator transport under M3.3 with #998, #1001 and #1142, including the downstream File and pure-translator dispositions named in the plan. |
