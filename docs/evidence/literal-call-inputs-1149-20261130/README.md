# My ordinary record-literal call input checkpoint

I qualify a five-line evaluator correction against pushed base374fca371cb2e40deabc4bc1487ce2976ec0d540. After a normal user-function parameter binding actually copies a fresh record literal, I retire the literal input with my existing guarded cleanup. I preserve borrowed bindings, identifiers, call results and private-carrier-owned records. Tracing consumes the input before this copy; later call-argument release touches callable values only. Async, extern/builtin and function-expression dispatch return through other paths and are not covered by this hook. I do not retire the parameter binding itself.

I separately fix two C test omissions: the fresh scalar Point and scalar tuple returned to the C caller. Those results are explicitly owned by that caller and released after the original assertions. My [input check](original-input-preservation.json) confirms every original C string token and assertion line is unchanged. The original full target, method selection, recipes, flags and limits remain. I do not change its union or HashMap tests; those return scalars and their internal objects remain product failures.

| Original full evaluator SAN comparison | Leaked bytes/allocations |
| --- | --- |
| Pushed base, original test cleanup |4653/117 |
| Same production, two explicit C-result cleanups |4451/112 |
| Corrected production, same explicit C cleanup |4189/106 |

Both predicted contributions are measured:202/5 is C-owned result cleanup, and262/6 is the production input-lifetime correction. The former is not a production ownership improvement. The old terminal is retained in [my preceding receipt](../constructor-temporaries-1149-20261130/README.md).

My new permanent C-boundary regression returns the actual parameter record inside a tuple. Its C caller reads and releases both after environment teardown. It checks ordinary source-literal input copying, escaped parameter liveness, independent public C input and a synthetic runtime borrowed descriptor with exact single cleanup when the return aliases that input. Meaningful source shadows are declared; this fixture tests the named functions directly through C calls so each returned allocation has a C owner, rather than discarding it inside a shadow body. The borrowed descriptor is a C runtime control, not source borrow admission. Original full `test_eval_live_record_receiver` separately exercises the corrected path through actual ordinary shadow execution.

The permanent regression fails on prior production with a callback-balance refusal and213 bytes/seven LeakSanitizer allocations; both corrected normal and strict real ASan/UBSan+leak profiles pass. Those figures concern a different record shape and metadata counters and are not interchangeable with the262/6 original-suite delta. Both corrected profiles pass Stage1 and all existing mandatory shadow-array/record/public-entry controls, plus original parser/effects/evaluator targets normally. Real SAN parser passes. Effects remain2326/67, with original slices1899/54 and427/13; higher-order and nine-method controls remain0/0. Full evaluator remains4189/106. I preserve every failing terminal and claim no full sanitizer or release acceptance.

Actual Claude reviews5327b1a7-9e93-4e35-8b9c-69124a599982 and6dbc0b5f-0e9f-4e1b-9164-21f0297346fa read source only. The first blocks my invalid list fixture; I preserve its compile refusal and later source-admission refusal. Two separately labelled typecheck-only fixture probes are not product qualification. The final tuple fixture removes that list assumption and receives no blocking finding. The default fixture keeps records alive through the existing C return graph; private-carrier export is not the explanation for its default-mode behavior. My final native runs, rather than source review, establish the observed outcomes.

I retain a236610942-byte native archive at:

`/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/evidence/literal-call-inputs-1149-20261130/observations.tar.gz`

SHA256 `8ff011a19c97aafe97dc634159b01f1dc49b2966a5036d52f4085541bff518aa`;158 members,1106923740 uncompressed bytes and48 actual ARM64 ELF images, including refused-fixture/probe images. My [sealer](seal.py) independently compares all selected base Git blobs, exact phase overlays and unchanged before/after maps, then rereads every archived member and verifies its byte count/hash. Final baseline/candidate differ only by `src/eval.c` in product inputs. The original external assembler-capture helper retains its deliberate unsanitized profile.

I physically retain all exact final and refused-fixture source overlays in the separate138764-byte `source-overlays.tar.gz`, SHA256 `18d8d2c47205489be147de3002a19dc30beb4458354d11260fd78c5dbbcd7c07`, beside the native archive. Its seven members and actual reread checks are bound by [the overlay descriptor](source-overlays.json) and [executed helper](seal-source-overlays.py). Combined with the Git base archive, these preserve the source bytes, not only overlay hashes.

My remaining full-suite stacks attribute852/6 to local HashMaps,393/9 to the live-record method,541/21 to lexical-match controls and77/3 to the union method, in addition to the separately isolated2326/67 effect cases. These are stack attributions, not separate isolated native runs. I file the local HashMap defect as#1295 under#1053/#1149; arbitrary VAL_INT values do not grant pointer ownership. Popped record/union lifetimes, source constructor paths not covered here and all current release gates remain open. Puck retains#1252/src/module_builder.c. This Linux ARM64 prototype is unmerged and is not the accepted canonical platform source94e6c9fef2a.
