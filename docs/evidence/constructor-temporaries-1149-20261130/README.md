# My constructor and match temporary checkpoint

I qualify a narrow Linux ARM64 correction against pushed base `a270463bf105da1975822ebabfe4134775b3ed8d`. My ordinary struct constructor already copies nested record/string/callable fields. I retire only its completed direct `AST_STRUCT_LITERAL` inputs after that copy, including initialized inputs on handler return or field-context refusal. I leave identifier/call inputs and borrowed array/union/tuple fields alone. I also retire the fresh match-payload template after `env_define_var` copies it. Existing private carrier guards prevent double reclamation.

My new permanent cases extend `test-eval-record-binding-ownership` without changing its earlier cases. I check literal/identifier inputs, exact callable balance, both C-visible nested child generations around shadow global replay, and an initialized nested literal followed by a handler return. Both normal and strict real ASan/UBSan with leak detection pass, together with Stage1 and the full existing shadow-array/public-call controls. These controls preserve the original C-caller nested-record lifetime; I do not broaden environment teardown.

My corrected baseline deliberately fails callable balance:14 allocations/12 releases. Its LeakSanitizer terminal reports426 bytes/14 allocations. I preserve the earlier fixture refusal and its correction in [my fixture note](fixture-correction.md); its counts are not interchangeable with the corrected test or original-suite counts. No original method, assertion, source string, flag, deadline or provider is changed.

| Unchanged original method or target | Base a270 | Corrected runtime |
| --- | --- | --- |
| partial literal method, SAN |2145 bytes/63 allocations |1899/54 |
| higher-order method, SAN |0/0 |0/0 |
| expression-order method, SAN |569/16 |427/13 |
| other nine effect methods, SAN |0/0 |0/0 |
| full effects target, SAN |2714/79 |2326/67 |
| full evaluator target, SAN |5251/135 |4653/117 |

The base results are retained in [my preceding checkpoint](../effect-leak-localization-20261130/README.md). The two predicted reductions246/9 and142/3 are now actual original-method observations. All normal original slices, full parser/effects/evaluator targets pass on the corrected production source. The corrected fixture alone is subsequently relinked on that same production/provider tree; I do not rerun unchanged passing original normal targets. The real SAN parser passes. Full effects and evaluator SAN still fail; I preserve those original terminals and do not claim full release acceptance. No ASan UAF or UBSan runtime error is reported by these runs.

Actual installed Claude reviews `4c5aa665-acd4-49de-8537-44c0abb9ad90` and `1e6b64ce-5929-4ea1-a902-2fdac4535980` find no blocking source defect. They are source reviews, separate from native results. New cases do not separately instrument the unchecked byte-context refusal or private carrier branch. Original expression-order methods exercise match binding; I add no new callable-rich match fixture here. Spread overrides, union constructors and broader popped-binding ownership remain outside this correction.

My permanent archive is:

`/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/evidence/constructor-temporaries-1149-20261130/observations.tar.gz`

It is226148185 bytes, SHA256 `6331a48398b154719559f4a46b5fe5c6da26103f66bee6717a33b4aa05699e12`, with141 members,1056156865 uncompressed bytes and45 actual ARM64 ELF images. My [manifest](manifest.json) records every member and native image. My executed [sealer](seal.py) compares every selected base source blob with Git, verifies the exact initial/corrected overlay maps, confirms that only the fixture changes between those phases and only `src/eval.c` distinguishes baseline/candidate product sources, then rereads every archive member and checks its byte count/hash. The archive retains controllers, full streams, source archive/maps, overlays, failed and successful actual images, initial fixture refusal and lossless Claude reviews. The original external assembler-capture helper deliberately filters sanitizer flags; this does not make it an instrumented tool host.

My remaining supported failures include popped local/parameter/match record and union bindings. I do not recursively free escaped or borrowed values to make a counter green. #1149/#1266/#976 stay open. Puck retains #1252 and `src/module_builder.c`. This prototype is not canonically integrated, tagged or released; all original source/platform/publication gates remain mandatory.
