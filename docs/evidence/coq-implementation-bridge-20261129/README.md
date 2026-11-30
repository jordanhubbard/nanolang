# My first Coq/production implementation bridge

I qualify code `ae7d618cfb24c09f3cb948c50d17f51fb0fbb173` in [run46310967243](https://github.com/jordanhubbard/nanolang/actions/runs/46310967243). My [proof contract](../../../formal/Contracts.v) pins `check_scalar_equiv_preserves`: accepted closed-scalar pairs preserve every NanoCore relational result and its output environment. This is a model-level translation-validation theorem,not universal correctness of the C optimizer.

| My check | Observed result |
| --- | --- |
| Named assumption reports |47 closed under the global context; six required contracts include all five originals |
| Independent library check |13 NanoCore libraries rechecked with rocqchk;14 compiled libraries retained,including later Extract.vo |
| Actual production transformations |23 changed AST pairs accepted,from the real parser/typechecker/constant folder/exporter |
| Corrupted actual folded results |23 refused |
| Negative division/remainder model boundaries |2 refused; I do not classify C truncation as a runtime bug from this mismatch alone |
| Wrapper/domain/compatibility controls |19 pass,including exact strings/types,stuck/fuel/malformed requests,large integers and skipped-stuck-operand AND/OR |
| Freshness |All16 regenerated ML modules match versioned extraction before native linking |

I compile the reference from fresh Coq extraction and its generated interfaces. I retain the actual C producer and extracted-checker ELF64 x86-64 images,all inputs,exports,streams,statuses,proof sources,compiled libraries,interfaces and generated ML. My bounded offline inspection checks the API ZIP digest,all67 expected status/output/error conditions,47 exact closed reports,proof/ML/production-source identities and both image headers. It executes no native artifact. The first metadata inspection incorrectly expected only13 stored compiled libraries; I distinguish the14 retained files from the13 independently checked names instead of dropping Extract.vo.

The complete [artifact15330455124](https://github.com/jordanhubbard/nanolang/actions/runs/46310967243/artifacts/15330455124) is8200700 bytes,SHA256 `393fa2cc8d1f1294458bacce3509d630d8d25117ea3916975e9eaf4fa27cc52f`,410 ZIP members,retained in two parts. `receipt.json` records the exact identities,source hashes and counts. `artifact.json` and `job.json` preserve API provenance. Reassemble with `cat artifact-*.zip.part > bridge.zip`; verify that SHA before inspecting it. To reproduce the actual gate from source,run `make test-formal-bridge` with my declared native prerequisites and pinned Linux AMD64 proof container available.

I preserve three refused setup stages as compressed original job logs:9514438's new pattern-name collision,eaf3189's missing fresh-interface compilation and532541a's captured natural-successor name. I correct the extraction directive to Stdlib.succ in Coq,not by editing generated ML. My accepted log remains separate. I also refresh genuinely stale versioned evaluator output,which still evaluated both Boolean operands and omitted tuple cases; new short-circuit controls and byte-for-byte regeneration checks guard that connection.

My parser/exporter,extraction configuration,OCaml transport/libraries and host execution remain trusted. Native-natural-number mappings and mathematical versus machine integers require explicit range assumptions. The checker is fuel-bounded and incomplete; the current gate checks captured production-pass observations,not arbitrary compiler invocations. I prove no whole C compiler/VM,FFI,memory-safety,overflow or general lowering refinement here. I retain current release gates and Puck ownership of module_builder.c.

The owner retains Coq under [#1284](https://github.com/jordanhubbard/nanolang/issues/1284). Broader integer correspondence is tracked under [#1286](https://github.com/jordanhubbard/nanolang/issues/1286); representation/execution correspondence is tracked under [#1287](https://github.com/jordanhubbard/nanolang/issues/1287). Those follow-ons remain open. My implementation is reviewed in [PR1285](https://github.com/jordanhubbard/nanolang/pull/1285).
