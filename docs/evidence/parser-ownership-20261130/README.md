# My parser ownership checkpoint

Under #1149/#1290/#976 I repair owned parser allocations on successful spread teardown and syntax refusal. My retained 46,137,468-byte archive contains 564 members and nine actual Linux ARM64 ELF images, including both original native-FFI fixtures. I retain exact source, every build/execution stream, failed admissions, guards and actual Claude reviews. This checkpoint does not accept the full evaluator sanitizer gate or release.

At parent `fe48b364b43`, all five isolated spread controls fail under leak-enabled ASan/UBSan: identifier 197bytes/2allocations, nested spread 647/7, call operand 423/4, 128 repetitions 25216/256 and malformed missing brace 197/2. The parser owns `spread_source` but omits it from ordinary struct-literal AST teardown and missing-brace cleanup. Two cleanup calls repair these paths. Both ordinary O2 and leak-enabled sanitizer O1 profiles pass all five controls with shape/refusal assertions intact. The simple identifier is the exact 197-byte/two-allocation class in the retained original effect expression-order failure.

The original full parser target then exposes a separate 560-byte/six-allocation refusal leak. I reproduce the same full target on immutable prior `bbff85ada64`, with genuine Stage 1 prerequisites. Its parser and original parser-test Git blobs match the parent. The traces identify a partial block statement, parameter names and borrow/type metadata, and an unpublished selective-import symbol. I release initialized block children, zero parameter entries before partial construction, share the existing signature-alias-aware parameter destructor across successful AST and failed function/parameter paths, and free the current import symbol on alias refusal.

The final complete original `test-parser` target passes in both profiles, including actual Stage 1 C compiler/FFI-bindgen prerequisites, all original methods/refusal assertions and the terminal `All parser tests passed` record. My isolated five-case fixture also passes after this second correction. I change no original parser, evaluator, effect or ownership test selection or assertion. The new target remains build-only; its retained controller actually runs all five cases per profile.

## My observer admissions

The first incremental normal rerun never reaches parser tests: Stage 1 links a shared static library left instrumented by the preceding sanitizer profile and fails on unresolved ASan symbols. I retain the full linker failure and matching product-source guard. This is a demonstrated observer output-isolation failure, not evidence that parser cleanup failed.

I copy byte-matched sources into separate profile directories, preserving every original target and prerequisite. The first copied normal full evaluator then reaches the original `ffi_loader_open("eval_abi", "obj/test_interpreter_ffi_native.so")` assertion and fails because that path is relative to the new source directory. I retain this failure too. I add a profile-local `obj` symlink to the actual isolated object directory, preserving the original fixture path and assertion. Final admission records bind each resolved fixture path and hash to its actual retained ELF image. The ordinary fixture has no sanitizer markers; the sanitizer fixture has both ASan and UBSan markers.

Earlier root-only custom-OBJ evaluator runs did not independently bind that hardcoded FFI load path to the newly built fixture. Their recorded functional results and leaks remain historical observations; I do not retroactively grant fresh-FFI-provider acceptance. The final profile copies fix this admission gap. I preserve failed attempts and run the corrected selection once per profile, without changing deadlines or assertions to obtain a pass.

## My final observations

Both admitted profiles pass the complete original parser, 21 default/private ownership records, REPL512, seven older escape cases, seven public-entry/reentry cases and eleven partial/callback cases. Normal complete original evaluator and effect/handler targets pass. Sanitizer effect/handler still **fails with 2,826bytes/83allocations**, and full evaluator still **fails with 5,548bytes/147allocations**. Both totals decrease by exactly197bytes/twoallocations from the parent. I retain both actual final failed executables. I claim the measured reduction, not complete leak freedom or identical remaining frames.

Actual Claude review `21ff0004-af55-44ea-8c62-9395abfbd0ab` finds no concrete defect in the spread correction or the subsequent refusal cleanup. It checks exclusive parser ownership and the parameter signature/TypeInfo alias guard. Adjacent malformed-lambda/return-annotation and transformation-clone concerns remain unproven source hypotheses, not new accepted failures or automatically added release requirements. Passing tests and source review are bounded evidence, not formal proof.

My nine images are the failing spread executable, final ordinary/sanitizer spread executables, prior/intermediate failed parser executables, final failed effect/evaluator executables and ordinary/sanitizer native-FFI shared libraries. Successful full parser recipes remove their test executable as originally written; I retain their complete original commands, prerequisites, output and source guards without claiming those removed bytes. Other control images likewise have build/result/stream records rather than retained image bytes here.

My reader binds all product sources to prior `bbff85ada64`, parent `fe48b364b43`, the intermediate spread-only parser and the final parser overlay. Each admitted profile source snapshot matches the final measured inputs. Host dependencies are fingerprinted, not hermetic; frozen worker records grant no authority. My approved55-commitment/33-20-1-1 delivery plan and future formal1286/1287 placement remain unchanged. Puck retains #1252.

```sh
python3 docs/evidence/parser-ownership-20261130/verify.py --check-current
```

The reader and changed-manifest/changed-part/changed-current-source refusal controls must pass. #1290 remains open for canonical parser-only integration and its exact-source qualification. #1149/#1053/#976 retain their complete original/platform/candidate/publication requirements; canonical integration remains `bbff85ada64` at this checkpoint. #1266 acceptance remains open.
