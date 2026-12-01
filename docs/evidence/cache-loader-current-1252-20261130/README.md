# My current cache-loader baseline

Under #1252/#1053/#976 I rebuild my five original bytecode tool prerequisites from cold objects at `efe11ada00161d79e8e0d0c21fbdc7eaffdf0932` (product4b0d). On native Linux ARM64 I execute the unchanged complete42-method bytecode file once per profile. Puck's `src/module_builder.c` remains byte-identical, SHA256 `bb1485f6d941ee5357b8cb76c249e4bd6cbfca4545d6934048915c703c3325cc`; I apply no proposed repair.

| Profile | Cold build | Original42 suite |
| --- | --- | --- |
| Normal O1 | 0 /29.424s | 0 /43.839s,42pass |
| ASan/UBSan/leak detection O1 | 0 /94.102s | 1 /53.796s,41pass/one failure |
| Production O3/vectorization | 0 /60.769s | 0 /43.765s,42pass |

The current sanitizer failure is precisely the original `damage=directory` cache case: ASan rejects allocation `0x8000000000000000` at `load_hash_cache`, module_builder.c:516, before the expected foreign-support refusal. Its later directory prior-output/recovery assertions and the following legacy/malformed-context subcases do not execute in that failing method. Normal/O3 execute all original cases. I retain the full failed stream and all original assertions,25-second compile/10-second execution/default10-second shadow limits,600-second component supervisor, strict nonrecovering sanitizer flags and `ASAN_OPTIONS=detect_leaks=1`.

All4060 exported canonical inputs match Git and remain unchanged in each profile. Five actual ARM64 ELF tools per profile match before/after hashes and sanitizer markers. [Readback](aggregate-readback.json), per-profile commands/images/environment and the [baseline capsule](baseline-receipt.json) bind these observations. I use transient systemd scopes to contain detached process groups; original test fixture cleanup removes some per-case files, so I claim retention of the actual five tools and available outputs rather than those deleted files. Operator library context is recorded by hash; this local baseline does not qualify Darwin or a hermetic provider closure.

My first post-build inventory wrongly expected an extra `nanoc-ffi` alias absent from the original five requested targets. I retain that controller refusal, keep the successful cold build and execute only the previously unstarted suite after correcting the inventory. No product test is retried for green.

I reread and verify the permanent197348352-byte archive, SHA256 `f58fb43af7634813e01a6946a1982b7dc3a53ebcecdea9fc9a8ed7ea4d92c2aa`, all13647 logical members/819372880rawbytes/699 logical ELF objects-images, at `/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/evidence/cache-loader-current-1252-20261130/observations.tar.gz`. All local commands and sealing terminate before worker149 is released. Integrity verification accepts the retained baseline; loader repair acceptance remains false.

Puck retains implementation ownership. My separately reviewed source-only proposal is in [the owner handoff](https://github.com/jordanhubbard/nanolang/issues/1252#issuecomment-7295149050). Current full sanitizer repair, original cache/native/capture/platform acceptance and all5.1 gates remain required.
