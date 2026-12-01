# My Clang fatal-child observation

At PR1297 source9192e280998, hosted qualification46518826132 completes four original profiles successfully: GCC normal/SAN, Clang normal and Darwin normal. Clang SAN passes both original parser steps and the ownership units, then fails the original full interpreter `!truncated` assertion in the deliberate-fatal match. I do not label it infrastructure or rerun unchanged code for a green result.

## My actual failure evidence

I retain the original job metadata/log and complete official failed ZIP:51411826bytes, SHA256934e6f98a6e9067268e4e59e6b0d23e7a3b58ff10be0d42f7a053939c34e8083. Its API digest and every ZIP member CRC pass; my adjacent manifest hashes all17 members. It records source9192 and the actual failed interpreter log. The old artifact selection omits `tests/test_eval` and `tests/test_eval_match_miss_child`. I cannot retrospectively inspect that hosted child's stderr or image and do not claim its exact allocation count or cause.

A fresh local Linux ARM64 Clang18 build of the unchanged9192 source independently fails the same original assertion. Direct execution of its actual retained child prints the intended diagnostic, then LeakSanitizer reports **2206bytes/26 allocations**, all token storage from `tokenize`/`create_token`. I retain its complete streams, original parent/helper images, source and providers. The symbolizer also prints a local libcurl version warning; I retain it and assign no product defect from that warning.

## My correction and controls

After parsing and function registration, the AST owns its copied names. I release the consumed tokens before the existing terminal call. Removing only the added comment/free call recovers every original test byte: all Nano source strings, assertions,134 registrations/order,512-byte diagnostic/status contract and600-second command budgets remain exact. I add no suppression, keep-alive root, `atexit` retention or altered exit routine.

Corrected full original134-method Clang ASan/UBSan/leakSAN completes with its final marker and exit0. GCC normal and strict leakSAN full runs also pass, followed by all five original parser-ownership cases. I remove the duplicate identical parser-builder rule from the canonical merge; its existing rule and all registered cases remain.

The corrected real child emits exactly the original62-byte diagnostic and exits1. A focused observer executes the unchanged original parent assertion method and passes. I then compile a separate same-profile child that loses123bytes, prints the expected diagnostic and exits1. Direct execution genuinely reports123bytes/oneallocation; the unchanged original parent method fails `!truncated`. I restore the real child afterward. These controls demonstrate cleanup and retain the original ability to refuse sanitizer contamination; none is a substitute for the full suite.

Actual installed Claude reviewaf6a7a0c accepts the narrow correction after tracing parser copies and token teardown. It reports no production-source change and leaves its whole-journal source approval intact. I retain its process-exit lifetime caveat without adding roots or a new hypothetical gate. Its review is source-only; my native observations are separate. Corrected hosted x86/Darwin qualification remains pending and cannot be inferred from local ARM execution.

## My retained artifact boundary

I add `tests/test_eval` and `tests/test_eval_match_miss_child` to future artifact selection. The original recipe removes them after success and leaves them after failure; I preserve that behavior. The workflow's five original profiles/timeouts and every existing step remain identical apart from those two added upload paths. My structural/shell checks pass. The original failed upload remains incomplete for those images; I grant no retroactive acceptance.

My verified permanent archive is `/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/evidence/clang-fatal-child-1149-20261130/observations.tar.gz`: **403431889bytes**, SHA256c6cbf06fd95da461255ae025c2ac6695f05cdabfb329c315a17ff238b86bb145, all13260 logical members/651 logical ELF objects and images/1891339479 raw bytes. I retain the whole official failed ZIP within it. Duplicate contents use verified backward tar hardlinks; symlinks become exact target bytes. Existing GCC providers are copied independently from the preceding verified journal archive; the Clang build starts from an exact Git source export. Successful original full-suite cleanup removes its final parent/helper; my explicit original-failure and focused-control images remain retained.

All local builds, controls, review and sealing terminate under renewed worker145, explicitly released afterward. Puck1252, approved33/20/1/1 scope and future formal backlog1286/1287 remain unchanged. Canonical integration, corrected exact-platform/full-source/corpus/retirement/M7/final-candidate/CI/docs/presentation/publication gates remain open. I close no parent and publish no tag.
