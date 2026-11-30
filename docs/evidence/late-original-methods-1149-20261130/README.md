# My independently isolated later evaluator methods

I retain six unchanged original methods from prototype7f1dbab5295. Every method completes its original assertions normally and under strict leak-enabled ASan/UBSan; the sanitizer processes then fail with the actual leaks below. No address/undefined-behavior error is reported. The driver only selects a method and unbuffers its completion marker. I change no fixture, assertion, loop count, profile or600-second component limit.

| My original method | Leaked bytes | Allocations |
| --- | ---: | ---: |
| record_literal_copy_and_escape |110370|2681|
| record_string_local_lifetime |25149|909|
| empty_array_aliases |20895|525|
| record_call_and_list_escape |4309|109|
| record_alias_across_direct_calls |1152|27|
| union_with_data |539|19|

These are independent failing observations, not repairs. In the full target some deep stacks lack a test frame: the isolated empty-array and call/list totals include258/6 and387/9 absent from their method-attributed full-target groups. I do not change stack depth or attribute this difference to a product regression.

Actual [Claude source audit df29a5cd](../fresh-child-1149-20261130/late-ownership-review.json) distinguishes the C-owned returned Box graphs from genuine local, parameter, copy and array leaks. The local-string and empty-array Nano functions return scalars; their storage failures are production-owned. No measured C-cleanup share or universal returned-value destructor is established yet. I next qualify the existing fresh-literal cleanup pattern on spread override inputs, then separately measure test-owned returned graph cleanup. I preserve C-caller nested-record/array lifetimes, identifier/call/borrowed inputs and the private-carrier opt-in boundary.

My source/native guards reread both previously qualified source maps and all actual object/library inputs before and after these14 commands against archivee508eb659bf6e70e42f5576d07dfb000af226cebcbeafdd23f6ab35e4cb0786f. My new permanent9689784-byte archive SHA256 `af5090a92db79464ea3ca546e580316cdba25bc2b7b65f23e72c867862a25970` preserves both actual ARM64 observers, exact original source and driver, argv and streams: all58 members/50538415 raw bytes reread and hash verified. Native work and sealing finish under worker122, explicitly released afterward.

My full original SAN failure remains170924/4486 on the prototype and221992/5893 on canonical harness-only source. These component observations replace neither full acceptance nor final platform/publication gates. All parent issues remain open.
