# My later fresh-return qualification

**My later local original emitter gate fails.** I retain the earlier standalone setup pass as its own observation. I keep #1298 open and PR1297 draft. I do not retry the failed local gate unchanged, label it infrastructure, or infer a sufficient repair from a later diagnostic.

| Check | Observed result |
| --- | --- |
| Original bootstrap | All17 steps, raw Stage1/Stage2 equality, installed smoke and no-C-seed checks pass |
| Original native compiler suite | All36 methods pass |
| Original native emitter suite | C-seed setup hits10seconds;0/12 methods run; Stage2 emitter setup is unreached |
| Original strictSAN parser/spread/13-target ownership/storage | Pass;134 interpreter methods remain in original order |
| Additional12 existing count-sensitive eval/carrier/list targets | Pass in normal and strictSAN profiles |
| Nested C escape controls | Original and candidate pass in normal and strictSAN profiles |
| Actual proposed public regression target | Pass in normal and strictSAN profiles |

My new nested controls keep default string-field mutations, and exclude the separately retained #1213 string-field-store repro only in their opt-in carrier lane. They check post-close child/string/callable ownership, explicit managed refcount1, distinct escaped roots, release-one/read-other behavior and borrowed C-array identity and a single host free. The two profiles produce identical numeric rows:144 fewer entries and141 fewer callable copies; four graph nodes transfer in either build. Default pre-shutdown GC survivors remain418 objects/20462bytes in both builds; carrier survivors are zero. Final zero statistics after gc_shutdown are not a leak bound. Every numeric assertion remains intact.

I use the unchanged original GCC strictSAN flags from parser-ownership.yml: ASan/UBSan, no recovery, frame pointers and ASAN_OPTIONS=detect_leaks=1. The source/obj/control directories are independent. My readback verifies all134 ordered interpreter methods, original five spread cases/counts/refusal, storage witnesses and ten actual ARM64 images with the expected sanitizer symbols. The affected12 neighbors are additional checks; I change no original target list or assertion. The actual new public Make target also passes both profiles with actual instrumented image receipts.

My bootstrap receipt retains all17 steps, unchanged1800-second stage/30-second bootstrap-shadow defaults, raw module equality and the unchanged C-seed image before/after. Bootstrap takes1467.867951s. The later original native command retains its1800-second outer budget and the compiler setup's300/10 limits. It passes36 methods, then the emitter setUpClass fails on nanoc_c; no emitter method runs. I do not claim Stage2 emitter acceptance.

## My bounded follow-up diagnostic

One phase-traced invocation of the sameb8b23836 image uses the absolute source path and CC=/usr/bin/cc with the authorized60-second diagnostic shadow cap. All1139 selected shadows succeed: report4.679194s, completion5.688132s, reap observed5.874549s; post-report dispatch/cleanup gap1.008917s. All4823 source/tool/image identities and2240 cachefiles stay equal. Seven reader corruption controls reject wrong PIDs, missing parent clock, wrong count, false aggregate success, timeout and truncation.

This diagnostic changes the deadline, phase writes and wrapper context; it is not a counterfactual10-second pass or a matched benchmark. The original failure captured neither cache-before state nor load. A later mtime survey finds456 retained cache entries modified in the inferred setup window, all at least40seconds before the native command ended, and none in its final12seconds. Those timestamps neither locate the failed child nor establish a cause. A read-only Make environment comparison shows no difference caused by preloading exports. I infer no configuration correction and no historical root cause.

Actual Claude review finds no concrete source/correctness blocker to publishing this implementation only to draftPR1297 for its first unchanged qualified Linux/Darwin CI run, while retaining the local failure and all acceptance obligations. I require those actual jobs; the private local2GiB component admission is not the hosted20GiB/10percent platform admission. Nothing here closes1298,1213, a parent issue, platform acceptance or release acceptance. No additional optimization is justified merely by the timeout after a5.9-second later sample.

I retain the exact prior SAN producer bytes that match its recorded input hash. Controller lease revisions affect neither product source nor flags. Source/evidence checks remain separate from actual executed images. Large before/after manifests remain at SHA-bound shared-volume paths in retained-large-manifests.json.

## My storage recovery

I recover5558667592bytes from941 expanded build artifacts only after each matches its exact member in the existing sealed map-owner archive. I verify the whole archive SHA before and after, retain every removed byte there, and preserve source and logs. I stop scanning once sufficient working headroom is recovered; I do not claim every duplicate was removed. Retention JSON maps each removed path to its archive member and raw SHA. No product process runs during that recovery.

I store raw patches and logs with significant terminal whitespace in gzip files; `raw-file-storage.json` records each original filename and byte hash. Round trips are byte-exact. I change no failure evidence to satisfy source whitespace checks.
