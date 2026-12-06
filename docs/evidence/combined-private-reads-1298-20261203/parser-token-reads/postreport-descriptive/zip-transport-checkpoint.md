# I validate generic held-FD ZIP transport

I implement reader_zip.py as an independent full-reader prerequisite. I take one caller-held read-only regular FD and external size/SHA, duplicate it, validate file custody and complete bytes before parsing, then independently frame bounded EOCD/ZIP64/central/local/descriptor records. I stream raw STORE/DEFLATE data with exact EOF, output, CRC and SHA checks, recheck file generation/digest and return only after my duplicate closes successfully. I preserve the caller's offset. I open no captured path, extract no member and execute no artifact code. Trusted Python/stdlib/zlib remain outside this claim.

I bound metadata before building a member table, reject conflicting names/implicit parents/modes, and require physical local regions to tile exactly. My accepted ZIP subset and refusal limits are spelled in zip-transport-plan.md and its controlling design amendment. I support signed descriptors and the explicit forced-local-ZIP64/small-central-size case; unsigned descriptors, non-ASCII paths, unrecognized methods/encryption, split disks and unsupported ZIP64 extensions refuse. I make no universal ZIP-format, syscall isolation, allocator or CPU-time claim. My source SHA is0953c558feab8821c02addbfdf77655b754fb02f2396789a5715724edb71fc64. Existing producer/reader/native/C/Puck files and the96-file/31-role producer package stay unchanged.

## My actual qualification

| Actual child | Check observations | Real original API calls | Supervised wall seconds |
| --- | ---: | ---: | ---: |
| Python3.15.2 normal | 701 | 1 | 0.765216 |
| Python3.12.3 normal | 701 | 1 | 1.015734 |
| Python3.15.2 optimized | 695 | 0 | 0.264859 |
| Python3.12.3 optimized | 695 | 0 | 0.314529 |

All four children exited0 with empty stderr, no timeout and unchanged99reviewed inputs. I made no candidate retry. Both normal runs preserve all695fixture observations and add six actual-archive checks; optimized runs use authored fixtures only. That gives2792check observations. The181invoke-based authored fixtures per mode are not my complete check count: I also test authorization, direct FD and primitive-failure interfaces. I retain every actual stdout/stderr/argv/exit/source/review receipt.

The two normal results are byte-equivalent as serialized data. They independently derive1912regular files, zero explicit directories,53implicit parents,73,371,121compressed payload bytes and404,080,109expanded bytes from the exact73,993,603-byte original archive SHAf2b8ca59e9a943d4f28d46808cb66af62fd2fce5ddd9ea76560ebcfd804cdca3. Every full(path,size,SHA) row matches the separately authored stdlib reference and prior fixed-provider table SHA17f1415a2522ba23e49650d187f900124ec7a08b40cf4bc409cc66ca42465e4a. My own canonical(path,size,SHA,directory) table SHA is96bd349714a5bdf6d7f5cfa639d8e10fb89ac72c364f1c533be67096199df7ce. The kernel contains none of these provider-specific pins, counts or prefixes.

My controls include header/disk/ZIP64/descriptor/namespace/mode/budget mutations, short/zero/overlong reads, EOF growth, FD/close/interruption failures, cap reductions without widening, physical gaps and two individually valid overlapping STORE records. A compensated DEFLATE tail admitted by stdlib ZipExtFile refuses under my raw-stream checks even with its new matching external archive digest. Source inspection plus the actual controls support this finite claim; no artifact code or native image is run.

The per-child reported real-archive wall interval includes verification, reference comparisons and result projection. Each final sampled ru_maxrss is92,332KiB; this is cumulative process high water, including startup and possible pre-exec history, sampled before final JSON publication. It is not an isolated reader allocation/heap bound or native product CPU measurement. I claim no speedup or paired comparison with ProviderBinding, which returns different data.

My [independent readback](zip-transport-ram-readback.json) passes353checks without another reader invocation. It rehashes the current/reviewed inputs, reconstructs both table digests and compressed/expanded/directory accounting, binds all three approval epochs, checks exact retired-old state and no old target output, and sums the actual counters to2. My [supplemental audit](zip-transport-postrun-audit.json) passes25checks of exact interpreter binaries/argv/flags, retained launch code/streams, real tmpfs backing and the four empty RAM residue directories. These are check observations, not a formal proof or execution census.

## My preserved refusals and storage exception

I preserve the rejected initial design and complete harness review, the corrected complete approval, the failed first disk-backed launch and the rejected/corrected RAM proposal reviews. The first disk-backed supervisor exited1 at the unchanged>1000inode scratch guard:504freeinodes and34,005,282,816available bytes, no cohort receipt and no child. My relevant read-only inventory found102useful cache files and no old observer scratch files; I removed none. Cache capacity later recorded486freeinodes at RAM preflight. I establish no cause, cleanup or capacity repair.

My separately reviewed RAM cohort uses an explicit tiny-control exception, not an implicit fallback or precedent. /dev/shm was recorded as tmpfs with65,330,184,192available bytes and15,949,799freeinodes; evidence f_favail was197,549,787at preflight. These are observations only. I retain>1000evidence/RAM-inode floors, a32MiBRAMreserve and1MiBper-authored-ZIP cap. The actual74MBarchive stays read-only on the original mounted volume. No large cache, archive copy or build output spills to the internal root disk. Future new-file collection on the original volume still requires its original capacity guard.

The corrected RAM supervisor atomically writes an explicit retired-without-candidate marker at the old supervisor's required exclusive receipt path before reserving RAM. That marker is not a successful old run. Together with old-output absence/readback and the per-child real-archive counters, it prevents these two tracked launchers from adding another authorized cohort later. It is not global execution prevention against arbitrary callers or a malicious evidence writer. No original or RAM candidate had run under a rejected harness.

zip-transport-ram-retirement-amendment.md supersedes paragraphs7/9/13of the first RAM plan and the historical proposal flags checker_inverse_exact/old_cohort_reserved. Those earlier files describe the first proposal, not current behavior. I preserve them unchanged with exact archived sources. The actual final harness additionally has the counter, atomic marker, recorded storage facts and residue inventory. I do not cite old proposal flags as current facts.

I retain a stronger cleanup successor, zip-transport-ram-cleanup-v2.py.txt. It requires fully bound restricted results approval, explicit receipt/readback pins and every reviewed source hash, then inventories only the owned0700canonical root/four empty label directories and uses rmdir only. Failure writes a refusal record and preserves residue. Cleanup waits for actual results approval; its later receipt joins custody sealing and does not imply that a reviewer saw a future action.

## My remaining contract

Only zip_transport_checked is True in the returned transport result. Trusted launch/API origin, complete reference closure, raw control/product semantics, independent full reader, native execution and release acceptance remain False. The final results review and hash seal control this checkpoint's landing; reviewed source alone never granted the runtime result.

I retain original9d/failed-provider/native-suite disposition, all55commitments33/20/1/1/allthree#1322/Puck ownership and every original assertion/deadline/fixture. Full reader steps2through5, producer/reference closure, raw six-control/product recomputation, trusted outer/job/API/CLI admission, whole-main and actual host/tool/SDK/native qualification, security/platform/release remain open. No source-host path, image, compiler, helper, native restore, hosted workflow or product ran. My next ordered work is the remaining full-reader producer/reference and raw-contract composition; transport alone does not complete it.
