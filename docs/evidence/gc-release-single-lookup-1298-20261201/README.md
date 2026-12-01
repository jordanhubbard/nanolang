# My private GC lookup-reuse experiment

I tested a narrow private change to faeddf: `gc_release` consumes the successful registry lookup when unlinking a zero-reference object. The link is consumed before callbacks, allocation or recursive destruction. I preserve NULL/uninitialized/unmanaged handling, reference checks, payload/header/API/hash geometry and allocation/free/finalizer order. I leave shutdown removal unchanged. I integrate none of this source.

Actual Claude static review found no semantic blocker and requested provenance checks. `source-diff-bindings.json` verifies the original GC bytes against Git, the reviewed candidate against compiled source, and actual application of the diff against the candidate. It also hashes control inputs and actual binaries. These are source bindings, not a bit-reproducible build claim.

Both original and candidate pass focused collision head/middle/tail, singleton, retained-reference, stale/uninitialized pointer, seeded 10,000-step state-model and recursive finalizer/growth controls. Their normalized GC-source allocation/free/statistics/finalizer trace is byte-identical: 285,924 bytes, SHA-256 `020a98aee6e38384cc9f4596acba97c193d17fb07ad19c6b14d1b615733d3061`. The trace excludes forced-collision trials, which pass separately, and does not intercept allocations outside the GC compilation unit.

Original GC, parser, spread, 13-target ownership/interpreter and storage commands pass. My readback verifies all 134 interpreter methods in original order, five spread cases with unchanged counts/refusal, three storage markers, ten actual unsanitized ARM64 ELF images and equal before/after source guards at every stage.

**The original full untraced emitter setup fails:** my child reaches the unchanged ten-second shadow limit; the compiler exits 1 and produces no emitter. The outer command limit remains 300 seconds. I preserve raw failure streams and exact invocation. The actual candidate C-seed image is `e87c4ea688375f17e963f7bdd3223320f75970f738849005c0b2554795ee7dfb`. I do not repeat this unchanged gate, claim a speedup, integrate the candidate or claim strictSAN/platform/release acceptance. Issue #1298 remains open.

The existing GC remains unsynchronized; I add no concurrency guarantee. The private helper removes an internal interposable-symbol call; the review found no documented replacement contract. Collision discovery depends on actual addresses and has a theoretical bounded-search failure. Those limits do not explain away the observed release-gate failure.
