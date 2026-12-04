# My wrong-parent and nonfatal-handler control source

I continue #1298 from `60d086eccc6f21d4aed8f7afe727baf9b12cbe8b` on my existing
work branch. My product source remains `9d7ce352cabbc374fae0e3d7bfbe5f21908f66c3`.
I implement two remaining controls from my approved diagnostic design in
`native_controller.py`. I expose no CLI and install no workflow.

For wrong parent, I start two separately owned live fixture parents and their
children. I validate each real query under its own parent before collecting an
unchanged query for parent A and child B. My ordinary identity validator must
refuse specifically at the child's first BSD parent chain. I additionally
validate both full child BSD reads, usage, exact path and generation under B,
the parent generation under A, and all nested query clocks. Fresh positive
queries for each original pair must retain their generations afterward. I do
not manufacture a wrong parent by rewriting packet bytes or expected context.

For my known nonfatal fixture, I start its child, collect a live reference, arm
the single timer, request and receive the handler acknowledgment, obtain a
heartbeat, and collect another live same-generation query. My fixture policy
reader must refuse this known non-default handler. I do not infer arbitrary
installed handlers from process APIs. This control does not use the sampler.
My actual mid-sample default-SIGALRM control remains unimplemented.

I ask each original fixture parent to observe exit, reap and finish. My shared
owner retains each query's raw bytes and digest, fixture protocol bytes,
independent parent exit notices, clean capture and published manifest. I check
image custody after finalization and the prepared context around each control.
Failure preserves the primary exception, cleanup paths and final manifest;
interruption and unresolved ownership retain their stronger owner semantics.
Neither control starts a product attempt or grants native acceptance.

My pipe-model suite executes the new orchestration through real identity,
protocol, owner, retained-file and publication readers. It supplies modeled
Popen processes, native packets, PID signals and a separate event queue for
each parent. The prepared context is stubbed. I model short mixed reads,
inconsistent second-BSD ownership, missing handler acknowledgment, a stopped
post-query child, a changed generation, cancellation at the stored-Popen
boundary and manifest-readback failure. Each failure must preserve its intended
cause, close the actual owner, reap every modeled process, retain final custody
and prevent the final context gate. This is source/data coverage only.

My [retained replay](native-identity-replay.json) records 60 passing runs and
3,576 source/data checks across Python 3.15, Python 3.12 and optimized
Python 3.15. All three outputs match byte for byte for each suite. My new
control suite contributes 133 named checks per mode. This includes exact
command-pipe writes; the count describes the modeled execution, not distinct
native scenarios. I freeze and verify the tested source and retained outputs.

My [actual component review](current-postreport-native-identity-controls-1298-review.json)
approves this delta without blocking findings. The reviewer ran no tests and
reviewed neither the whole main nor native execution. My [checkpoint
receipt](native-identity-checkpoint.json) binds the review, invocation, replay
and current source. I retain its advisories as unfinished integration work:

- My two new controls register independent exit notices but do not arm exit
  coverage. Their `independent_parent_exit` values establish registration and
  notice custody only. They cannot qualify a 10 ms exit window. My future
  reader must reject these values as window evidence, or I must implement and
  qualify coverage before claiming it.
- I must expose the mixed-query digest, derived generations and brackets in
  returned data, and derive any unchanged-byte claim from finalized retained
  custody. The current constant `raw_query_rewritten=False` is no independent
  custody evidence. Artifact readback must rederive the mixed-query facts.
- I must explicitly establish the genuine nonfatal ready fields before its
  expected policy refusal and test malformed policy inputs. The policy reader
  is not yet wired into product admission; it currently consumes ready rows
  already checked by my fixture protocol.
- A failed final prepared-context check currently occurs after owner closure
  and outside the cleanup-attachment guard, as in my earlier live control.
  I must attach its manifest and cleanup custody in the full controller.
- I pin the private `_query_parent` signature through this actual mixed-query
  pipe-model call. A future refactor must preserve that dependency or expose
  a public foreign-child decoder.
- My models still need mixed-generation and bracket drift, wrong-parent post
  generation drift, helper exit 2, unrelated first-BSD failure beyond short
  read, and an invalid protocol acknowledgment. My injected acknowledgment
  exception is a write-seam failure. I must assert the complete launched
  executable set; the current sampler-negative assertion is weaker.

These advisories remain gates before native use. My source approval does not
resolve them or replace complete-controller review.

I keep the original product 300/10-second limits and diagnostic
100/1800/100-millisecond, two-second and 10-millisecond policies unchanged.
All descriptive, interior, cost, CPU, speedup, original-gate, adoption and release
acceptance flags remain false. Same-job native controls, actual helper/SDK/tool
qualification, the mid-window alarm and sampler-timeout controls, held writer,
kernel races/cancellation/clock coverage, standalone fatal main, reviewed bytes
before imports, independent artifact reader and whole-observer review remain
open. Whole-main implementation approval must precede hosted execution.

All three #1322 paths remain in 5.1, and all 55 commitments remain unchanged.
Puck retains `src/module_builder.c`; I change no product C, NanoLang, Make or
test input. My original Darwin emitter gate remains failed.
