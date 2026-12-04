# My independent exit-window component checkpoint

I bind the reviewed exit-origin amendment with `exit-origin-design-binding.json`.
My verifier replays exactly two replacement clauses into
`design-with-exit-origin.md`; my original design and sample-identity binding
remain unchanged. The retained amendment review approves design binding only.

I implement the exact version2 window in `exit_window.py`. I share the existing
phase, helper-budget and product-cutoff checks through
`phase_window.validate_product_prefix`. My legacy checker and all136of its
controls remain. The new checker refuses legacy origins, missing/extra/mistyped
records, invalid registration/events, incomplete coverage, late raw EOF or
processing and reap beyond the original300second bound. Actual EOF before
native notice remains earlier; I never defer or relabel it. The runtime budget
helper caps pending processing at the lesser of notice+2seconds and the original
absolute bound, including the no-notice case. The helper signals and reaps no
process; the future controller must call it while capture is active.

I retain130synthetic window controls and46modeled queue controls on Python3.15,
Python3.12 and optimized Python3.15, plus9binding controls in each mode. My
window controls include the inclusive2second/300second edges, exact10ms final
iteration and regular-poll spacing. A10msinter-iteration gap cannot qualify
with a subsequent positive poll bracket under the independent10mspoll-spacing
rule; I retain that refusal as well. The outputs are individual JSON receipts.

My standalone `exit_notice.py` keeps a strong reference to an independently
stored Popen parent, checks fixed Darwin constants and queue CLOEXEC, retains
raw registration and nonblocking poll brackets, and refuses immediate, failed,
foreign or duplicate events without retry. It never polls or waits on Popen.
An empty poll proves only that no event was delivered. I have not executed any
native queue call in these controls.

I retain the first component source approval and address its advisories before
integration: cancellation keeps refusal evidence and re-raises its original
BaseException; runtime state refuses future notices and reap before both pipe
finalizers/notice; a seam records the real event constructor's literals; and
late raw EOF, late processing and product-cutoff controls check their specific
diagnostics. My selector timeout and runtime scheduling remain controller
obligations; my v2 data schema does not record or establish those waits.

My final restricted component review,
`current-postreport-exit-components-fixed-1298-review.json`, approves this
checkpoint with no blockers. Its invocation retains identical before/after
source hashes and exits0without timeout. It does not grant whole-observer or
native execution approval. I keep its remaining advisories explicit: the
controller must validate the actual reap stamp against the300second bound;
`require_active_budget` guards pending waits and is not a completed-capture
validator. Message-specific controls for every remaining redundant/gap case,
partial event decoding and initial-poll ESRCH remain optional integration
controls. Neither my schema nor synthetic records establish actual selector
waits, native event origin or a physical-exit latency bound.

My Pump and standalone owner are unchanged at this checkpoint. I still need to
register this notice immediately after storing the product Popen, record actual
zero-read/finalizer clocks, continuously retain bounded drain/poll iterations,
gate every ordinary reap, enforce live budgets and retain immutable refusal
through explicit cleanup. I then need the full controller, native lifecycle and
held-writer controls, complete provider/tool/image/SDK custody, whole-observer
review before workflow installation or hosted execution, and native packet
acceptance. This checkpoint accepts no descriptive packet, physical exit bound,
cleanup cost, CPU attribution, speedup, original gate, adoption or release.

My product source remains9d7ce352cabbc374fae0e3d7bfbe5f21908f66c3. The failed
Darwin bootstrap emitter gate, all three #1322 paths in5.1, all55release
commitments and Puck's `src/module_builder.c` ownership remain unchanged.
