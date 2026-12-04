# My watched-parent capture checkpoint

I opt my original compiler parent into `Pump.spawn(observe_exit=True)`. I store
its Popen, PID and spawn-return clock before constructing and storing its
independent ExitNotice, then register before pipe setup or a drain tick. A
registration failure keeps ownership and raw failure state. My other helper
captures retain their existing policy.

I record each pipe's actual first zero read before closing it, and processing
completion only after retention checks, closes and its EOF finalizer succeed.
Neither timestamp waits for the exit notice. I prevent ordinary reap until a
valid notice and both successful finalizers exist without a retained refusal.
I check actual completed timestamps as well as pending waits against notice+2s
and command-start+300s before reap. I separately check the clock after Popen.poll
returns, so a late reap cannot qualify.

I retain each iteration and native poll, enforce the requested selector limit
of2ms and native notice-poll argument0, and check10mscoverage from the actual
dispatch marker through final drain. Pre-dispatch history stays retained; the
compiler's longer setup remains under its original300second bound. Late
dispatch consumption checks the retained slice, including its preceding
iteration when dispatch falls in a gap. My builder also calls the bound v2
checker against the complete product phase rows. A slice whose first notice
has a predecessor outside that slice can conservatively refuse; I never rewrite
the historical predecessor to make it pass.

My requested-timeout records are controller attestations, not independent
measurements of native wait implementation or kernel delivery latency. My
builder requires one policy row per iteration and checks the selected policies'
limits. Native timeout and clock controls remain required.

I require explicit group cleanup for my watched parent. Cleanup permanently
refuses observation, permits terminal ownership recovery, and preserves either
the historical natural notice or unavailable. I never consume a queued event
after forced cleanup to invent an origin. Uncaught selector/tick failures retain
irreversible refusal even if subsequent drains succeed. Owner forensics and
final manifests include registration, raw polls, pipe clocks, iterations,
attestations, cleanup history and refusal state.

I retain59real-pipe/model-queue integration controls and the unchanged75Pump,
70owner,30owner/fixture and59adapter controls. All five suites pass separately
on Python3.15, Python3.12 and optimized Python3.15; outputs are byte-identical
across modes. My controls launch no process, call no native exit queue and
signal no real PID. They do exercise the actual standalone owner over modeled
Popen/queue ownership, including deferred cancellation and final custody.

I retain my independently reproduced selector-failure defect and the reviewed
pre-fix source snapshot. A second defect was exposed by the slow-finalizer
control: pending-wait validation alone allowed already-completed late pipes.
My current pre-reap timestamp checks and irreversible failed-tick handling
address both defects without changing product source or deadlines.

My final restricted source review,
`current-postreport-watched-pump-clock-fixed-1298-review.json`, approves this
partial checkpoint with no blockers; its invocation exits0without timeout and
retains unchanged before/after source hashes. I also retain both earlier
integration approvals and their source snapshots. This is source retention
approval, not whole-observer review or execution approval.

I keep the final advisories on my roadmap before native use. A simultaneous
notice-poll or queue-close cancellation and logging-clock failure can still
replace the cancellation on those inner paths, although the capture remains
refused. My tick wrapper deliberately refuses every active watched row for a
tick exception; the intended full controller watches only its original parent.
Invalid timeout arguments deliberately refuse active capture and still need a
specific watched-row control. I promise no survival of arbitrary asynchronous
exceptions; ordinary controller cancellation is deferred by OwnedPump. A
refused watched row is cleanup-only, and its eventual returncode/terminal clock
are post-cleanup data, not proof of the original natural product outcome.

My window builder produces source/data evidence. It cannot establish final
file custody before `OwnedPump.close`. The complete controller must bind the
window to that same owner's finalized manifest, require finalization_complete
and capture_complete without custody/restoration/interruption errors, and
independently bind the queried child identity. Full provider/source/image/tool/
SDK custody, native lifecycle/held-writer/queue/signal/CLOEXEC/clock controls,
complete observer implementation and its review remain required before any
workflow installation or hosted execution. No descriptive packet, physical
exit bound, cleanup cost, CPU attribution, speedup, original gate, adoption or
release is accepted here.

My product source remains9d7ce352cabbc374fae0e3d7bfbe5f21908f66c3. The failed
Darwin emitter gate, all three #1322 paths in5.1, all55release commitments and
Puck's module-builder ownership remain unchanged.
