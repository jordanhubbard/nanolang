# My held-writer control source checkpoint

I continue #1298 from `0bd876e73ad6a0b1c3a4e1ead247c53749c15985`. My product
source remains `9d7ce352cabbc374fae0e3d7bfbe5f21908f66c3`. I compile or preprocess
no local C and run no native product, fixture, identity helper or sampler.
I expose no CLI and install no workflow. This partial observer component
establishes no platform, original emitter, adoption or release acceptance.

My [contract](held-writer-contract.md), [implementation clarifications](held-writer-clarifications.md)
and [public-tick clarification](held-writer-tick-clarification.md) have actual
restricted design reviews. I retain the rejected original contract and review.
The corrections account for asynchronous adopted-writer reaping, NOTE_EXIT
preceding zombie/adoption visibility, and exact runtime/baseline input custody.
The later clarification preserves both original public Pump.tick refusal
entries: the deadline refusal and its retained wrapper exception. I change no
Pump behavior or deadline to make the control pass.

My additive C fixture forks a writer in its owned parent's group. Its parent
accepts g/x, emits exact bounded readiness/start/exit receipts and exits 0
without reaping the writer on the expected path. The writer retains stdout and
stderr, closes unused internal descriptors and waits under a default unblocked
15-second emergency alarm. I claim no guaranteed five-second alarm margin:
the root enforces its group action within ten seconds of the g acknowledgment.
The C source has only received static review; its actual ABI/build/runtime
behavior remains unqualified.

`held_writer_control` retains the original Popen parent unreaped, arms independent
exit coverage and collects a live pre-query. After x and independent NOTE_EXIT,
one raw query must show the same-generation zombie parent still owned by the
root and the same-generation live writer adopted by PID 1. I require the writer's
PGID to match the reserved original group. A transition mismatch refuses without
retry; I infer no kernel delivery bound from my scheduling preconditions.

The actual public tick must reach the original notice-relative two-second
drain refusal with both pipes open, no EOF/finalizer/reap stamps and exactly the
two approved refusal entries. No identity helper remains active at that tick.
I freeze those facts, require one completed owned-group cleanup action within
10 ms of the deadline, then require real EOF/finalizers and parent reap status 0
within notice+7 seconds. Reserved-leader lookup ESRCH is allowed; absent-group
signaling and ambiguous writer group ownership remain strongly fatal. Forced
capture remains incomplete and never qualifies as an ordinary observation.

After parent reap I use at most three raw queries at offsets 0, 100 and 500 ms,
each finishing within 100 ms of its slot and the same fixed cleanup deadline.
Every query must show the parent absent. I stop at full writer absence; three
full same-generation adopted writer zombies produce the separate inconclusive
classification. Live, recycled, mixed SZOMB/ESRCH or unexplained API results
refuse. This bounded observation schedule does not restart a control.

My typed guard binds original notice, refusal, one group action, both retained
streams and EOF/finalizer/reap clocks. Lifecycle binding rederives raw query
states, topology/generation, protocol writes/receipts, exact slot timing and
10 ms coverage. Final binding uses the concrete closed owner, published manifest,
exact process set and clean ordinary query rows, then independently rereads
bounded regular single-link raw capture files. Expected finalization closes once
with allow_incomplete=True and issues no additional cleanup. Missing cleanup
EOF or abandoned parent capture retains HeldWriterUnresolved with owner, original
cause and final forensic manifest, even after cancellation or failure cleanup.
The future main must terminate immediately and start no later phase.

My first actual implementation review rejects two source paths. I preserve its
[review](current-postreport-held-writer-implementation-1298-review.json) and
[exact rejected source](held-implementation-rejected-source.json), including
its original 87-run replay. The C exit bracket originally used adjacent clock
reads and could have equal stamps. I now bound repeated reads to 1,024 attempts
until strictly later, leaving the first read after x; exhaustion exits 2. My
modeled equal-stamp packet refuses through the real protocol callback/public tick
and emits no guard. No actual clock-resolution guarantee follows.

Group-action exceptions and a False result now retain HeldWriterUnresolved.
Any held-parent channel end other than EOF preserves fatal missing-EOF priority
after cleanup. My EPERM and changed-group controls retain original causes and
both forensic action records even when later failure cleanup succeeds and closes
the owner. They remain strongly fatal; only the expected path requires exactly
one action. A modeled read_pipe EIO retains an actual read_failed channel and
strong fatal classification. I do not turn successful later cleanup into an
accepted control.

I also bind retained registration outcome, empty initial poll, CLOEXEC,
registration timing and singular native exit delivery. Four full-body corruptions
refuse those guards. Freeze and initial refusal shapes validate before indexing.
Static text checks exercise alarm-before-ack, descriptor-close order and absence
of session/group mutation or exec. These checks do not preprocess C.

I extract the identity header checks without relaxing the original live-parent
validator. The default query collector retains its original path; only the new
post-refusal collector wraps its wait in failure_drain, after launch. I preserve
the original two-helper builder behind its default wrapper, add a separate held
helper plan and merge it before retained-input capture. My data suite reconstructs
the entire original identity and native-controller files and original collector/build function bodies
byte for byte. [Actual Git source verification](held-pre-source-verification.json)
checks all three before-snapshots and ten untouched runtime files; product and
Puck source pins remain unchanged.

My full-body controls use real Python pipes, owner, public Pump.tick, readers
and publication with modeled Popen, queries, signals and kernel queue. Prepared
context is stubbed. They cover full absence at each slot, three-zombie
inconclusive, reserved-leader ESRCH, notice/EOF/topology/generation/group/reap/
coverage failures, live/mixed post-cleanup packets, missing cleanup EOF with
and without cancellation, query/protocol custody changes and pending-close
interruption. They assert no Popen.poll before the explicit group action and
exactly one expected close with no extra cleanup. My data/build suite adds raw
API/type refusals, binding corruption and actual prepare/retention flow over
mocked admission and synthetic dependency/Mach-O output. It preprocesses and
compiles no C. Counts include repeated modeled writes, not distinct native cases.

My [retained replay](native-held-replay.json) contains 87 passing runs and
7,824 checks across 29 suites on Python 3.15, Python 3.12 and optimized
Python 3.15. Each suite emits identical bytes in all three modes. My new
held-writer body suite has 313 named checks per mode; its data/build/inverse
companion has 83. I also include the original 83 identity checks per mode.
All replayed source hashes remain unchanged and retained output digests verify.

My [actual corrected partial source review](current-postreport-held-writer-implementation-fixed-1298-review.json)
approves retention with no blocking findings. It executes nothing. My
[checkpoint receipt](native-held-checkpoint.json) binds that review, source hashes
and replay. The review receipts compare endpoint hashes. While the corrected
review ran, I briefly added output references to the rejected-source metadata
and restored its exact bytes; I changed no executable source or tests. I retain
that note and the exact original changed-suite outputs in
[separate output custody](held-rejected-output-custody.json).

The final review also requires a precise inverse-tail assertion before native
use: the current inverse removes the held-definition suffix but does not detect
unrelated appended code there. My static C checks must reject comment/dead-token
matches and explicitly bind default SIGALRM, alarm, acknowledgment and printing
the later_ns result. I must add a stdout read_failed case alongside stderr.
I record these as native-admission gates; the current C source has static
approval but its text regression checks need that additional coverage.

Before native use I still require dedicated extra/reordered refusal, late/overrun/
insufficient-time slot, absence-helper stderr/returncode, malformed/duplicate
protocol and late-notice controls. The C helper currently fails closed after
two seconds waiting for pre-g/g/x bytes; that stricter local policy is not in
the immutable bound contract. I keep its reconciliation through actual design
review open, rather than rewriting the approved bytes. My roadmap records these
remaining integration gates.

I retain all native kernel/CLOEXEC/clock/race/cancellation qualification,
same-job source/tool/SDK/resource admission, standalone fatal main and reviewed
import closure, independent artifact reader, CLI/workflow and whole-observer
implementation review gates. Partial source approval grants no hosted execution.
All 55 commitments and all three #1322 paths remain in 5.1. My original failed
Darwin emitter gate is unchanged; every observation/cost/speedup/adoption/release
acceptance flag remains false.
