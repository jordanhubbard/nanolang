# My native descendant-held writer control

I implement the held-writer prerequisite of my unchanged exit-origin contract.
I preserve its independent native parent notice, observed two-second drain
policy, 10 ms coverage, 2 ms selector ticks and absolute 300-second command bound.
I make no physical-exit, delivery-lag, cleanup-cost, CPU, speedup, original-gate,
adoption or release claim. All descriptive/interior/acceptance flags stay false.
This control runs no sampler or original product. No control restart, native
product recapture, fallback or unbounded observation loop is allowed. Only the
three explicitly declared post-cleanup observation slots below are permitted;
they observe asynchronous launchd reaping, never repeat the control.

I add only observer helper source owned_held_writer.c, built on the admitted
Darwin ARM64 host with the existing exact compiler/SDK/resource/linker flags,
preprocess/MD header closure, image/source/observer custody and bounded owned
commands. I refactor the helper build body into a fixed-name private plan:
build_helpers retains exactly its old two helpers and six commands by default;
build_held_writer uses the same body for the one new helper. prepare merges all
three helper records before retain_inputs. I verify an inverse to the old body
and preserve every original build assertion. I compile/preprocess/run no local C.
Whole-observer implementation approval still precedes any hosted use.

My C helper starts in its Popen-owned session/group and forks one child writer.
Both inherit stdout/stderr; the child closes stdin and unused internal pipe ends,
never changes session/group and never execs. The parent controls it through an
internal command/ack pipe. The child starts blocked until g, resets/unblocks
SIGALRM to default, arms a 15-second emergency alarm, acknowledges g, then pauses
while holding both inherited writer ends. That emergency is failure containment,
not a control deadline or accepted outcome. The root never individually signals
or reaps this writer. Before controlled parent exit, any C setup/protocol failure
kills/reaps only its own still-unreaped child with bounded WNOHANG cleanup.
The parent closes its unused command-read/ack-write ends after fork. The child
closes the complementary unused ends and stdin, exits immediately on EOF/short
read/non-g before startup, and closes command-read/ack-write after its g ack.
Only stdout/stderr remain held. The pre-g window is governed by root-owned-group
cleanup and the 300 s cap, not the not-yet-armed child alarm.

The helper parent emits exactly three LF-terminated typed JSON rows on stdout:
held-ready, held-started, held-parent-exit. stderr must stay empty. Ready has
exact keys event, clock, at_ns, parent, controller, writer, pgid, writer_pgid.
clock is CLOCK_MONOTONIC, PIDs are distinct positive exact integers matching
Popen/controller, and pgid==writer_pgid==Popen.pid (writer pgid read natively).
The other rows have exact keys event, clock, before_ns, after_ns. Native brackets
are nonempty and ordered, received after the matching actual one-byte g or x
controller write. Ready precedes g. The only root commands are g then x. Each
write/receipt is retained with controller before/after/received_ns, using
CLOCK_MONOTONIC; short writes, malformed/duplicate/partial/oversized/extra rows
refuse. The entire stdout is <=8192 bytes and every line <=2048 bytes.
After g acknowledgment, the root obtains a full live parent/writer native query
through the existing unchanged query_identity helper and validator. It binds
both generations and exact held helper executable path. The pre query's
outer_start is at/after g received_ns, with outer_end<=g.received_ns+100 ms.
I write x after that query and by g.received_ns+200 ms, and receive its parent-
exit marker by g.received_ns+300 ms. Then x makes the C
parent emit/flush held-parent-exit and _exit(0) without waiting for the writer.
The parent-intent row is not an exit origin or wait-status proof.

I require fresh realpath output and the prepared context before any owner.
I spawn held-parent with stdin_pipe, start_new_session and observe_exit true,
retain its actual Popen reference, and register its existing independent
CLOEXEC exit queue before any tick/reap. Only a registered queue with initial
empty poll qualifies. I arm 10 ms coverage after readiness/startup, before the
live query/x, and drain at <=2 ms ticks. I bind every row/write/clock to actual
owned capture. No ordinary reap is permitted while either pipe lacks EOF.

After x I require exactly one native NOTE_EXIT for this owned parent, by
held-parent-exit.received_ns+1 s. A missing/late notice is terminal control
refusal, not a statement about bounded kernel delivery lag. This keeps the
intended group action <=10 s after g's native after_ns, at least 5 s before
the emergency alarm. I record g_ack_ns in the final record and enforce that
margin. Early emergency writer death or reserved_group_absent is a fatal
refusal, never an alternative accepted outcome. Its
observed delivery stamp is the only relative drain origin. Before notice+2s,
I collect a second raw query with deadline=exit_notice_ns+100 ms,
outer_start>=exit_notice_ns and >=held-parent-exit.received_ns, and outer_end
<=that deadline. NOTE_EXIT may precede completed SZOMB/adoption transitions;
I do not assume or prove their ordering. An observed transition mismatch is a
recorded terminal refusal, never reinterpreted or retried. For this query, full BSD reads must show the same
unreaped parent generation in SZOMB with ppid==controller. Optional usage/path
ESRCH for the zombie is accepted only with the same strict existing negative
API rules; available Mach/path data must match the pre-generation/executable.
The same child must remain live with the pre-generation/path and adopted
ppid==1 in both BSD reads. This deliberately orphaned owned control writer is
not the cooperative target of the separate forced-sampler control.
I record a read-only getpgid(writer) bracket proving pgid==the reserved original
Popen.pid. I signal no individual PID. Source and generation evidence plus the
reserved owned leader govern group cleanup, never the adopted ppid alone.

I do not synthesize a live parent to reuse decode_unlive. I add
identity.query_header by extracting only the existing _query_parent header/
clock/owned-helper checks, preserving an exact inverse and all old validation.
New detached_identity.py validates parent-zombie/child-live and post-cleanup
absence. It leaves live/alarm binders and existing negative child semantics
unchanged. Its role decoder enforces exact schemas, full BSD136 result/generation
and SZOMB or double-ESRCH-zero absence, usage/path opaque-token/path rules, and
raw helper returncode consistency with both processes' actual API results.
Expected rc is 0 iff both roles have successful ordered clocks, both BSD reads
return136, usage.result==0, path.result>0 and path.result<capacity with a
terminated path. Otherwise rc must be2. I recompute this from raw API data,
including optional zombie usage/path failures, and refuse any mismatch.
It retains unmodified raw query bytes, actual outer/helper clocks and contexts.

All queries use the shared owner's collect_query path, with fixed labels
held-pre, held-detached and held-absence-0/1/2. Before refusal they watch
held-parent with empty stderr and drain at <=2 ms ticks. A >10 ms query spawn/
fork/drain gap is a terminal coverage refusal. After refusal/cleanup they use
failure_drain semantics and watched=() (no healthy() on the refused/forced
held row); ordinary new queries are launched outside the failure_drain scope,
which prohibits spawn, and are then drained inside a scoped failure_drain wait.
I add a narrowly separate raw-query collection mode with the same capture/
context/retention rules, without changing collect_query's default behavior.

I continue actual Pump ticks until its original _exit_budget raises the first
ExitCaptureRefusal for exactly 'I refuse expired pending pipe processing'.
The refusal must name held-parent, occur at or after notice+2s and no later
than that deadline+10 ms, with no competing earlier refusal. Both pipes still
have end None, zero/finalizer stamps None, the parent terminal_ns and
Popen.returncode remain None, and all setup/I/O/callback errors stay empty.
Full BSD SZOMB plus this owned state and the source's gated reap path establish
that the original parent was retained unreaped, not merely inferred from a
cached returncode. Earlier EOF, no notice, queue failure, another refusal,
coverage gap, cancellation or command+300s expiration fails the control.

I freeze the small pre-cleanup state, notice and immutable iteration-count
boundary before cleanup; I copy/hash the retained iteration slice only after
cleanup so that a large copy cannot delay the owned-group action. Then I require
one successful reserved-owned-group SIGKILL through Pump.kill_owned, never an
individual PID. A zombie leader lookup ESRCH may use the existing reserved-PID
fallback; an absent-group fallback or signal error refuses. Cleanup deadline is
fixed at notice+2s+5s, not sliding from retries. Expected cleanup uses one kill,
never cleanup_owned/abandon_capture. I drain in failure_drain mode without
healthy() on the intentionally refused/forced held row until both real EOFs,
successful finalizers and the original parent owned reap. Its returncode must
be exactly 0; forced_cleanup remains true and capture_complete false. Late or
missing cleanup EOF/reap is strong unresolved ownership even if later forensic
cleanup abandons capture/closes the owner. Fatal priority survives cancellation.
No qualifying original product capture/window can be built from this state.
I keep the natural notice/historical origin and every pre/post cleanup stamp.
After force, only the known forced-cleanup and missing-eligible-poll refusal
messages may be added to the one original deadline refusal; their clocks must
not precede the cleanup action. They are forensic data, not qualified coverage.

After owned parent reap I use at most three separately retained bounded raw
queries, scheduled at reap_observation_ns plus offsets 0, 100 ms and 500 ms.
Each slot starts at/after its scheduled instant and ends within 100 ms of it,
and no query/slot may extend the fixed original cleanup_deadline. I stop at the
first observed double-ESRCH absence of both original PIDs, preserving every
prior query and classification. No control/product attempt is repeated. The
parent must be fully absent in every slot (double BSD ESRCH/zero, usage
-1/ESRCH/zero tokens and path0/ESRCH/empty). The writer may be either fully
absent with the same exact shape or full-BSD SZOMB of its pre-generation and
adopted ppid1 with the strict optional usage/path checks. Helper rc is always2
because the parent APIs establish absence. A live/recycled/foreign writer or
unexplained API failure is fatal unresolved ownership; no post-reap group kill
is allowed. If writer SZOMB persists through all three slots, I record a named
held_writer_guard_inconclusive_zombie outcome: no live ownership is inferred,
no writer wait status is claimed, and all native/product admission gates stay
open. Only held_writer_guard_complete after observed absence can admit this
control at the future whole-matrix gate. I neither equate EOF with launchd reap
nor label a proved zombie as a live leak. Missing time for a required slot is
terminal refusal without widening the cleanup deadline.

My exact held_writer_guard_v1 record has keys kind, clock, parent_pid,
writer_pid, parent_generation, writer_generation, g_ack_ns, exit_notice_ns,
drain_deadline_ns, refusal_ns, cleanup_deadline_ns, cleanup_action,
reap_observation_ns, returncode, pre_cleanup, pipes, refusal_messages,
classification, absence_attempts. classification is exactly
held_writer_guard_complete or held_writer_guard_inconclusive_zombie.
absence_attempts is a nonempty list of length<=3, with exact keys label,
scheduled_ns, state, context, bytes, sha256. Labels are the consecutive fixed
held-absence-0/1/2; schedules use the fixed offsets. State is exactly absent or
writer_zombie. Context is the unchanged exact eight-key raw query context,
bytes/SHA256 match its actual retained packet, and each decoded state is
independently rederived. Only the last may be absent, ending observation early;
inconclusive requires all three writer_zombie states. All four/five/six query/
parent manifest rows are bound by role and actual status.
clock is CLOCK_MONOTONIC; PIDs and stamps are exact nonnegative integers (PIDs
positive); generation tuples are the unchanged identity reader's four tokens.
drain_deadline==notice+2s, cleanup_deadline==drain_deadline+5s;
drain_deadline<=refusal<=drain_deadline+10ms<=cleanup_deadline and
refusal<=action.monotonic_ns<=drain_deadline+10ms and
action.monotonic_ns<=reap<=cleanup_deadline.
g_ack_ns is the actual g native after_ns, and action.monotonic_ns<=g_ack_ns+10s.
returncode is exact integer0. cleanup_action has exact keys reason, group,
monotonic_ns, call_completed and optional reserved_leader_lookup_absent true;
reason is 'I exercise owned held-writer cleanup.', group/call_completed true.
pre_cleanup has exactly checked_ns, parent_returncode, terminal_ns,
stdout_end, stderr_end, stdout_zero_ns, stderr_zero_ns, stdout_processing_ns,
stderr_processing_ns and exit_refusals. checked_ns is between refusal and action;
all other scalar fields are None and exit_refusals is the actual single original
deadline refusal with message/monotonic_ns and no clock error.
pipes has exactly stdout/stderr, each with eof, first_read_zero_ns,
eof_processing_complete_ns, total_bytes, retained_bytes, raw_hex, sha256.
eof true; action<=zero<=processed<=reap; exact counts equal decoded bytes<=8192,
canonical hex and SHA256; stderr empty. stdout matches the final strict helper
protocol. refusal_messages is the actual exact typed final refusal list under
the allowed pre/post-action rule. The independent notice/registration, clocks,
iterations and protocol/query byte custody live in the separately retained
actual owner manifest and control data; no field is a caller assertion of
physical exit, group-death causation or bounded kernel lag.

I close exactly once with allow_incomplete=True on the expected terminal path,
using finish_owned(parent=None, manifest/forensic paths), with no extra kill/
cleanup/abandon there. I check/read back the actual canonical owner publication,
no pending/interruption/restoration/storage/finalization errors, exactly one
expected refused/forced held-parent and clean unforced queries
(pre0, detached0or2, one-to-three absence2), all distinct Popen-owned helpers. I rebind typed identity/argv/returncode/reap,
exit evidence, raw protocol/query digests/counts and all channels to actual
manifest/files; independently reread bounded NOFOLLOW regular single-link
streams. I recheck helper image/source/tool/SDK/provider context. Unknown output/
capture entries refuse. All ordinary or fatal failures prevent later phases.

held_writer.py defines protocol, record/lifecycle/finalized binding and an
exact held-writer-contract-binding.json verifier covering this contract and
actual approving review/invocation. All new/changed executed inputs join
RUNTIME_FILES/observer_paths and the complete before-import digest:
held_writer.py, detached_identity.py, owned_held_writer.c, amended identity.py
and native_controller.py, held-writer-contract.md, held-writer-contract-binding.json
and its actual approved review/invocation. The fixed binding-name tuple in
observer_paths must explicitly include held-writer-contract-binding.json and
retain its files and approved review/invocation hashes. Tests require each
input to be listed and refuse an altered/unbound contract/module/fixture input. Native
source/data tests use real Python owner/readers/pipe transport and modeled
Popen/queries/queues/signals, test the build/header/source inverse, exact deadline
refusal and retained-parent behavior, early EOF/wrong notice/gaps, wrong topology/
generation/absence, cleanup faults/cancellation/fatal priority, and final raw
custody tampering. No synthetic receipt qualifies a native host.

Whole-observer implementation review precedes workflow install or hosted use.
Actual same-job native held-writer, all other live/status/report/identity/alarm/
forced-sampler and kernel/CLOEXEC/race/clock/cancellation controls, fatal main,
source/tool/SDK/resource qualification, prior advisories, reviewed imports,
independent artifact reader/CLI/workflow and all original release gates remain
open. I preserve all 55 commitments and all three #1322 paths in 5.1.
