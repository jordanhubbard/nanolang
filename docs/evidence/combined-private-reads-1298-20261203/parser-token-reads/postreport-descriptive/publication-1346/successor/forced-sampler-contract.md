# My owned sampler timeout control

I refine only my approved design's forced-sampler control. I leave the strict
positive sample/status/report and negative death-control contracts unchanged.
I run no product here. My expected forced sampler never becomes an observation.
All descriptive, interior, CPU/cleanup cost, speedup, original-gate, adoption and
release flags remain false. The result also fixes
attach_or_suspension_established=False and kill_causation_established=False. No retry, deadline extension or fallback is allowed.

I admit the prepared context and require a fresh absolute realpath output parent
before creating any owner or process. I use my known live owned_fixture under
its Popen-owned parent, default-handler policy, startup acknowledgment, armed
10 ms root-parent coverage, and full live pre-query. No timer is armed in the
target. I start exactly one `/usr/bin/sample CHILD 1 10 -file REPORT` through
the existing shared start_sample with its unchanged argv, 8192-byte stream caps,
pre-spawn start and finalizer-before-ordinary-reap policy. The product launcher,
collector, strict status validator and death-control behavior remain unchanged.

This control deliberately fixes its deadline at sample_start + 250 ms. This is
an owned control timeout, not a change to the product's 1800 ms sample budget or
300/10-second compiler policy. Its cleanup deadline is that fixed deadline plus
500 ms, not a sliding clock. I require the sampler to remain unreaped through
the control deadline. Natural/early completion refuses this control. While
waiting I continuously drain all owned pipes and preserve 10 ms root coverage.
Before forcing I require empty sampler stdout and stderr exactly equal to the
first complete line of the pre-bound singular strict expected status, derived
from this actual argv. Partial, extra, unknown or overflowing bytes refuse.
This proves a known startup message, not attach success or actual sampling.
After spawn I collect one fresh native live same-generation mid-query, starting
at or after spawn return and ending within 100 ms of that return and before the
250 ms control deadline. Failure of any condition prevents product admission.

At the deadline, after one final pre-kill drain and exact first-line check,
I take refusal_ns directly from the controller's CLOCK_MONOTONIC clock. This
controller-side stamp appears in the forced record only: I do not call
_retain_exit_exception or add a sampler exit_refusals entry on this expected
path. The row's exit_refusals must stay empty. Observation remains refused. The only expected
forced action is exactly one explicit owned-group SIGKILL for the unreaped,
reserved sampler leader using the existing Pump.kill_owned. I require the
original leader pgid and a completed signal call, with no absent-group fallback
or error. I require pump.kill_owned to return True, pump.done('sample') false immediately
before it, both channels end None with no zero-read or finalizer stamp before
it, and exactly one completed action. I require that action's timestamp
>= refusal_ns >= control_deadline
and <= each pipe's first_read_zero_ns <= eof_processing_complete_ns <=
the owned sampler reap <= cleanup_deadline. These observed orderings and
returncode -9 do not prove physical kill causation against an external actor;
kill_causation_established stays false. The sampler must terminate
with Popen returncode exactly -9, fully drain both capped pipes to real EOF,
and finish both finalizers before its recorded reap. Missing/late EOF, capture
error, another forced action, cancellation or another exit status refuses.
I never SIGCONT, signal or reap the monitored target child from Python.

I use a dedicated deadline-draining loop that returns at the 250 ms deadline
without an expected timeout exception; io.wait_for cannot implement that wait.
Each tick timeout is at most 2 ms. Before killing I run healthy for fixture and
sample, allowing sampler stderr only. I require the exact first line by the
deadline, with no extension/retry if it is late. In particular a first line arriving too late for the required
startup-before-mid-query and spawn-return+100 ms mid-query endpoint refuses
with no extension or retry. I test that ordering. After killing I exclude sample
from healthy (forced_actions is expected) and service the fixture while draining
to sampler done or the fixed cleanup deadline. The expected path uses one
kill_owned and never cleanup_owned/abandon_capture. Failure cleanup cannot pass
the control. Root coverage stays armed through post-query, heartbeat and x/r/q
until the fixture parent exits; a gap above 10 ms refuses.

After sampler reap I issue a native query whose outer_start is at or after the
sampler terminal_ns observation and whose outer_end is <= terminal_ns+100 ms. It must
show the same parent/child generation and path, full live BSD/usage reads,
parent chain intact and child status SRUN or SSLEEP, never SSTOP or SZOMB.
I then write the session's only heartbeat command at or after post-query
outer_end. Both its native before/after bracket and the controller received_ns
must lie in [post.outer_end, post.outer_end+100 ms], with native after <= received.
The actual h write's before/after stamps lie between that post end and receipt. This supplies child progress after
sampler removal and rejects a remaining Mach/thread suspension even if BSD
alone did not show SSTOP. The pre-query outer_start through post-query outer_end must be
<= 2 seconds. I then request child exit, original fixture-parent reap status 0
and clean finish. A target/fixture/query forced action, or failure to make
progress, refuses and prevents every later control/product phase. Failure
cleanup may signal only owned control groups; it cannot make the control pass.
The original compiler is never present in this control.

My distinct exact forced_control_sampler_v1 record has only these keys: kind,
clock, label, sampler_pid, target_pid, argv, sample_start_ns,
control_deadline_ns, refusal_ns, cleanup_deadline_ns,
sampler_reap_observation_ns, returncode, forced_cleanup, forced_actions,
pipes, startup, strict_refusal_text. startup has exactly observed_ns,
stdout_bytes, stdout_sha256, stderr_bytes and stderr_sha256: an exact controller
clock stamp after spawn return and before mid-query outer_start, stdout size 0
and SHA256(empty), stderr length/hash exactly the first complete expected line.
It is captured from actual buffers after a drain. The final pre-kill check
repeats the same empty stdout and exact first-line stderr requirement; refusal_ns
follows that check. The final bytes must extend this initial prefix. clock is CLOCK_MONOTONIC; label is sample; PIDs are
distinct positive exact integers; argv is the fixed six-string command. All
clock values are exact nonnegative integers and obey the fixed bounds above.
returncode is exact integer -9; forced_cleanup is true. forced_actions is a
single-element list of the actual action, whose exact keys are reason, group,
monotonic_ns and call_completed: reason is the fixed string
'I exercise owned sampler timeout cleanup.', group and call_completed are true.
The actual row must have owned_session, cleanup_decided, forced_cleanup and
reap_after_finalizers true, no setup/I/O/callback/exit errors, and both capped
retentions complete. I expect capture_complete false specifically because the
sampler was forced; all other rows must have capture_complete true.
pipes has exactly stdout and stderr; each pipe has exactly eof,
first_read_zero_ns, eof_processing_complete_ns, total_bytes, retained_bytes,
raw_hex and sha256, with the same typed/canonical/count/hash/8192-byte and
start < zero <= finalizer <= reap rules as my strict sampler record. Final stdout is empty. Final stderr must be a byte-prefix of the entire
unchanged status.expected_stderr(argv), at least as long as its first complete
line, and must extend the recorded startup bytes. Unknown or late diagnostic
bytes refuse even if within the cap. Partial allowed suffixes are only prefixes
of those pre-bound strict bytes; they establish no attach or duration.
I validate forced raw custody first, then call the unchanged strict
record_from_row on the actual row and require its StatusRefusal. No other
exception is an expected refusal; no relaxed arguments or alternate spelling
are allowed. strict_refusal_text must equal exactly
'I refuse a failed, signaled or forced sampler.'. Another refusal cause fails
the control; errored/malformed raw rows must fail before the strict call. A strict success
refuses this control. The positive validator must reject the forced kind.

I add forced_sampler.bind_lifecycle, leaving both existing lifecycle binders
unchanged. It binds three independently retained pre/mid/post live queries,
matching controller/parent/child/path and generations, with three distinct
query helper PIDs. It binds known live readiness, pre end <= sample start <=
spawn return <= startup.observed <= mid outer start < mid end <= spawn return
+100 ms and mid end < control deadline. It checks the post and 2-second bounds
above against actual sampler terminal_ns, never a physical-exit claim. The
ordered actual protocol writes and command receipts must be exactly g,h,x,r,q,
with one h only, no timer/alarm/nonfatal/zombie/absence commands or queries.
It checks the fresh h write/native/controller receipt bounds, then h receipt
<= x write/request <= nested child exit note <= x acknowledgment <= r start
< r end <= q request < fixture-parent terminal. It requires actual original
parent reap status 0 and clean_finish(...,0), and validates the same native
NOTE_EXIT fields/order as the fixture protocol. All timestamps use the shared
CLOCK_MONOTONIC domain. The complete protocol is rebound to retained bytes.

After the original fixture parent finishes, the expected terminal path calls
owner.close(allow_incomplete=True, manifest_path=...) exactly once, through the
existing finish_owned terminal path, then reads back its actual publication.
The default close must raise for this expected forced sampler and is not the
expected path. Failure/fallback cleanup or another close cannot pass the control.
forced_sampler.bind_finalized receives the actual owner, actual manifest and
canonical owner IO module, and calls check_owner_manifest(require_published=True).
It explicitly requires owner._owner_closed true and no pending signal,
controller_owner.interrupted false, handler_restoration_errors empty,
finalization_complete true, and actual manifest storage published without error.
It rechecks capture_complete true on every non-sampler row, callback_errors
empty on every row including sample, and capture_complete false on sample alone.
It must not treat allow_incomplete=True as an exemption from these gates.
I test default close raising on the forced row, and refusal after an actual
allow-incomplete close with pending cancellation, reported restoration error
or a dirty non-sampler query. Cancellation keeps its stronger owner exception
semantics rather than becoming ordinary control refusal. I select exactly one sampler manifest entry and rebind exact typed PID,
argv, returncode/reap, expected forced actions and forced capture classification.
The cached row must have owned_session, cleanup_decided and
reap_after_finalizers true; these fields do not appear in the manifest. I bind
the sampler manifest's exit_observation exactly to pump.exit_evidence(row),
with forced_cleanup true and exit_refusals empty. I bind all pipe
counts/EOF/finalizer fields and file paths/hashes to the record,
and independently reread bounded NOFOLLOW regular single-link stream files,
including empty stdout, with stable metadata and exact bytes. I rederive the
record from the actual row too. Every non-sampler owned process must be clean,
natural exit 0 and unforced. I bind the fixture protocol and all query raw-byte
custody and recheck image/source/tool/SDK/provider context. Primary errors,
cancellation and unresolved ownership preserve their existing strong semantics;
the future main must hard-exit on unresolved ownership and start no later phase.

I retain the report only as forensic output. Before sampler launch it must be
absent. After sampler reap, either it is explicitly absent, rechecked after
final owner close, or it is a regular single-link file of size 0..MAX_REPORT.
An empty/partial forced report grants no grammar or stack acceptance. A new
forced-only report custodian pins its descriptor/metadata after sampler reap,
reads/hashes after the fixture parent ends, and reopens/rechecks after final
owner close. Replaced, late-created, symlinked, nonregular, oversized or changed
files refuse. Existing open_regular and positive/death ReportFile paths remain
byte-for-byte unchanged. ForcedReportFile uses its own O_NOFOLLOW|O_NONBLOCK|
O_CLOEXEC open, S_ISREG/nlink1/size0..MAX_REPORT checks; ENOENT after a present
lexists check refuses rather than becoming absence. Final output entries must
be exactly capture/, manifest.json and optional sample.txt; capture entries
must be exactly the two channel files for each manifest label. Unknown entries
refuse rather than being silently packaged.
I may share the existing exact retained-stream validation body between death
and forced binders, preserving the death binder's metadata/clean gates and
refusal behavior; an inverse/source check must demonstrate that refactor.

Missing EOF at the fixed cleanup deadline is a fatal unresolved-ownership
condition, including a possible writer that escaped the original group. I
retain a strong owner.UnclosedOwnership (or subclass) and original cause even
if later failure cleanup abandons capture or closes the owner. The future main
must hard-exit and prohibit another phase. I cannot establish escaped process
absence; failure cleanup is forensic only, never control acceptance.

My new forced_sampler.py defines verify_binding, record_from_row,
bind_lifecycle and bind_finalized. Its forced-sampler-contract-binding.json
pins this contract and actual approving review/invocation under BINDING_SHA.
I add these and any shared sampler_custody.py to native_controller.RUNTIME_FILES
and observer_paths and the eventual complete pre-import digest. I bind this contract's exact bytes and actual approving review/invocation before
this new path can run. I require source/data tests through the real Python owner,
protocol, retained-file readers and pipe transport, with native Popen/queries/
queues/signals modeled. I test early completion, unknown/late prefix, stopped,
orphaned or recycled target, failed heartbeat, wrong or delayed kill/reap,
overflow, retained-file and manifest tampering, stale/empty/replaced/late report,
cancellation and fatal ownership behavior. These tests qualify no native host.

Whole-observer implementation review precedes workflow install or hosted use.
Actual same-job live sample/report/exact status, owned zombie/absence, wrong
parent/path/generation, nonfatal policy, default-alarm death, forced sampler,
held writer and kernel/clock/CLOEXEC/cancellation controls remain mandatory,
as do source/tool/SDK/resource qualification, realpath entry, fatal main,
reviewed bytes before import, complete import closure and independent artifact
reader. I preserve all 55 commitments and all three #1322 paths in 5.1.
