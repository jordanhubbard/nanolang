# My owned sampler timeout control

I refine only my approved design's forced-sampler control. I leave the strict
positive sample/status/report and negative death-control contracts unchanged.
I run no product here. My expected forced sampler never becomes an observation.
All descriptive, interior, CPU/cleanup cost, speedup, original-gate, adoption and
release flags remain false. No retry, deadline extension or fallback is allowed.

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

At the deadline I record observation refusal before cleanup. The only expected
forced action is exactly one explicit owned-group SIGKILL for the unreaped,
reserved sampler leader using the existing Pump.kill_owned. I require the
original leader pgid and a completed signal call, with no absent-group fallback
or error. I require that action's timestamp >= refusal_ns >= control_deadline
and <= the owned sampler reap <= cleanup_deadline. The sampler must terminate
with Popen returncode exactly -9, fully drain both capped pipes to real EOF,
and finish both finalizers before its recorded reap. Missing/late EOF, capture
error, another forced action, cancellation or another exit status refuses.
I never SIGCONT, signal or reap the monitored target child from Python.

After sampler reap I issue a native query within 100 ms of that reap. It must
show the same parent/child generation and path, full live BSD/usage reads,
parent chain intact and child status SRUN or SSLEEP, never SSTOP or SZOMB.
I then issue a fresh heartbeat command and require its acknowledged child
response within 100 ms of the query end. This supplies child progress after
sampler removal and rejects a remaining Mach/thread suspension even if BSD
alone did not show SSTOP. The pre-query start through post-query end must be
<= 2 seconds. I then request child exit, original fixture-parent reap status 0
and clean finish. A target/fixture/query forced action, or failure to make
progress, refuses and prevents every later control/product phase. Failure
cleanup may signal only owned control groups; it cannot make the control pass.
The original compiler is never present in this control.

My distinct exact forced_control_sampler_v1 record has only these keys: kind,
clock, label, sampler_pid, target_pid, argv, sample_start_ns,
control_deadline_ns, refusal_ns, cleanup_deadline_ns,
sampler_reap_observation_ns, returncode, forced_cleanup, forced_actions,
pipes, strict_refusal_text. clock is CLOCK_MONOTONIC; label is sample; PIDs are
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
start < zero <= finalizer <= reap rules as my strict sampler record. Status
bytes may become partial after the final pre-kill check, but remain capped.
I validate forced raw custody first, then call the unchanged strict
record_from_row on the actual row and require its StatusRefusal. No other
exception is an expected refusal; no relaxed arguments or alternate spelling
are allowed. strict_refusal_text is its exact nonempty text. A strict success
refuses this control. The positive validator must reject the forced kind.

After the original fixture parent finishes, I finalize/read back the concrete
owner. I select exactly one sampler manifest entry and rebind exact typed PID,
argv, returncode/reap, expected forced actions and forced capture classification.
I bind all pipe counts/EOF/finalizer fields and file paths/hashes to the record,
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
files refuse. Existing positive and death ReportFile classes remain unchanged.
I may share the existing exact retained-stream validation body between death
and forced binders, preserving the death binder's metadata/clean gates and
refusal behavior; an inverse/source check must demonstrate that refactor.

I bind this contract's exact bytes and actual approving review/invocation before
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
