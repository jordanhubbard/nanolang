# My default-alarm negative control

I refine only the negative default-SIGALRM fixture control required by my
approved `design-with-exit-origin.md`. I preserve that design and my exact
`sample-status-contract.md` bytes. My live happy-path control and the product
must still use the same collector, exact fixed command, singular three-line
status, empty stdout, exit 0, report reader and all original admission rules.
No relaxed status can admit either operation.

My alarm fixture starts without a timer. I require its known default-handler
policy and a live native pre-query. I start exactly one owned
`/usr/bin/sample CHILD 1 10 -file REPORT` with the same argv/spawn builder,
8192-byte stream caps and ordinary-reap-after-both-successful-EOF-finalizers
policy used by the product collector. I stamp start before spawn and fix the
outer deadline at start plus 1800 ms; I never extend it. I retain actual argv,
status/stream bytes, EOF/finalizer/reap stamps and final owner custody.

After spawn, and while the sampler is still unreaped, I collect a fresh native
live same-generation query under its original fixture parent. Its query must
start at or after sampler spawn return and end within 100 ms of that return.
I then arm the fixture child's single 100 ms timer through its acknowledged
`z` command, without signalling the child from Python. The fixture parent
observes the child's native NOTE_EXIT without reaping it. I keep servicing
all owned pipes. I require the live query and raw exit note to fall strictly
inside the sampler's outer start/reap bracket. A no-event probe supplies no
liveness lower bound. My existing `fixture_checks.death_bound` must validate
the actual lower/upper bounds and final wait status exactly 14 (SIGALRM).

I require the sampler to terminate naturally, after complete capped streams
and both successful EOF finalizers, within the original 1800 ms deadline.
A controller kill, forced cleanup, signal termination, overflow, failed capture,
late/missing EOF/reap, cancellation or failed helper refuses this control.
I require normal_exit true, forced_cleanup false and returncode of exact integer
type >= 0, supplied by the first owned Popen poll returning a code after both
successful EOF finalizers. Any negative/signal code or forced action refuses.
The negative sampler's natural exit code and whole status bytes are retained,
not accepted as an `owned_sampler_status_v1` record. I attempt that strict
validator on the actual row and record either its unchanged positive result or
its explicit refusal. I accept no relaxed or alternate spelling as status.
A refusal here cannot grant stack/report acceptance or qualify the live
happy-path sampler spelling. Its separate exact native control remains mandatory.
This control establishes a death inside the outer attempted-command bracket;
it does not establish attach success, one second of actual sampling or CPU cost.

Immediately after the sampler's terminal observation I query the original
child within the 100 ms post budget. I require full BSD zombie data with the
same pre-query generation, and require my live validator to refuse it. I then
ask only the fixture parent to reap and require SIGALRM status 14, prove ESRCH
absence with another native query, and finish the fixture cleanly. My independent
root-owned fixture-parent exit notice remains separate from the child's exit
note and the sampler's EOF-coupled reap. I arm the root parent's existing
10 ms coverage after startup and preserve its independent 2-second final-drain
and 300-second command limits. My whole negative pre/sample/post schedule stays
within 2 seconds measured from pre-query outer start to zombie-query outer end.
Reap, absence and finish retain separate bounded owned-operation deadlines.

I never parse a death-control report as an accepted stack. If a report exists,
I require a nonempty bounded regular single-link file through the existing
ReportFile descriptor/hash/after-finalization checks. If absent, I record its
absence after sampler termination and recheck after all ownership closes.
A stale/pre-existing, late-created, replaced, symlinked, oversized or otherwise
invalid report refuses. The positive happy-path control still requires its
actual valid report and cannot borrow these negative facts.

I add an alarm-specific lifecycle binder and leave bind_negative_lifecycle
byte-for-byte unchanged. The new binder validates the pre live packet, the mid
live packet with pre generations, full zombie data with that same pair, and
ESRCH absence under the same live original parent generation. All four contexts
must have identical controller/parent/child/path and distinct owned query
helper PIDs. It binds the ready kind alarm/nonfatal false, acknowledged z arm,
and calls death_bound unchanged for mid-live -> arm -> exit note strictly
inside the outer sampler bracket and exact SIGALRM14 reap afterward. It requires
sample_end <= zombie-query outer start < outer end <= sample_end + POST_NS,
zombie-query end <= reap start < end <= absence-query start < end <= q request
< fixture terminal. It calls clean_finish(finished, fixture_returncode, 14).
Pre query ends before sample start; the entire pre-to-zombie schedule is <= 2 s.
It refuses all orderings that the existing death_bound/protocol refuse; it
neither rewrites the live binder nor generalizes its hard-coded exit0 policy.

I factor only the argv/healthy/report-absence/pre-spawn-start/spawn/caps/deadline
portion of product.collect_sample into one shared launch function below strict
validation. The product collector delegates that portion and preserves its
existing try/strict-status/report-open/refusal tail byte-for-byte. I preserve
sample_status.record_from_row and validate byte-for-byte. This is a narrow,
explicit launch refactor, not a byte-identical whole collect_sample body; my
implementation review must check the exact inverse projection and unchanged
strict tail and tests. Both collectors use the same launch function and Pump.
I never call the strict validator with relaxed arguments. The negative control
alone drains around its mid-query/arm/note, then calls the unchanged strict
record_from_row on the actual row and records its result or StatusRefusal.

My negative record has kind death_control_sampler_v1 and exactly these keys:
kind, clock, label, sampler_pid, target_pid, argv, sample_start_ns,
sampler_reap_observation_ns, normal_exit, returncode, forced_cleanup, pipes,
strict_attempt. clock is CLOCK_MONOTONIC; label is the owned sampler label;
PIDs are distinct positive integers; argv is the exact six-string fixed command.
Timestamps are exact nonnegative integers with start < reap <= start+1800 ms.
The actual row must have reap_after_finalizers true, no setup/I/O/callback/exit
errors, no cleanup_decided, no forced actions, and complete retained capture.
normal_exit is true, returncode exact integer >= 0, forced_cleanup false.
pipes has exactly stdout and stderr. Each pipe has exactly eof,
first_read_zero_ns, eof_processing_complete_ns, total_bytes, retained_bytes,
raw_hex and sha256, with the same types, canonical hex/hash/count/cap and
start < zero <= finalizer <= reap constraints as owned_sampler_status_v1.
These raw fields are constructed from the actual owned row and later rebound
to the finalized manifest/files; no caller assertion can replace that custody.
strict_attempt has exactly accepted and refusal_text. accepted is exact bool;
if true, refusal_text is null and unchanged record_from_row must have succeeded
on the actual row. If false, refusal_text is the exact nonempty StatusRefusal
text from that same call. No other exception may become a strict refusal.
The final whole-observer reader must rederive this exact record and strict
attempt from retained native inputs. The existing exact-schema product/positive
status validators must reject death_control_sampler_v1, even if its strict
attempt succeeded. Its success cannot qualify the happy-path spelling.

Negative report handling runs even after a strict StatusRefusal. It has exactly
three outcomes: absent-after-sampler with an explicit absence check repeated
after final owner close; present with existing ReportFile open/read/hash and
after-finalization verification; or control refusal. It never changes positive
report requirements. After design approval, I bind this exact contract and its
actual approving review/invocation into a digest-checked record required by the
controller before this negative path can run.

I finalize the concrete owner, independently read back its publication, bind
raw query and fixture-protocol custody, and recheck the prepared source/tool/
provider/helper context before and after. I retain primary errors, cancellation
and fatal unresolved ownership; no later control or product phase may start
after refusal. All descriptive, interior, cleanup/CPU cost, speedup, original
gate, adoption and release flags remain false.

Before implementing this refinement I require actual restricted design review.
The source/data test will model real pipe transport, native packet/queue/timer
outcomes, strict status success/refusal, invalid/early/late death, wrong wait
status, late sampler, stopped/absent post-child, and cleanup. It is not native
qualification. Whole-observer implementation review still precedes workflow
installation or hosted execution. The remaining native matrix, fatal main,
pre-import reviewed manifest/import closure and independent artifact reader
remain gates. Same-job native prerequisites explicitly include happy-path live
sample/report/exact status, owned zombie and post-reap absence, wrong parent,
path and generation, nonfatal policy guard, sampler-timeout/forced cleanup,
held writer and native kernel/clock/cancellation coverage. All 55 commitments and all three #1322 paths stay in 5.1.
