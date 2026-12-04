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
live same-generation query under its original fixture parent, within 100 ms.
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
within 2 seconds.

I never parse a death-control report as an accepted stack. If a report exists,
I require a nonempty bounded regular single-link file through the existing
ReportFile descriptor/hash/after-finalization checks. If absent, I record its
absence after sampler termination and recheck after all ownership closes.
A stale/pre-existing, late-created, replaced, symlinked, oversized or otherwise
invalid report refuses. The positive happy-path control still requires its
actual valid report and cannot borrow these negative facts.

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
remain gates; all 55 commitments and all three #1322 paths stay in 5.1.
