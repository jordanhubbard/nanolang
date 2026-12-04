# My unreviewed exit-origin amendment draft

I have not adopted or implemented this draft. My actual exit-origin proposal review requires a new reviewed amendment and binding before changing the bound design, phase-window module or Pump. I retain the first proposal and its refusal. My existing sample-identity design/amendment/binding stay unchanged.

I propose removing the unnecessary EOF deferral from that first proposal. I preserve the actual read-zero and immediate EOF callback/finish behavior, allowing a pipe to finish before the independent parent-exit notification is delivered. A new window schema names the independent notice and both raw/processing stamps explicitly; it accepts neither the old unlabeled command_terminal_ns/eof_ns pair nor a reap-observation origin. This revised choice needs its own review; it does not inherit approval from the source-retention review.

My proposed definitions are:

- exit_notice_ns: CLOCK_MONOTONIC immediately after delivery of a native process-exit notification registered for the direct Popen-owned original compiler parent. It is a delivery upper bound, never physical exit time.
- Per pipe, first_read_zero_ns: CLOCK_MONOTONIC immediately after the actual anonymous-pipe read returns zero. I retain it unchanged and stop further reads of that ended pipe.
- Per pipe, eof_processing_complete_ns: CLOCK_MONOTONIC after the actual close/EOF callback/finish succeeds. It is at least first_read_zero_ns and may precede exit_notice_ns. Any callback, partial-line or retention error refuses.
- reap_observation_ns: the separate Popen wait/reap observation, never a drain origin. The parent remains referenced and unreaped until both the notice and the normal pipes are complete, or explicit cleanup makes the origin unavailable.
- exit_origin_kind: an exact native-notification kind backed by independent registration/poll/event records; unavailable, reap-derived, missing or failed origins refuse.

For each pipe I require both first_read_zero_ns and eof_processing_complete_ns <= exit_notice_ns + 2_000_000_000, with zero <= processing. Earlier EOF is permitted rather than relabeled. I require the typed supervisor phase stamp <= exit_notice_ns and retain all unchanged pre/sample/post timing, identity and phase checks. No processing timestamp is synthesized with max(). A coverage horizon may be the maximum of actual recorded stamps, explicitly as a derived horizon rather than an event time.

I extend continuous10msdrain/poll coverage through that horizon, including supervisor-to-notice-to-final-EOF. I record every notice poll bracket and the last preceding poll stamp. Poll spacing bounds the controller's observation cadence; it does not prove liveness at a no-event poll or bound an unknown kernel notification delay. The measured policy is2sfrom independently observed exit-notice delivery. Physical exit-to-drain is at most that observed policy plus unestablished notice-delivery lag; I claim no physical cleanup duration or hard realtime guarantee. Review must explicitly decide whether this is an acceptable clarification of the original observer budget or requires a different conservative bound.

Registration occurs immediately after the Popen result is owned and before any tick/reap, using a separate CLOEXEC native event queue. I retain raw identity/filter/flags/fflags/data/udata plus registration/poll brackets and classify failure, ESRCH and immediate-event cases separately. No PID reuse is inferred while the unreaped Popen reference reserves the leader. Forced cleanup/abandonment supplies no fallback origin. Native controls must cover live and already-exited registration, held writers, no premature reap, group/ESRCH cleanup, cancellation/EINTR/CLOEXEC and the actual shared clock.

Before code I require a reviewed exact projection from the currently bound design to a separately retained new design and binding record, with old/new hashes, amendment hash, projection replay and persistent old0frefusal/all-false acceptance flags. The existing bound files will not be overwritten speculatively. Whole-controller source review and the actual native matrix still precede a workflow or hosted attempt.
