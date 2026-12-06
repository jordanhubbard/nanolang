# My public tick's two held-deadline refusal entries

I correct one mechanical mismatch found while implementing the approved held
writer design. I change neither Pump.tick nor any capture eligibility policy.
Its public exception wrapper always appends a retained-tick error after the
first expected ExitCaptureRefusal. I must not bypass it through private _tick,
remove that entry, or weaken existing tests to manufacture a single refusal.

On the expected held-parent deadline, pre_cleanup.exit_refusals must therefore
contain exactly two entries in this order. Both have only message and
monotonic_ns, with exact integer stamps and no clock/retention failure:

1. message exactly `I refuse expired pending pipe processing`.
2. message exactly `I retain a failed capture tick: ExitCaptureRefusal('I refuse my watched capture: held-parent')`.

The first is the budget refusal. The second records that same public tick's
exception. I require drain_deadline <= first.monotonic_ns <= second.monotonic_ns
<= pre_cleanup.checked_ns <= action.monotonic_ns <= drain_deadline+10 ms.
The caught exception must be the actual capture module's ExitCaptureRefusal,
name held-parent and retain that exact owned row. Both pipes and Popen terminal/
return state must still be unset. Another cause, competing refusal, extra entry,
wrong order/type, missing/late stamp or changed owner fails the control.

The final refusal list starts with those two exact entries. Only the existing
known forced-cleanup and missing-eligible-poll messages may follow, once each,
with stamps >= cleanup action. Every refusal and the historical native notice
remain irreversible. This supersedes only the contract's single-original-entry
wording and its allowed final-message list; its two-second observed policy,
300-second cap, coverage, group safety, classification and all false claims stay.
I bind this exact clarification and its actual approving review/invocation with
the other held design inputs before running the path. Source/data tests must
exercise the real public tick and require both entries. No native qualification
or whole-main approval follows from this correction.
