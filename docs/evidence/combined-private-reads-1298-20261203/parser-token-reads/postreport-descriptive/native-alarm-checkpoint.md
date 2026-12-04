# My default-alarm control source checkpoint

I continue #1298 from `5dd84c156ddf5ef34c6f0f6336154d43ec7a0cc0`. My product
source remains `9d7ce352cabbc374fae0e3d7bfbe5f21908f66c3`. I change only
observer evidence source, tests and my roadmap. I compile or preprocess no
local C and run no native product, fixture, query helper or sampler. I expose
no CLI, install no workflow and admit no product attempt.

My first actual design review rejects two gaps: the existing strict collector
cannot retain a negative status without raising, and the ordinary live binder
requires exit 0 rather than SIGALRM. I retain the rejected contract and review.
My revised [alarm contract](alarm-control-contract.md) has actual design
approval. A digest-checked [binding](alarm-control-contract-binding.json)
requires its exact bytes and approving review/invocation before this path runs.
The approval is design-only. It provides no native or whole-main acceptance.

I factor the original sampler launch prefix into `product.start_sample`:
argv construction, health checks, absent report, pre-spawn start, exact owned
spawn with 8192-byte caps and finalizer-before-reap, then the unchanged minimum
deadline. The positive `collect_sample` delegates only that prefix. My source
inverse check inlines it back to the exact original whole function. Its strict
validation/report/refusal tail and the entire `sample_status.py` are unchanged.
My ordinary product and positive live-control behavior retains its existing
status and report requirements. I retain the pre-refactor source bytes.

My separate `death_sampler` builds `death_control_sampler_v1`. It first refuses
malformed, late, signaled, forced, overflowed or incompletely finalized capture.
Only a sound naturally terminal row reaches the unchanged strict status call.
I record that call's actual success or StatusRefusal; other exceptions propagate.
The negative kind cannot enter the exact-schema positive validator, and a strict
success here cannot qualify the happy-path spelling. I infer no attach, physical
sampling duration, CPU or cost from this attempted-command bracket.

My `alarm_fixture_control` starts the original alarm fixture without a timer.
It admits its known policy, starts the child, arms root-parent 10 ms capture
coverage and collects a native live pre-query. It starts one exact sampler
through the shared launch, then obtains a fresh same-generation live query
within 100 ms of sampler spawn return. It arms the child's single 100 ms timer
through the acknowledged fixture command. It drains all owned streams until
the original fixture parent reports child NOTE_EXIT and the sampler naturally
terminates within 1800 ms. I mark capture refusal before teardown on collection
failure. No retry, shorter sample, wider deadline or fallback is allowed.

I require a full-BSD zombie query within the 100 ms post budget and ordinary
live-validator refusal. Only the fixture parent reaps its child, with wait
status exactly 14. Another native query must establish ESRCH absence, then the
fixture finishes cleanly. My new alarm-specific binder ties pre/mid/zombie/
absent packets to one topology/generation and distinct query helpers. It calls
the original death-bound validator unchanged, requires the live lower bound
and exit upper bound strictly inside the sampler bracket, and orders zombie,
reap, absence and finish. The pre-to-zombie schedule stays within two seconds.
I preserve the old exit0 live binder and positive report class methods.

`NegativeReportFile` records either a bounded nonempty regular single-link
report through the existing descriptor/hash/finalization checks, or explicit
post-sampler absence rechecked after final ownership closes. Invalid and
late/replaced files refuse. This mode runs even after strict negative status
refusal; it never parses or accepts a negative stack.

The concrete owner publishes and independently reads back its manifest, binds
raw query/protocol file custody and rederives negative sampler data. I verify
report custody and the prepared context before returning. Final-context failure
retains cleanup and manifest attachments. Cancellation and unresolved live
ownership keep their stronger owner semantics. The standalone fatal main is
still absent and remains mandatory before native use.

My full-body pipe models execute strict-status/present-report and natural
exit1/status-refusal/repeated-absence paths through real Python readers,
protocol, owner and file publication. They model mid-generation drift,
sampler completion before death, wrong wait status, stopped/absent post-child,
early/late death notes, a late sampler and final-context failure. Every failure
must retain its intended cause, actual final manifest and cleanup paths, and
leave all modeled processes reaped and the owner closed. The raw data suite
checks malformed-capture-before-strict ordering, unexpected strict exceptions,
alarm lifecycle ownership/order/generation/signal, invalid/late/replaced report
files and contract/review binding corruption. Popen, native packets, timers,
PID signals and kernel queues are modeled; prepared context is stubbed.

My first implementation review rejects a finalized sampler custody gap.
Rebuilding the negative record from the same in-memory row does not compare
its bytes with retained stream files. I retain that rejected source and its
72-run / 4,896-check replay separately. Passing models did not establish the
missing comparison.

I add `death_sampler.bind_finalized` after actual owner publication/readback.
It selects exactly one sampler process, checks typed PID/argv/returncode/reap,
clean capture flags, pipe paths, counts, hashes and EOF/finalizer stamps against
the negative record. It rereads bounded NOFOLLOW regular single-link retained
files and requires stable metadata and exact bytes. The full body must refuse
an equal-length retained stderr change before finalization; data controls also
alter both manifest stream digests/counts, PID, returncode, argv, path, finalizer,
capture flag, duplicate ownership and post-finalization retained bytes.

I also remove the extra pre-query-to-launch timing bound. An exit note outside
the sampler bracket now refuses before zombie/reap/absence. Expanded body models
cover stale/late/replaced reports, signal termination, actual 8,193-byte overflow
with an 8,192-byte retained prefix, direct deferred controller interruption and
sampler spawn failure preserving its original cause. My unchanged product
suite retains pending/stored sampler cancellation and fatal unresolved ownership
controls; a dedicated alarm unresolved-owner model remains a full integration
gate. All native cancellation and kernel controls remain unqualified.

[My original-source pins](alarm-pre-source-pins.json) compare each before-source
snapshot to its actual `5dd84c156dd` Git blob, independently reconstruct the
Git object hash, and verify the alarm binding constant against actual bytes.
This binds the inverse/prefix checks to the prior committed observer source.

My corrected partial implementation has [actual source approval](current-postreport-alarm-implementation-fixed-1298-review.json)
with no blocking findings. My [checkpoint receipt](native-alarm-checkpoint.json)
binds that review, the earlier design approval, source pins and final retained
replay: 72 passing runs / 5,160 source-data checks across Python 3.15, Python
3.12 and optimized Python 3.15. The 24 suites match byte for byte across modes.
The new body suite contributes 214 named checks per mode and the data/inverse
suite 135, including its real-pipe support flow. My unchanged product suite's
57 controls, strict status suite's 136 controls, fixture-state 88 and protocol
91 all pass. Counts describe executed model assertions, including repeated
command-write checks, rather than distinct native scenarios.

I retain four final review advisories as integration gates. My alarm control
requires a realpath output directory; the future entry point must reject
indirect output before launching any native attempt, avoiding a late refusal
through a macOS /var or /tmp alias. The reviewer executed no tests or Git, so I
attach [actual Git/source/binding verification](alarm-pre-source-verification.json)
and the passing body/data/product receipts. The modeled early/late and tamper
reason assertions pass unchanged in all three modes. Alarm-specific unresolved
ownership and fatal-main coverage remain required before whole-main approval.
These facts do not qualify native behavior or remove the other review gates.

Actual same-job native happy-path sample/report/exact status, zombie/reaped
absence, wrong parent/path/generation, nonfatal policy, death and forced-sampler
controls remain unqualified. Held writer, native kernel/CLOEXEC/race/clock/
cancellation controls, preparation/identity advisories, source/tool/SDK/resource
qualification, fatal main, reviewed bytes before import, complete import closure,
independent artifact reader and CLI/workflow remain open. Whole-observer source
review must approve before any workflow installation or hosted execution.

All descriptive, interior, cleanup/CPU cost, speedup, original-gate, adoption
and release flags remain false. The original Darwin emitter gate remains failed.
All three #1322 paths remain in 5.1 and all 55 commitments remain unchanged.
Puck retains `src/module_builder.c` unchanged. I alter no original 300/10-second,
100/1800/100-millisecond, two-second or 10-millisecond policy.
