# My held-writer integration checkpoint

I continue #1298 from pushed `073a32a55dbc2e346408cea49e7240fc8cf2a69c`.
My product source stays `9d7ce352cabbc374fae0e3d7bfbe5f21908f66c3`.
I address the two remaining held-writer source/data roadmap rows. I compile,
preprocess and execute no C locally; no native fixture, identity helper, sampler
or product runs. I install no workflow and grant no native or release acceptance.

My [actual design/source-intent review](current-postreport-held-gates-design-1298-review.json)
approves restoring command reads to the already approved contract. I retain the
[plan](held-gates-plan.md), its exact reviewed bytes and [clarifications](held-gates-clarifications.md).
I change no bound contract or binding constant. The plan is evidence, not a new
contract input. Source review of the final implementation remains separate.

I remove the C helper's undocumented two-second poll/read budget and unused
poll.h include. read_byte now makes one blocking byte read and repeats only
EINTR; EOF, short read and wrong bytes fail. The root still enforces readiness,
g/x/query/notice, 10 ms coverage, original two-second drain, fixed cleanup and
absolute 300-second bounds and owns group cleanup. The emergency alarm still
arms only after g. stop_owned_child retains its two-second WNOHANG failure
cleanup; later_ns retains its finite 1,024-read bound. Neither becomes a command
read budget. [Actual Git verification](held-gates-source-verification.json)
reverses these two C edits to the entire pushed file byte for byte. Eleven
runtime files, all product source and Puck's module_builder pin remain unchanged.

My new test-only source checker retains preprocessor newline boundaries and
literal bytes while removing comments. It rejects unknown/non-ASCII bytes,
unterminated comments/literals, unmodeled escapes, line splices even within
comments, and trigraphs. It compares the exact reviewed C token digest and
checks default SIGALRM, alarm, acknowledgment, descriptor order, no read budget,
no session/group mutation or exec, and the later_ns result printed after x.
The [source pins](held-gates-source-pins.json) identify the exact reviewed source.
They establish source identity, not C semantics or a successful compilation.

The native-controller inverse now requires unique held class/function markers,
exactly those two final definitions, a final Return with no following code and
the exact reviewed tail digest. The original whole-file inverse then restores
the pre-held native controller. Source-data corruption controls reject appended
assignments/definitions, duplicate markers/functions, changed tail bodies,
comments/dead code replacing critical C, restored poll/POLLIN/read deadlines,
wrong default handler/printed clock and reordered alarm. Lexer controls include
a continued line comment and trigraph; a naive comment stripper could preserve
tokens while C translation hides code. Isolated order tests deliberately replace
the trusted token pin to exercise structural guards independently. Ordinary
source qualification always uses the retained actual pin.

My expanded body suite preserves the prior 313 checks and adds refusal cases
for extra/reordered public-tick entries, late slot launch, slot overrun,
insufficient time for the third slot, absence-helper stderr and exit0/exit3,
malformed/duplicate protocol, late NOTE_EXIT and stdout read_failed. Every new
case checks the intended cause, ordinary-versus-strong classification, no
authoritative guard and retained forensic manifest. A late slot launches no
helper; insufficient time launches only two absence queries. Exit0 inconsistent
with raw ESRCH is strongly fatal in the decoder; exit3 fails collection as an
ordinary control refusal. Both prevent later admission.

The late-notice body model records a real modeled queue delivery stamp more
than one second after the actual protocol receipt. The unchanged 10 ms coverage
guard refuses first. I do not disable it to reach a later check. Separate typed
data tests target the exact intent+1 second bound, pre/detached early/late
windows, malformed freeze/refusal shapes, wrong stamp types/order, and fixed
cleanup clipping of a nominally valid 100 ms slot. The original mixed
SZOMB/ESRCH terminal refusal remains exercised by the prior body case.

My body suite has 408 checks, the build/inverse companion 84, and the new
source/data companion 103, including a supporting full-body flow. Full bodies
use real Python pipes, owner, public tick, protocol/readers and publication with
modeled Popen/native queries/queues/signals and stubbed prepared context. Build
flow uses synthetic compiler output and modeled admission. Counts include
repeated modeled command writes, not distinct native scenarios.

My [actual restricted source review](current-postreport-held-gates-implementation-1298-review.json)
approves with no blocking findings and considers the earlier held source/model
integration advisories resolved. It runs nothing. My own [retained replay](held-gates-replay.json)
has 90 passing runs / 8,421 checks across 30 suites in Python 3.15, Python 3.12
and optimized Python 3.15, with identical output per suite. All reviewed/replayed
source endpoint hashes and retained output digests verify in
[my receipt](held-gates-checkpoint.json).

The source-pin original_commit applies to the unchanged native-controller source
and tail only. The C source/token pins identify the working-tree C approved in
this review, after the poll removal; they are not C digests from that old commit.
My receipt compares the C raw digest to the actual review invocation and
recomputes its token digest, then checks the unchanged native-source/tail pins.
The controller's one-second notice wait is covered by no-notice expiry; the
late-notice body model is preempted by coverage, with the exact one-second rule
independently covered as lifecycle data. I claim no independent late arrival
through that controller wait. stop_owned_child's two seconds remains bounded
failure cleanup, never a read budget.

I keep all real native kernel/NOTE_EXIT/CLOEXEC/clock/race/cancellation,
same-job source/tool/SDK/resource and remaining control obligations. Full fatal
main, complete reviewed before-import digest, independent artifact reader,
CLI/workflow and whole-observer review still precede hosted use. No source/data
checkpoint replaces those gates. All 55 commitments and all three #1322 paths
remain in 5.1; my original failed Darwin emitter gate and every observation,
cost, speedup, adoption and release acceptance flag remain unchanged.
