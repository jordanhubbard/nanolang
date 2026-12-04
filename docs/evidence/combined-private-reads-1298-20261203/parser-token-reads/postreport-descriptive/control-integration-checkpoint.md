# My control integration checkpoint

I continue #1298 from `fc4dd1f4835349e99a0c061885cd44cdff8f9746`.
My product source stays `9d7ce352cabbc374fae0e3d7bfbe5f21908f66c3`.
I change observer runtime Python and its evidence/tests. I change no C, product,
owner, launcher, status or death-binder code. I preprocess, compile and execute
no native helper/product locally, install no workflow and dispatch no hosted
attempt. Full observer/native/release acceptance remains separate.

My [actual design review](current-postreport-control-integration-design-1298-review.json)
approves the [integration plan](control-integration-plan.md). I retain its exact
bytes and [implementation choices](control-integration-clarifications.md).
The [before-fix reproduction](control-priority-before-fix.json) uses the actual
pushed controller and a retained model snapshot: an early error occurs while the
sampler remains unfinished; later cleanup reaches EOF, yet the controller raises
an ordinary RuntimeError. That loses the required fatal classification.

I now inspect the concrete owner's stored sample row at the first unexpected
primary, before cleanup and without poll/tick/reap. A stored Popen plus missing
terminal, EOF, zero-read/finalizer stamps or stored setup error is unresolved.
I deep-copy these facts and retain a strong role-specific UnclosedOwnership
subtype with the exact original primary and owner. A failed Popen remains an
ordinary setup error; post-Popen selector or cancellation failure is strong even
when start_sample never returned its tuple. After finalization I also refuse
missing sampler EOF/terminal with no earlier primary. A malformed cached row
cannot skip cleanup: classification failure is itself retained conservatively
as strong, with the exact classification exception. It does not assert that a
missing Popen was actually stored.

Strong priority survives later successful cleanup, capture abandonment, owner
closure, pending signal, report-close error and finish BaseException. I refresh
the actual final manifest and attach cleanup paths at raise time. Diagnostics
retain the base prefix plus primary type and bounded text; the exact exception
object remains the evidence. Secondary text is capped at16entries/4096characters
with a visible dropped count. Replaced ordinary primaries remain attached, and
differing pending signals remain visible on an existing interruption.

I deliberately correct two old model expectations: forced/alarm cancellation
while the sampler is still active now requires the exact strong subtype, exact
original ControllerInterrupted/signum as primary, actual owner and final manifest.
The independently injected model state proves the sampler was active. Resolved
forced pending-close/late-pending and identity cancellation retain their original
exact type. Live controls add early-primary, mid-sampler cancellation, resolved
late cancellation and final-context failures. The original live report-evidence
failure remains an exact RuntimeError. No frozen product assertion changes.

Live, identity and alarm output preflight now requires fresh absolute canonical
paths before binding/context/owner, then rechecks the created directory. Forced
and missing-parent preflight cases also reject before context/owner. Live and
identity final-context verification moves inside the evidence-preserving block;
refusal keeps actual cleanup paths and manifest. Live already closed its report
in finally; I preserve that cleanup and strengthen error priority.

Identity controls explicitly label exit data notice_only_unarmed, with both
cached and retained coverage start/index None. They claim no continuous10ms
window. Ready policy is checked before any command for both controlled branches;
I inspect no arbitrary handlers. I reread retained one-link regular query files,
compare exact bytes/counts/digests/query_packet/paths, bind helper identity/status
and outer spawn/reap enclosure, and rederive generations/API brackets through
unchanged real private decoders. Exact fixture/query label/argv inventory rejects
extra execution. Mixed and post-generation, helper-return, invalid-acknowledgment
and final-context faults retain intended causes and no authoritative result.

My first [implementation review](current-postreport-control-integration-implementation-1298-review.json)
finds no runtime defect but blocks retention on missing isolated identity guard
controls. I preserve [its exact source/test/delta snapshots](control-integration-rejected-source.json),
its96-run9897-check replay and the [review corrections](control-integration-review-fixes.md).
New body faults isolate retained bytes/links/path/count/SHA/query-packet metadata,
helper PID/status/type, clock enclosure, generations and API brackets after actual
canonical owner validation. Copies and fault injection are explicitly labeled;
full ordinary cases keep the actual owner checks. Actual coverage arming refuses
the notice-only label. Bad returned ready copies stop before g or any query.

Forced controls bind the actual child and report argv at launch and on each
final manifest/cache/record view. Single-view faults briefly mutate only the
selected view during its exact guard call and restore it afterward. Removing
that check or view loses the intended negative. Other body cases cover early
primary, post-kill abandonment, pending cancellation, report-close failure,
finish BaseException before owner close, real modeled read_pipe EIO, malformed
cached stamp, preexisting report, second status line, extra capture entry and
final context. Isolated report/metadata data tests cover size, hardlinks,
nonregular/FIFO, present-to-ENOENT race, duplicate/wrong process sets, callbacks,
exit refusal and bool-as-integer fields. The complete death-source inverse now
pins its before SHA256/Git blob and each exact replacement anchor.

My [test-only source inverse](control_source_inverse.py) first requires the exact
new native-source digest, locates each unique whole AST definition/addition by
name/kind, reverses19explicit reviewed edits and requires byte equality to the
fixed prior snapshot. Unchanged regions come from the new source, not the table.
All earlier held byte/function/tail assertions then execute on that proven prior
stage. Runtime models always import the actual new implementation. Negative
probes deliberately bypass the transform to prove the old whole-file assertion
and byte pin still fail on the unreconstructed new file. Changed inputs, spans,
names/kinds, duplicate edits and forged after digests refuse. This establishes
source correspondence, not machine semantics or native execution.

My [actual Git receipt](control-integration-source-verification.json) independently
compares the prior snapshot with fc4dd1's blob/SHA256, verifies the exact inverse,
current runtime/delta and19operation hashes, and proves the raw held tail is
unchanged. It verifies16unchanged runtime/C files plus all product/Puck source.
The two held test files differ only by an import and source-text argument; exact
inverses prove every prior assertion byte stays present. I retain an actual
[unified diff](control-integration-checks.diff) for all six changed prior model/
held checks and bind all eight current test-file hashes. The before-death snapshot
also matches its actual d85b90fa Git object. My Python tests assert stored digest
correspondence; this separate shell receipt establishes the Git relationship.

I retain whole-main source/tool/SDK/resource preparation, original-source/binding
receipt readback, private-import identity and complete before-import digest,
actual fatal hard exit, independent artifact reader, CLI/workflow and whole-observer
implementation review. Notice-only identity data cannot substitute for window
coverage. All actual native kernel/clock/CLOEXEC/race/cancellation and same-job
positive report/status/lifecycle controls remain unqualified. All55commitments
and three#1322paths stay5.1; the original failed Darwin emitter and every
measurement/adoption/release acceptance flag remain unchanged.

My corrected [implementation review](current-postreport-control-integration-implementation-fixed-1298-review.json)
approves source retention with advisories. My corrected [replay](control-integration-replay.json)
passes96runs/11,073checks:32suites on Python3.15.2, Python3.12.3 and optimized
Python3.15.2. I independently recheck every retained stdout digest/size, require
identical outputs across all three modes, reverify33review-bound files and repeat
the actual Git/source/diff/inverse verification against the final approved bytes.
My [endpoint receipt](control-integration-checkpoint.json) records these checks.

I retain three explicit limitations before full integration acceptance. The
`death-sampler.before-forced.py.txt` snapshot is checked against its actual Git
blob/SHA and whole-file inverse, but is absent from `observer_paths` and all three
contract-binding file maps. I must add it to my reviewed complete input closure
before native use. My launch-argument negatives cover report path and target PID;
the executable and fixed options are checked in reviewed source but have no
isolated negative here. Retained-query field faults target the first query only;
I must also rotate post and mixed-query labels. These are open roadmap items,
not resolved input-closure or full matrix claims.

The final reviewer did not reread the alarm overflow assertion body. My existing
model requires the exact `identity.Refusal` primary and the exact erroneous or
forcibly cleaned capture message, plus `limit_exceeded` and8193total bytes.
The identity invalid-acknowledgment case retains its exact callback error, and
the forced read-failed case requires the specific primary. Their current source
hashes and passing outputs are included in my final endpoint verification.
