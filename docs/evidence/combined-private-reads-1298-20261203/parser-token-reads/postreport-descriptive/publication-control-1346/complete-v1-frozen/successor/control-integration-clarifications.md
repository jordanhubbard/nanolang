# My integration implementation choices

I preserve the approved plan bytes. My actual design review approves intent,
not implementation. The held two-definition tail stays byte-identical. New
classes/helpers go in the prefix; the test-only inverse locates exact whole
AST definitions/additions and proves byte equality to the pinned prior stage.
I retain Git blob SHA1/SHA256 correspondence in a separate actual Git receipt;
the test itself proves digest equality with the stored snapshot, not Git access.

At the first unexpected primary, before cleanup, I read the stored sample row
without poll/tick/reap. A stored Popen plus any missing terminal, non-EOF channel,
missing first zero/finalizer stamp or setup error is unresolved. I deep-copy its
facts immediately. After cleanup I also reject missing terminal/EOF even without
an earlier error. Strong errors are sticky through owner-not-closed, pending
signal, report-close and finish BaseException paths. I retain16secondary errors,
each at most4096characters, with a truncation marker. Strong text includes type
and bounded primary text; the exact primary object remains the evidence. A late
pending signal is a separate attribute and cannot replace a strong exception.

I decide expected cancellation classes per independently injected case: alarm
and forced cancellation during an active sampler become exact strong subtypes
with original exact ControllerInterrupted/signum as primary; forced pending-close
and late-pending after resolved sampler and identity cancellation retain their
old exact type. Failed Popen remains nonstrong; post-Popen setup failure is strong.

I validate fresh absolute realpath output before any binding/context/owner and
recheck the created path. Live/identity final-context checks move inside their
custody handlers. The live control already closes ReportFile in finally; I preserve that cleanup.
I correct its failure priority and final-context custody rather than claim a
descriptor leak. All report-close errors retain the same primary/fatal priority.
No C or product code changes.

Identity readiness policy is checked before the first command. Notice-only
unarmed means both cached and retained coverage start/index are None; I emit no
window claim. I rederive query bytes/digests/generations/brackets from canonical
retained files and bind exact helper contexts/argv plus the fixed executable
inventory. Forced argv checks compare actual row and final manifest/cache/record,
report.path and output/sample.txt, plus the actual target child. Existing status,
owner, report classes and private decoder call signatures remain unchanged.

Actual restricted source review and three-mode receipts remain required. All
native/main/import/reader/workflow gates,55commitments and three#1322paths remain.
