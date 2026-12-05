# My control-tail source repair

I continue #1298 from8d4f0bea9c174e4f993db0eaee6d0fecc92a2686. The live-tail
source/pipe finding is retained at that checkpoint on both3.15and3.12. I preserve
all55commitments, three#1322paths5.1, original product9d7ce352/Puck ownership and
all300/10/2second bounds and original failed gates. I execute no local native
C/helper/product, build/preprocess nothing, install no workflow and dispatch no
hosted attempt. Actual restricted design review precedes runtime edits.

## My exact repair

In native_controller.py, immediately following product.finish_owned in each of
live_fixture_control, identity_fixture_control, alarm_fixture_control,
forced_fixture_control and held_writer_control, I strengthen the existing
`if primary is None:` to
`if primary is None and pump._owner_closed and pump._pending_signal is None:`.
These are cached owner fields. I change no finalizer, classifier, signal handler,
cleanup, helper launch, deadline or assertion. I indent live's final
`after=prepared_unchanged(context)` and `require(before==after,...)` into that
same guarded block, like the other controls. All assertions and the passing
path remain. No helper/source query is allowed after an already recorded primary,
unclosed finalizer return or already pending cancellation. Existing final error
escalation runs normally: actual unresolved ownership remains strong and pending
cancellation remains the original controller interruption. I do not catch or
replace strong exceptions. A signal arriving after this point-in-time guard
remains an explicit whole-main/native aperture; no atomic exclusion is claimed.

The held tail changes only this guard. Its previous byte-identical-to-baseline
claim becomes historical, with a new explicit exact delta. All C and other
runtime modules, including observer_run, bootstrap, Git context, product and
source-inverse implementation remain unchanged. Native_controller line207 and
the six executable AST pins stay unchanged. No imports/functions/classes are
added; the40/25 private graph and known88/89/91input floors stay the same.

## My source identity and test fixtures

I preserve exact current native/delta/pin/test bytes before editing. I regenerate
control-integration-source-delta.json and its pin JSON using the existing exact
AST-definition inverse tool. Nineteen existing operations keep their names/order
and BEFORE bytes; only the four reviewed existing control AFTER bodies change,
and a twentieth held_writer_control operation is appended, with its exact fc4dd1f4
baseline body. Every other operation stays byte-identical. The inverse still
reconstructs the exact frozen fc4dd1f4 full file and blob; I never regenerate or
weaken that baseline or inverse code.

check_control_integration.py's literal expected-operation goldens are mechanically
refreshed only for those four reviewed AFTER hashes and the new held operation;
all19existing BEFORE hashes stay unchanged, all unrelated AFTER hashes stay
unchanged and the assertion now requires exactly20names/order. The assertion
expression still compares exact lists, and the whole inverse and all malformed/
forged-source refusal checks remain. This is a reviewed golden update; I do not
exempt the repaired functions from byte correspondence checks.

check_observer_bootstrap.py and check_main_git_context.py currently use the old
bootstrap audit's file hashes verbatim as new fixture manifests. After intentional
source/pin changes that would correctly refuse new bytes. I retain the old audit
unchanged as history, reuse only its declared names/roles and calculate current
size/SHA for every declared file before constructing each test manifest. External
manifest validation is unchanged: mutations after construction still refuse.
check_observer_run.py already derives current bodies/hashes and needs no change.
No assertion, refusal reason, existing model case or original deadline is removed.

## My focused regression model

I add a checker around the ACTUAL existing check_native_*_control models and
actual native control functions, with real pipes/files and simulated Popen/PIDs/
signals/queues. It records initial versus post-finalizer prepared-check calls and
owner state, keeping exact actual classes before their factory patches. I preserve
and run every existing model case/assertion. The old live source must reproduce
its forbidden final call with an unclosed concrete simulated owner and active
sample; the repaired live source must make no such call. Existing primary-mid and
cancel-mid cases cover errors with both normally closed and modeled unclosed
finalizers. I check preserved exact strong primary/cancellation types, actual
owner references, final manifest/error custody and eventual fixture cleanup.

I also model a finalizer returning an unclosed owner with no earlier primary,
and a pending cancellation after normal finalization. They must start no final
prepared check and produce no result. For the new unclosed case which the old
helper does not catch, a test wrapper retires ONLY simulated processes while
its signal/Popen mocks are still installed, then propagates the original error;
no real PID is signaled. A successful closed/no-primary/no-pending case still
makes its final context check and returns the normal result. For identity/alarm/
forced/held I audit the exact post-finalizer guards and exercise corresponding
existing late-cancel/pending failure models. I do not present AST inspection as
native liveness or a physical cancellation-race proof.

I use bounded tmpfs temporary model files after the previously retained shared-
volume journal waits, leave the600second source-suite budget unchanged, remove
only my own empty model root and enforce the shared output inode floor before
collecting evidence. I run isolated normal3.15/3.12 focused/affected control,
source-inverse, bootstrap/Git/run-body checks; optimized runs retain their existing
refusal/source-only semantics. Actual source review and independent Git/inverse/
assertion/receipt readback precede commit/pull-rebase/push. Native/source-shape/
entry/reader/whole-main/tool/config/SDK/workflow/release gates remain open.
