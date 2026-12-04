# My first implementation-review corrections

My first actual implementation review approves source retention with advisories.
I preserve its exact source, tests, replay, source receipt and hashes in
bootstrap-entry-before-advisories-index.json. Its review remains history; its
input hashes no longer describe the current two new files.

I close the masked-assertion weakness. Mocked exit callbacks now store observations
only; all ordering, latch, owner and primary assertions execute after the helper
returns its modeled failure. Every non-error exit control also requires
exit_error is None. The intentional exit-raises case still requires its exact
OSError. A failed observation assertion can no longer be caught as an expected
exit failure by hard_exit.

I separate manifest-owner and input-owner negatives by the exact target device
and inode. Each records that only that file's UID was faulted. Every open FD is
still counted and closed on each failure. I preserve both owner paths.

call_owned_stage checks an existing fatal latch before entering its exception
classifier, so a caught modeled fatal cannot trigger another classification or
exit call. Tests require no later action and exactly one exit after repeated
latched entry/load/controller calls. The latch remains per bundle only; creating
a new bundle after a mocked exit is not prevented, and fixed main must not do so.

My verified-source compile now sets dont_inherit=True explicitly. A test models
a Barry future flag in the loader function's code object and loads a source with
a normal != expression; the source keeps its own semantics. I restore the test
function code with try/final. The first injection used mock.patch.object, whose
teardown tried to delete the __code__ descriptor. I retain that test-harness
failure and correction in bootstrap-future-test-correction.json. The load itself
succeeded; no runtime failure or native result follows from that teardown error.

The six structural AST exceptions belong to unchanged native_controller.py and
provider_binding.py, so none needs a new pin for this loader-only keyword. My
new bootstrap source digest and final review/receipts do change. All 88 existing
inputs, original runtime/product/Puck sources and inverse/pins remain unchanged.

I keep the scanner's conservative syntax and refusal limits: shadowed builtin
names can refuse, and a malformed pinned call with a bytes/complex constant can
raise TypeError instead of BootstrapRefusal. Both abort; this is not a sandbox.
I retain unhooked data reads, repo scripts/tools/SDK/resources, full fixed main,
independent reader, CLI/workflow and every native/real-exit/release gate.

The first review's wording about all FDs closing before the hook applies to input
read descriptors. My root directory FD deliberately stays open through the active
context; source and modeled-exit tests require that, and it closes on context exit.
I make no root-FD-closed-before-import claim.
