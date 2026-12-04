# My control advisory checkpoint

I continue #1298 from c28ff015014a8f5a65e684079975e065da4815f5.
My [actual design review](current-postreport-control-advisories-design-1298-review.json)
and [actual implementation review](current-postreport-control-advisories-implementation-1298-review.json)
approve source retention. Both use only Read/Glob/Grep with empty MCP, no shell,
execution, edits, network or nested agents. I retain their exact invocations.
Neither review establishes a test result, Git equality, native behavior or release
acceptance. I independently verify those source/data relationships below.

My sole runtime edit adds death-sampler.before-forced.py.txt to observer_paths.
My [Git/source receipt](control-advisories-source-verification.json) compares the
whole current file with the actual c28ff1 Git object after exactly one literal
filename insertion. My endpoint also compares the AST string-constant sets of
those two observer_paths functions: one added death snapshot, no removed string.
I compare to c28ff1 here. The delta's before side intentionally remains fc4dd1,
which predates all earlier integration edits, so its string difference is larger.
I preserve the19operation inverse, all before texts and18unrelated after texts,
raw held tail, fixed fc4dd1 source/Git blob and d85b90f death snapshot identity.

My forced model adds four independent launch negatives for argv[0], argv[2],
argv[3] and argv[4]. Each faults the actual stored row after the unmodified
modeled Popen, changes exactly one element, preserves the sole sampler Process's
argv and requires exact ForcedSamplerUnresolved, exact AdmissionRefusal primary
and full refusal text, retained real PID/stored-process/mutated-argv snapshot,
final manifest, cleanup paths and no result. I execute no mutated command.

My identity model adds35explicit scenarios: links, bytes, parent generation,
child generation and brackets at every one of five wrong-parent and two nonfatal
query labels. I retain all original first-label field controls. Exact input-label
sets/counts, requested label, changed input entry and typed manifest row are
checked; positive runs also require exact retained-label sets. Each scenario
keeps its specific original refusal, manifest, cleanup and no-result assertion.
A new attribution assertion initially expected a context-only fault to change
the manifest. I retain [its failure and correction](control-advisories-model-correction.json).
I corrected that new expected set only, preserving the original refusal.

The independent shell receipt compares AST multisets of every prior record,
check, refuses and run_case call against c28ff1: none is removed or weakened.
The proof-input membership set is explicitly strengthened. All original literal
failure reasons remain identical. My actual diffs are retained as exact UTF-8
strings and hashes in [JSON](control-advisories-checks-diff.json), preserving blank
context bytes without whitespace warnings. The new unit source embeds prior
operation hashes and checks baseline identity, all19names/order/kinds/before
hashes and18unrelated after hashes. Existing held checks and my shell receipt
also independently verify actual current native/delta/pins digests.

I retain the final implementation review's limits. Attribution assertions run
inside the modeled controller and their failure is caught before the outer
intended-reason assertion fails. My first correction demonstrates that refusal;
diagnostics can obscure the original assertion. I must preserve cause-specific
artifact/reader checks during whole-main work. The argv length/non-list cases,
secondary retry-guard errors and actual native kill/finish behavior remain open.
The current target/report cases retain their older substring assertions.

My [bounded literal-source audit](whole-main-baseline-input-audit.json) scans only
the replay suite, listed runtime files, source inverse and held source checker.
It finds four existing referenced baselines outside the declared84-input set:
fixture-checks.before-alarm.py.txt, observer-file.before-alarm.py.txt,
observer-file.before-forced.py.txt and product-controller.before-alarm-launch.py.txt.
This is not a complete transitive import/data audit. Whole-main must bind these,
other relevant checks and these new proof/review receipts independently before
imports. The death snapshot addition does not establish that complete closure.

Refreshing required delta/pins in place makes earlier integration checkpoint,
replay/source verification and fixed-review input hashes historical. I preserve
their exact bytes and pushed c28ff1 Git history. New advisory receipts/review and
replay bind my current bytes. I qualify no native/C build/preprocessing, helper,
product, workflow, hosted attempt, whole-main, original emitter gate or release.
All55commitments and all three #1322paths stay5.1. Product source9d7ce352 and
Puck module_builder ownership, original assertions/deadlines and acceptance flags
stay unchanged.

My [final replay](control-advisories-replay.json) passes96runs/14,022checks:
32suites on Python3.15.2, Python3.12.3 and optimized Python3.15.2. I independently
reread every stdout size/digest and require identical outputs across all three
modes. My [endpoint receipt](control-advisories-checkpoint.json) also rechecks all
23implementation-review-bound files, actual Git baselines, exact source/diff
receipts, prior assertion calls/reasons, delta/pins and every replay input hash.
No review-bound byte changes afterward. My working source still has no standalone
main and no workflow installation or native execution authority.
