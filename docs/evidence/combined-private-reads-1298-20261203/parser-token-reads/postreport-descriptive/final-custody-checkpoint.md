# My finalized window custody

I close the remaining Pump cancellation/logging paths with shared exception
retention. A refusal is stored before timestamp logging; a logging failure keeps
the primary exception, and an interrupted initial append gets a clock-free
fallback. I explicitly test cross-row tick refusal and invalid active timeouts.
My exit queue also retains primary registration/poll failures when a trailing
clock fails. A failed successful-call trailing clock retains delivered events
and a missing-stamp refusal; cadence checking handles that forensic record
without arithmetic on None. Those forensic events establish no new notice
timestamp. Arbitrary repeated asynchronous exceptions remain
outside my standalone owner's contract.

I add `OwnedPump.finalized_exit_window`. I require the same completed owner,
clean finalization and actual published manifest before producing window data.
My shared owner policy uses the concrete registered class. I use the io module
attached to the loaded controller_owner module; it holds that class binding.
My fixture adapter retains plain-Pump data mode and shares the actual-owner
checks with the finalized window path.

I compare published manifest bytes to the owner's independent byte count/SHA
and exact serialized payload. I open without following symlinks or waiting on
a FIFO, require a regular file and compare device/inode against the publisher's
original temporary-file descriptor. These are source-host file identity checks.
Artifact readback must transfer byte/hash custody and retain the original inode
as provenance; extracted collector inodes have different identities. The check
is point-in-time, on the source host, within my single-controller trust boundary.
Owner subclasses overriding final_manifest are outside that contract. A later
writer can change files; independent ZIP readback must re-establish byte/hash
custody.

I require every process in the product owner to have clean, unforced capture,
matching cached fields and exit state, clean EOF/retention, and current stream
bytes matching the final manifest. I hash and parse the same retained snapshots.
I derive phases from captured stderr and reject stdout phase markers, glued
markers and unterminated output according to the existing phase parser. I
then run the bound v2 window builder/checker. Caller phase assertions cannot
replace those captured bytes. The supplied child PID still needs independently
validated native query/identity context.

My controls include changed published bytes, symlink/FIFO/replaced-inode
manifests, altered stream hashes, cached clock rewrites, wrong child identity,
missing/extra owner labels, forged owner classes, late close-custody failure,
and clean versus forced/erroneous/changed auxiliary captures. Native controls
and the product capture must use separately finalized owners: every process
in the product owner must satisfy the clean-capture policy.

I retain44final-custody/68watched-Pump/47queue/75original-Pump/70owner/
30owner-fixture/59adapter controls, each passing on Python3.15, Python3.12 and
optimized Python3.15. Each suite's three outputs are byte-identical. These
controls use real pipes and modeled Popen/queue/PID operations. I compile or run
no product or C helper; Darwin exit queues and PID signals remain modeled.

My final restricted review,
`current-postreport-final-custody-fixed-1298-review.json`, approves partial
source retention with no blockers. Its invocation exits0without timeout and
binds unchanged before/after source hashes. I retain the initial review and both
before-source sets. The final review's optional end-to-end unterminated-stream,
removed-label, missing-stamp arming and inner early-retention controls remain
on my roadmap for complete-controller qualification. This approval grants no
whole-observer or native execution approval.

I still need the complete provider/source/tool/image/SDK controller, native
lifecycle/held-writer/CLOEXEC/signal/clock controls, independent native identity
and sample/report binding, whole-observer review before workflow installation
or hosted execution, and artifact ZIP readback. My returned data keeps native
identity/stack/observation, original-gate, adoption and release flags false.
The failed Darwin emitter gate, all three #1322 paths in5.1, all55commitments,
product9d7ce352cabbc374fae0e3d7bfbe5f21908f66c3 and Puck's module-builder
ownership remain unchanged.
