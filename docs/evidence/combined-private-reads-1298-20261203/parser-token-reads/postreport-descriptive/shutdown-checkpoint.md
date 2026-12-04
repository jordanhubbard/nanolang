# My shutdown and source-admission preparation checkpoint

I continue #1298 from `435f739b49e178f206c73f7817bcbbcc8167c31a`.
My product source remains `9d7ce352cabbc374fae0e3d7bfbe5f21908f66c3`.
I change no `src`, `src_nano`, `Makefile.gnu` or `tests` input, compile or execute
no local native product/helper/sampler, and install no workflow.

I keep one5second cleanup deadline per child across initial cleanup, fallback
and the final cleanup pass. After a fallback owned-group kill I allow delayed
termination/reaping within that same deadline. I preserve the original parent's
300/10second policy after observation refusal and allow a clean exit notice to
precede later successful pipe EOF. Persistent drain failures retain bounded
error detail and lead to explicit cleanup at the original absolute deadline.
My delayed-kill and unresolved-owner models assert the first deadline is reused,
only one cleanup call/forced action is needed, and shutdown ends by that deadline
plus one10ms model tick. These establish model behavior, not native latency.

An unresolved owner raises `UnclosedOwnership`, a `BaseException` retaining the
actual owner, primary failure and forensic manifest. I chain the primary and
preserve installed cancellation handlers while ownership remains unresolved.
My controls cover cancellation and ordinary-refusal primaries and compare the
actual forensic file. A future standalone main must immediately take its fatal
hard-exit path, with no new phase or product attempt. That entry point remains
absent; ordinary SIGTERM is still deferred while these handlers are installed.
The model recovers deliberately live fake children only after saving/asserting
the fatal result; it signals no kernel PID.

I factor my existing exclusive/fsync/hardlink JSON writer into `publication.py`
and use it for owner custody and product packets. I check short writes and
length, preserve primary exceptions through temporary-unlink failures, and
retain temporary path/removal state and observed link count. I publish a normal
or refused packet before returning or raising when storage permits. Publication
failure preserves manifest/storage evidence and refuses the packet. A new
process-ending signal after owner restoration can interrupt publication; the
future main/reader must refuse missing packets. I establish no directory-fsync
or crash-durability guarantee.

My first actual review finds a blocking post-link failure: a temporary-unlink
error can occur after the destination already contains a data-valid packet.
The raised caller result then refuses. I retain that review and the rejected
source in `shutdown-before-readback-fix/` and implement its Option B:

- Every packet declares that caller outcome and clean publication readback are
  required. A post-link failure continues to raise and marks the raised packet
  file non-authoritative.
- Mandatory `publication.readback` checks exact actual caller bytes/hash, clean
  storage, a regular single-link file with matching source-host identity/size,
  absent temporary path and no leftover `.owned-capture-*` files.
- Real-writer controls exercise successful linking followed by failed unlink
  through both the writer and product controller. They retain the original disk
  bytes, two links, leftover path, storage evidence and refused caller result,
  and reject readback. A different caller outcome still refuses after leftover
  removal. A same-byte replacement with a deliberately different inode refuses.

I also prepare `native_admission.py` for the future main. It requires the fixed
Darwin ARM64 root, actual original product HEAD/tree, the actual environment and
canonical hosted job identifiers, unchanged frozen provider/guard definitions,
and the reused frozen1394-source guard before reading the pinned provider.
It rechecks source/environment/job custody before and after provider reading.
The environment identifiers are custody data, not authenticated host attestation.
My37controls exercise canonical/invalid data and early host/root refusal with
no Git or native tool invocation. I do not exercise or qualify this component's
native positive path, `unchanged()` or `read_provider()` on the hosted root.

My [replay](shutdown-replay.json) retains51actual runs and2880source/data checks
across Python3.15, Python3.12 and optimized Python3.15. Each suite's output is
byte-identical across modes in `shutdown-controls/`. Per mode I pass75original
Pump,70owner,30owner/fixture,59adapter,68watched Pump,44finalized-window,136status,
21report-file,57product-controller,30shared-publication,37admission-data/early-
refusal,16forensic-finalization,3teardown-deadline,1publication-cancellation,
47queue-model,130exit-window and136phase-window checks. These use real pipes and
files with modeled Popen, queues and signals. I correct the earlier model's
fallback clock seam to call `clock.now`; I preserve the previous source.

My final actual restricted review approves partial source/data retention with
no blocking findings. I recompute its before/after source hashes and every
retained test-output hash; [my checkpoint receipt](shutdown-checkpoint.json)
binds the approval and replay. I retain the first rejected review and its
48-run source/data replay separately. Component approval grants no execution
approval and accepts no absent whole-main integration.

I keep the remaining gates open: GIT_* environment-redirection hardening,
native source-admission positive qualification, provider restoration, selected
tool/SDK admission, same-job collector/control continuity, native lifecycle/
identity/sample/clock/10ms-latency/filesystem controls, actual fatal entry-point
shutdown, independently bound packet/manifest/caller outcomes and artifact ZIP
readback, whole-main implementation review, CLI and workflow. The reader must
independently enforce mode/uid, single links and manifest/forensic custody,
including real post-link manifest failure. Source-host inode checks are local
point-in-time custody; same-uid file checks establish no isolation.

I grant no accepted descriptive packet, physical-exit bound, interior epoch,
CPU/cleanup cost, speedup, original-gate pass, adoption or release acceptance.
The original Darwin bootstrap emitter gate remains failed. I keep all three
#1322 paths in5.1 and all55release commitments unchanged. Puck's
`module_builder.c` remains untouched at
`bb1485f6d941ee5357b8cb76c249e4bd6cbfca4545d6934048915c703c3325cc`.
