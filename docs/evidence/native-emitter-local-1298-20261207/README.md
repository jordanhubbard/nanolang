# My local original emitter setup diagnosis

I return to the concrete #1298 failure. My runtime sources still match original
product9d7ce352cabbc374fae0e3d7bfbe5f21908f66c3; I preserve the exact default10second
shadow deadline and300second containing setup budget. I build a fresh normal-O3
C seed with the unchanged Makefile in a detached diagnostic source clone on
/vol1, using local system GCC and two build jobs. The clone shares only immutable
Git objects; all source materialization, objects, static libraries, binaries,
caches, temporary files and logs remain on /vol1. I alter no active source or
Puck-owned module_builder.c. Sparky mac-agent and WebMux services are active.

I run the exact C-seed emitter factory from the existing test once. If it fails,
I preserve raw stdout/stderr and run only one variant enabling the existing
NANO_SHADOW_TRACE/NANO_SHADOW_PHASE_TRACE switches. I retain all default root and
dependency shadows. I use no timeout override, compiler/test source patch,
root-only flag, retry-for-green, sampler, privilege escalation or external host.
The trace variant may see a warmer cache and perturbs timing; I claim no paired
speedup or counterfactual ordinary pass. A failure identifies my next focused
instrumentation or repair; it does not authorize a full-suite replay.

My source tree/OID, clean tracked-source checks, tools, actual image, fixture,
commands and owned process cleanup are recorded with original raw failures.
Completion of this diagnostic is not full native/platform/product/release
acceptance. The full12emitter methods,36native methods,Stage2/bootstrap,
Linux/Darwin/main and all other original gates remain required.

My first native-run review refuses execution. I preserve it unchanged. Its phase
switch finding used a different checkout: `/home/jkh/Src/nanolang/src/main.c` has
no phase calls; my actual reviewed worktree and original9d source do. My
[source identity](source-identity.json) independently compares the actual files
with `git show9d:path`, records exact bytes/hashes and a zero tracked runtime/test/
Make diff. I keep the genuine existing phase switch and require absolute paths
in the corrected review.

I separate the8GiB prelaunch reserve (clone/checkout/build/ordinary/trace) from
small retained-evidence writes, while preserving all mount/canonical/device/
>1000inode checks. Children have zero core allowance and a2GiB per-file ceiling;
a resource refusal is diagnostic failure, never a waived product gate. Both
attempts share explicit fresh `/vol1` NANO_BUILD_CACHE/TMPDIR directories. The
ordinary cache starts cold; the trace may be warm. Git's actual version/hash and
explicit trace-file closure are recorded. I launch the frozen runner only with
`/usr/bin/python3 -I -B` from outside its directory.

My runner retains and reaps its Popen leaders and kills only their owned groups
on cancellation/timeouts. It does not claim to detect arbitrary daemonized
orphans after a leader exits normally. I never signal a numeric PGID after its
leader has been reaped, avoiding PGID-reuse harm; the fixed original Make/compiler
paths are relied upon to join their normal descendants. This is a disclosed
runner limitation, not a full native lifecycle qualification.
