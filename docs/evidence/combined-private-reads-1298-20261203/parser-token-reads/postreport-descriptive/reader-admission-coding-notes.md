# My admission reader implementation boundaries

I use the exact nine restoration keys from native_controller.RestoredFiles._install
and the exact nine metadata keys from observer_file.identity/snapshot. They are
constants in reader_admission.py. Restoration metadata has device, inode, size,
links, mode, mtime_ns, ctime_ns, path and sha256. It has no UID/GID; unrelated Git
or byte-store stat formats do not grant a missing restoration UID proof.

Absolute source paths are checked lexically against the fixed source root plus
the policy's independently checked relative path. RUNNER_TEMP instead has an
explicit canonical absolute ASCII check, allowing ordinary POSIX spaces and no
empty, dot, dot-dot, control, NUL or trailing-slash component. I never open it.
The policy plan carries exact path/bytes/sha256/mode rows in producer order;
file-map keys and every record match the policy, not a copied intent claim.

The strict vm_stat parser may reject text the frozen parser admitted. It cannot
admit different page-size/available values. A corpus from the actual frozen
function covers wrapped numbers, duplicate counters, extra page-size mentions
(including a misleading first one) and trailing junk. Strict counter/line guards
reject those cases. Integer AND floating threshold guards are deliberately
stricter than the original float asserts. Disk equality is inclusive, memory
equality strict. Independent guard-disabled cases isolate a float-only memory
failure and integer-only disk failure at large representable integer boundaries.

The library reads only its bytes arguments, not the provider ZIP. Trusted evidence
and model generators separately read the fixed ZIP and record its length/hash;
independent readback rehashes each policy member again. This read restriction
concerns the reviewer's read-only scope, not a prohibition on operator data checks.
The checker rewrites neither policy nor model/receipt. It runs in all four reader
modes. Frozen producer/resource extraction happens in the unoptimized generator;
compile(optimize=0) preserves assertions. The extra model generator explicitly
refuses optimized startup. Reader -O tests do not disable producer assertions.

Original-root source identities are modeled. A separate explicit private policy/
root model uses actual local RestoredFiles install/evidence/verify on tmpfs,
writing original Mach-O bytes but never executing them. Reader tests consume
those reports as data without changing their captured paths to downloaded paths.
Both cases keep all source-host observation/native/full-reader claims false.
The claimed temporary path, MemTotal, disk raw statfs and f_favail remain
unauthenticated or unrecorded; no full preparation semantics follow.

All existing reader/producer/native/C/Puck code stays unchanged. Full reader,
whole main, native platform, security, adoption and release remain open, including
all 55 commitments and all three #1322 paths in 5.1 and the original failed job.

I preserve the first source approval and four 341-check runs. A separate operator
probe showed that ignoring an unknown malformed Pages row can admit text the
frozen cross-line regex cannot read; Python splitlines also recognized separators
that re.M does not. I now require printable ASCII/TAB/LF, split only LF and validate
every Pages-prefixed row before selecting target counters. A second corpus from
the actual frozen function covers the unknown cross-line row and all eight extra
splitlines separators. The old reader accepts each; the corrected reader refuses.
Strict refusal may exceed the frozen parser, but an admitted reading must agree.

The seven refresh byte positions are a caller obligation, not independently
identified by resource JSON. The checker pins label order to its own literal and
shows reordered bytes do not gain observation authentication. The full reader must
map root resource references to these positions before calling this binder.
A temporary path equal to another queried path is not authenticated here; full
entry/layout policy remains responsible for the source environment and overlaps.

I also add restore-side interrupt identity, 0600-to-0700 mode swaps, low-free
RUNNER_TEMP and /tmp, timestamp range boundaries and static import/no-CLI checks.
Named IO spies remain regression guards over named calls, not universal proofs.
The core imports only dataclasses, hashlib, re, stat and the pinned reader_roots.
