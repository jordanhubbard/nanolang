# My bounded reader-tree controlling rules

I preserve reader-plan.md and its actual changes-requested review. This file
controls the first byte-store contract only. Full-reader steps2through5 stay
unfinished; no tree prerequisite replaces them. No runtime reader code exists.
All existing entry/bootstrap/run/Git/native/product/C, Puck ownership,55/three#1322
paths5.1/product9d/originalbounds/failedgate/native/workflow restrictions remain.

## My root and finite state

Tree(root) stores its argument and initializes state, with no filesystem IO. It
requires POSIX and checks support for os.open/os.stat dir_fd, os.stat
follow_symlinks=False and os.scandir(fd), plus callable fstat/read/close. Unsupported
APIs refuse; I provide no pathname fallback. A module-private _uid() helper calls
os.geteuid for test substitution; no constructor/CLI UID override exists.

The root argument is an exact str, strictUTF8, nonempty/non-'/', absolute, at most
4096UTF8bytes, with no NUL/control chars, '//', trailing slash or '.'/'..' component.
Unicode and spaces are permitted in root components, separately from descendants.
I do not canonicalize or resolve. __enter__ opens '/' and then EVERY supplied root
component with dir_fd and O_DIRECTORY/O_NOFOLLOW/O_CLOEXEC/O_NONBLOCK. I reject any
symlink component. The caller supplies the physical path (for example /private/tmp
rather than Darwin's /tmp alias). I close the prior transient ancestor after each
step; only the final admitted root FD survives. I check euid/non-GW on ROOT only,
not all ancestors. I require owner read+execute, no setuid/setgid/sticky bits, and
record root dev/ino/mode/uid/gid/mtime_ns/ctime_ns. Root ancestors may be root-owned
or sticky shared directories; ancestor rename/swap-and-restore remains out of scope.

__enter__ is once-only, consumes before IO and refuses reuse/overlap on the same
object. An enter failure latches and closes acquired FDs because __exit__ will not
run. close before enter prevents later enter. No destructor performs hidden IO.
Only the root FD is retained between actions; directory marks are plain data.
Every action reopens components from that root FD and compares each directory's
full mark. verify additionally reopens the root namespace from '/' and compares
the root mark and held-root fstat. No current inode is equated with source-host
inode evidence from captured JSON. The later full reader keeps those identities
in separate domains and never opens a captured absolute pathname.

## My descriptor budget and entry classification

I enumerate with streaming os.scandir(fd), never listdir/materialized unbounded
listings. I classify each yielded entry with entry.stat(follow_symlinks=False)
BEFORE any open. Only directories and regular files can be opened. Metadata
counts/sizes are bounded as each entry arrives, stopping at cap+1. I compare the
opened FD's full identity/type to that pre-open stat. O_NONBLOCK prevents a FIFO
swap from blocking; type/identity mismatch refuses before any read. A hostile
privileged concurrent device swap can affect open itself, so I claim no such
kernel/isolation protection. That residual does not authorize opening an entry
already classified as a device/FIFO/socket/symlink.

I use a worklist of bounded relative directory paths and marks, not recursive
retained directory FDs. Traversal opens next before closing previous and retains
at most ROOT plus current plus next/file (3explicit FDs), with at most one extra
internal scandir FD. I finish/close each scandir iterator before hashing files or
walking the next worklist directory. I never retain4096FDs. Every transient FD
and iterator is tracked and closed in finally on every synchronous failure path;
I clear/remove its ownership slot BEFORE close and never retry. A close failure
latches, even if all bytes were read. I test4096totaldirectories under soft
RLIMIT_NOFILE64, restoring the original limit afterward, and compare process FD
counts after failure paths. No source model proves arbitrary asynchronous
interpreter failure between a syscall return and recording its Python FD value.

Files require euid, owner-read, nlink==1, no group/other-write and no setuid/setgid/
sticky bits. Any execute bits are allowed and recorded as data, never executed.
Directories require the same owner/mode conditions plus owner-execute; their
nlink is not restricted/marked. Thus0600/0644/0700/0755 are examples, not the only
modes. ACLs/xattrs and privileged security identity are outside this POSIX byte
custody model. Symlinks, hardlinked files, FIFO/socket/device nodes, inode aliases
and ASCII case aliases refuse, without chmod/chown/unlink/repair.

## My counts, names and byte framing

The4096directory cap INCLUDES root. Root depth is0; every relative component
increments depth, for both files and dirs, max24. File count16384 excludes dirs.
An empty tree is a valid byte-store input and grants no full-reader acceptance.
Empty dirs are marked/reverified but absent from the returned file tuples. Each
descendant component is1..200ASCIIbytes matching [A-Za-z0-9_.-], except '.'/'..'.
Every complete nonempty relative path is at most4096ASCIIbytes. No leading/trailing
slash, empty component, backslash, Unicode, control char or drive syntax is accepted.
Aliases use ASCII-lowercase names per sibling set including both file and dir
entries; distinct paths cannot refer to one file/directory inode. I return only
sorted-by-path-ASCII (str,length_int,sha256_str) tuples in an outer tuple, not
mutable internal marks. I test exact-cap and cap+1 for every independent bound.

The1GiBperfile/8GiBtotal caps count ACTUAL streamed bytes on each index/verify pass,
not merely reported st_size. I also preflight declared sizes against these caps.
A hash/read consumes exactly the admitted st_size in chunks<=64KiB, refuses early
EOF, then makes a1byte EOF probe and requires empty. An unexpected probe byte is
counted and refused. Final FD fstat must match the full initial file identity
(dev,ino,mode,nlink,uid,gid,size,mtime_ns,ctime_ns), and final nofollow name stat must
match too. Parent marks are rechecked. No atime is part of identity.

read(relative,limit) has no default limit: exact int (notbool),0..1GiB. It refuses
size>limit before reading; it never returns a prefix/truncated success. Its returned
bytes are hashed against index SHA/full identity. Empty-file read with limit0 is
valid. verify repeats exact enumeration/set/marks and full streamed hashing with
the same bounds; content changes refuse even if metadata is spoofed. Repeat reads
are bounded per call, not by a cumulative lifetime8GiB counter. The later full
reader owns consumed-set/read-count accounting and exact reference closure.

A same-inode content swap/restore is only detectable at the metadata timestamp
resolution available: a before/after equality check cannot prove no transient
sub-tick change. Tests force a visibly changed ctime_ns before restore, with a
bounded observation loop; inability to establish that precondition FAILS the
test, never silently passes. I preserve its original error/evidence. verify's
rehash detects persistent different bytes; timestamp comparison detects the
observable swap/restore. I grant no stronger concurrent mutation isolation.

## My errors, latch and cleanup

index consumes once BEFORE enumeration. read/verify require completed index.
Every public byte operation has a non-reentrant guard before IO. A nested/foreign-
thread action marks failure and refuses without IO; an active outer action must
observe the failed state before returning any result. I make no concurrent-use
success guarantee. All contract errors (bad path/limit, pre-index read, second
index, closed/failed context) latch, as do all BaseException exits, including
KeyboardInterrupt and MemoryError, and any transient close/iterator failure.
No failed action is resumed or reset. Later byte actions refuse before IO.

Because no live process owner exists here, I choose a deliberately narrow library
failure API: ALL internal byte-operation/enter failures, including cancellation,
become a dedicated TreeRefusal with the same fixed text and no raw error payload.
This aborts the later reader; it never retries or accepts a prefix. The later
reader CLI must not infer an original native failure or ownership condition from
this byte-refusal code. No controller UnclosedOwnership class is loaded or handled.

I do NOT rely on 'raise ... from None' inside an except clause to erase __context__:
that only suppresses its display. Instead I catch failures without binding/storing
the exception, latch state, close tracked resources in protected finally blocks,
leave the handlers completely, and ONLY THEN raise the fixed TreeRefusal fromNone.
It has __cause__ is None and __context__ is None. No raw OSError is retained in
object state/exception attributes. Cleanup failures follow the same normalization.
Traceback format tests use a sentinel input-root name and verify it and the root
path do not appear in ordinary full formatted tracebacks. I do not claim to stop
arbitrary caller introspection of Python frame locals or caller-authored source.

close is idempotent, clears its FD before one close attempt and never retries a
possibly reused FD. A standalone close failure latches/raises fixed TreeRefusal
outside its handlers. If __exit__ receives an EXISTING caller primary exception,
it closes and preserves that primary unchanged even if close fails; it never
formats or attaches the cleanup error. That caller exception is not a library
refusal and its payload remains the caller's responsibility. Calling close is
the only permitted IO after a latch, solely to release owned descriptors.

## My remaining full-reader obligations

The reader layer must track consumed files/reference coverage, call final verify
AFTER its last read and BEFORE producing a result, close successfully, and only
then publish a reader outcome. Tree.__exit__ closes; it does not automatically
verify or claim acceptance. The future full layer must enforce that sequence.
All producer schemas, external outcome provenance/policy, provider/product/tree
checks, raw control/product and cross-document relations, pure-kernel adapters,
ZIP transport and final trusted CLI/readback remain undone.

controller_io.check_owner_manifest must NEVER be called by the independent
reader: default require_published=False can returnFalse without refusal for a
foreign object, while require_published=True demands a live actual owner. The
forced/held final binders likewise stay out of the reader call graph. I reuse
only audited pure contracts with explicit data inputs, never a fake pump or
rewritten source-host paths. My original full-reader objective remains intact.
