# My approved byte-store coding decisions

My actual V2 design review approves reader_tree.py/check_reader_tree.py coding
only. V2 supersedes V1 root/mode/error rules; all non-conflicting real-FS/FIFO/
failed-read/no-assert/3.12/3.15/3.15-O test obligations survive. I also run3.12-O.

I close the guard advisory with a non-blocking _thread.Lock, without starting
threads. Only the acquirer releases it. A nested/foreign-thread close latches and
refuses without closing any descriptor. The active owner cleans transient FDs;
its later close/__exit__ releases ROOT. I claim no concurrent-use success.

I compare directory marks before listing and after the scandir iterator closes.
read requires an exactstr path in the indexed file set. I require the necessary
O_DIRECTORY/O_NOFOLLOW/O_CLOEXEC/O_NONBLOCK constants; O_NOCTTY is added where
available. Root controls mean Unicode Cc (C0, DEL and C1). ROOT is in the inode
alias set; every descendant must share its st_dev. I provide no cross-device
fallback or repair. Empty dirs remain internal marked data, not public file rows.

The normalizer can best-effort raise a fixed refusal after allocation/cleanup;
severe allocation/interpreter failure can defeat constructing any new exception.
I retain no preallocated exception or traceback. The later reader treats every
TreeRefusal as terminal, never resumes/retries it, and cannot infer a native-owner
classification from it. A newly arrived cancellation during __exit__ cleanup is
intentionally subordinated to an already active caller primary exception.

The reviewer correctly notes that an OUTER caller's active exception can become
__context__ even after my internal raw handler has ended. My retained pure Python
context probe demonstrates a stronger fixed-refusal helper: AFTER leaving all raw
handlers, raise the new fixed TreeRefusal fromNone, catch ONLY that newly created
fixed class, clear its __cause__/__context__, and bare re-raise the same fixed
object. No raw exception is bound, copied, formatted or stored. I test both ordinary
and caller-handler contexts. I make no frame-local introspection isolation claim.

My original product source authority is concrete: the complete git ls-tree -r
is118,559,218bytes/678,632entries, SHA25654a8be6cd022b6267c5bea208c1e3e844612119cadcef13a25015e3a26b58ab4,
with19quoted paths. It is distinct from1394guarded non-evidence source files.
I rehashed its exact private copy on shared storage and keep it OUTSIDE Git;
reader-source-authority.json binds it and the original commit object/tree. Future
source-tree reconstruction/parser memory and actual observer retention/cost must
cover that size/quoting, rather than assuming a tiny source list. This adds no
native acceptance or widened original deadline. The first byte-store1GiB file cap
covers its size; full-reader schema/pure-kernel/ZIP/outer-policy work remains open.

My active-action model exposed a source bug before review: denying a reentrant
close latched failure, but the already active index still performed16filesystem
queries before its final guard. I retain the old source and its exactSHA plus a
red/new-green regression. Every new open/stat/fstat/read/scandir step now checks
the latch immediately; only tracked descriptor cleanup remains permitted. This
stops synchronous reentry. I claim no atomicity between a guard and a kernel call
against hostile concurrent interpreter mutation or arbitrary asynchronous failure.

check_reader_reentry.py executes only two authored library revisions as trusted
regression source, with the old snapshot pinned before loading. Production Tree
imports only stdlib and executes no artifact source. The regression is not a
production loader or evidence that imported capture code is safe.

## My first source-review corrections

I retain the actual changes-requested implementation review and its source/data
snapshots. I replace swallowing-mock-only latch controls with external call-count
spies over open/stat/fstat/read/scandir. The check happens OUTSIDE my library's
normalization. A deliberately removed-guard variant returns bytes after failure
and makes that spy go red. I isolate read/verify digest checks by neutralizing
file-mark comparison after a real same-size write; deleting only those digest
checks makes the deliberate variants accept changed bytes, as expected by the
negative control. I remove no original product assertions or deadlines.

I also repair two lifecycle defects: repeated __init__ now refuses BEFORE changing
any field, so it cannot lose an owned root FD or reset a latch; a failing reuse/
foreign __enter__ releases no earlier owner's root. Enter-failure cleanup closes
ROOT only if that invocation started the acquiring enter. My preserved constructor
probe records the prior lost-FD/second-entry defect; current models cover live,
indexed, failed and closed objects, plus foreign enter and one cleanup.

The query regression now observes readdir and entry.stat as well as the five OS
functions. It injects refusal at UID, iterator creation and iterator-next return;
current source makes zero subsequent queries. Removing only the next guard or
only the entry-stat guard goes red. The earlier16-query result observed the five
OS functions only; the enhanced UID probe additionally sees readdir/entry.stat.
These are authored source variants, not captured artifact code.

I test real late close after data AND EOF reads, iterator-close failure, root UTF8
byte caps/modes, non-ASCII descendants, modeled foreign UID/device descendants,
ancestor symlink replacement, and depth24 under RLIMIT64 with peak FD observation.
The streamed total ledger is defence in depth: accepted exact-size framing makes
actual accepted bytes equal bounded declared sizes. I test growth/early EOF and
exact/over limits; I do not claim an independent accepted overrun path when those
stronger framing/preflight checks already refuse. Ancestor metadata churn may
cause a safe false refusal during stat/open; it is not retrospectively labeled
infrastructure or repaired with an automatic retry.
