# My bounded reader byte-store checkpoint

I continue #1298 from6a3486a9d5c096e604e38ea44b77816dce2ff406. I implement
reader_tree.py, with real-FS controls and authored old/new/mutant source regressions.
I retain actual restricted V2 design, corrected implementation and final advisory
approvals, plus the earlier changes-requested designs/tests. Reviews use only
Read/Glob/Grep, empty strict MCP, no execution/edit/network/delegation and900s.
I grant no full-reader, launcher, ZIP, whole-main or native acceptance.

My current8runs/1736checks comprise429byte-store controls on each of3.15/3.12 and
both optimized modes (1716), plus5regression rows in each mode (20). Current arrays
match in all four modes and stderr is empty. Independent readback verifies source,
stdout, retained snapshots and review-input hashes. Tests use explicit checks,
real private tmpfs files and a lowered FD limit, with no product/helper/C execution.

I enforce lexical/root-component nofollow admission, current-reader UID/mode/
identity custody, a bounded worklist and fixed FD budget, streamed byte/EOF/hash
framing, immutable file tuples, checked read and full reverify. I retain only ROOT
between actions. Failure latches; later data queries refuse. Root cleanup is one
clear-before-close attempt and preserves an existing caller primary error.

I retain the initial active-reentry bug: the first observer counted16OSqueries
after refusal. My enhanced regression also sees readdir/entry.stat. Current source
makes none at UID, iterator-create or iterator-next injection; dropping either
iteration guard exposes a query. Constructor reset and reused/foreign enter no
longer lose/close an earlier root. I record all discovered defects on the roadmap.

My first test review rejected swallowing-mock-only noIO controls and metadata-
masked digest controls. Corrected external spies assert zero calls outside library
normalization. Deliberate guard/digest-removed variants go red. I retain late-close/
iterator-close, FD reuse, root and descendant UID/device/mode/path/cap, ancestor
symlink and actual-growth cases. Width4096 and depth24 pass under RLIMIT64; the
observed peak stays within3explicit plus1scandir FD. Unchanged adapter positives
and isolated group/other-write modes are included. I do not claim separate mutation
proof for every primitive guard or call-count proof for every adapter branch.

The original commit object hashes to9d7ce352cabbc374fae0e3d7bfbe5f21908f66c3 and
names tree b1c806d7b08aae74c908de94859d82bcddac6c2e. Its complete recursive tree is
118,559,218bytes/678,632entries, with19quoted paths, SHA256
54a8be6cd022b6267c5bea208c1e3e844612119cadcef13a25015e3a26b58ab4.
I retain/rehashed those exact bytes on shared storage OUTSIDE Git. Current library
indexed, read and reverified that real file. This checks byte handling on this host,
not source-tree semantics, provider retention cost or native qualification. The
1394guarded non-evidence source entries are a different subset.

My complete producer-source catalog records9publication calls and22literal return
schemas across7unchanged producers. Dynamic reference closure is not complete.
I call no live-owner-only binder in this independent byte store, execute no artifact
code, create no workflow/hosted attempt and change no existing entry/bootstrap/run/
Git/native/product/C or Puck-owned src/module_builder.c. All55 commitments, all
three#1322paths5.1, original product and original300/10/2bounds remain intact.

Reader steps2through5 remain OPEN: exact producer schemas/consumed-set coverage,
trusted external diagnostic outcome distinct from original FAILED job144958147517,
source/provider/tree correspondence, all raw six-control/product relations, bounded
ZIP transport, final verify/close/CLI/readback and whole-reader/whole-main reviews.
Native original-platform repair, full release/adoption and security#1076 stay open.
The tree library does not replace any of these. Its explicit source-model residuals
include ACL/xattrs, timestamp granularity, privileged/hostile concurrent changes,
ancestor churn/swap, allocation failure and the syscall/FD-registration aperture.
