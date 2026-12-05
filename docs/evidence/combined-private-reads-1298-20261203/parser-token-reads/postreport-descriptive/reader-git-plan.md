# My independent original-tree correspondence

I continue #1298 from98c8d447071633869ef51e0abbce688794e2dbd8. My bounded byte store
is approved; full-reader steps2through5 remain open. I now add reader_git_tree.py,
its source/data controls and evidence. I change no existing reader_tree/entry/
bootstrap/run/Git/native/product/C or Puck-owned module-builder. Actual restricted
design approval precedes code, source review precedes landing. I execute/build/
preprocess no local native helper/product/C, install no workflow and dispatch no
hosted observer. All55/three#1322paths5.1/product9d/originalbounds/failedgates remain.

## My purpose and trust domain

I reconstruct Git tree object identities from the complete retained default
`git ls-tree -r` byte listing. I compare the derived root to the tree of the exact
original commit object. This authenticates mode/name/blob-ID structure under the
existing Git object-identity assumption. It does not read/validate the named blob
contents, execute source, open decoded paths, validate provider/job/host identity,
or grant original-gate/native/adoption/release acceptance. Directory names in
this listing are DATA; the artifact byte store's ASCII/case-fold path policy does
not apply to them. I preserve case and arbitrary non-NUL filename bytes.

I expose stateless derive(raw) and verify_original(raw,commit_raw). Both require
exact bytes, not str/bytearray/subclasses. derive returns fixed data-only statistics
and root_oid; it makes no original-commit claim. verify_original additionally
hashes the bounded raw commit object with its Git header, requires the exact
product9d7ce352cabbc374fae0e3d7bfbe5f21908f66c3, requires its first line to name
b1c806d7b08aae74c908de94859d82bcddac6c2e and requires the independently derived tree
to equal it. I do not take caller-supplied expected product/tree overrides.
No constant raw-list SHA/count shortcut can replace this derivation.

I report structure correspondence separately from blob_bytes_checked=False,
provider_packet_checked=False, independent_full_reader_checked=False,
whole_main_approved=False, native_execution=False and release_accepted=False.
The original provider job144958147517 remains FAILED. A matched root is not a
claim that the original command passed or that the future diagnostic ran.

## My documented format and bounded decoding

I use Git's documented default mode/type/object-ID/TAB/path listing, and its
core.quotePath=true C-style byte quoting. I use directory-aware sibling ordering
and raw tree entries containing mode, basename, NUL and20binary object-ID bytes.
I implement these independently; I do not copy or execute Git's implementation.
My primary format references are [git-ls-tree](https://git-scm.com/docs/git-ls-tree),
[Git objects](https://git-scm.com/book/en/v2/Git-Internals-Git-Objects),
[Git quoting](https://github.com/git/git/blob/master/quote.c) and
[Git name ordering](https://github.com/git/git/blob/master/tree.c).

My production limits are256MiB input,1MiB raw commit,1,000,000blob rows,
1,000,000inferred directories INCLUDING root, depth64components including the
file basename, component255decodedbytes, decoded path4096bytes,256MiB aggregate
live frame-body payload and1GiB total tree-header-plus-body bytes hashed. These
are fixed library caps with no public widening option. Tests may reduce caps.
Logical byte budgets do not claim exact allocator/RSS use under Python/OOM.

I parse lines incrementally with bounded find/slicing, not splitlines or a whole
file trie. Each nonempty row ends LF and has exactly6mode digits, a space, 'blob',
a space,40lowercase hex ID bytes, TAB and a path. Only100644/100755regular blobs
are supported, matching the original listing. Tree rows (-t), symlinks, gitlinks,
long/abbreviated IDs, size columns and NUL-delimited forms refuse. The max encoded
row (excluding LF) is53+4*4096+2bytes. Empty raw input derives the empty tree only;
it cannot pass the pinned nonempty original tree check.

An unquoted path admits printable ASCII except quote/backslash, including spaces.
A quoted path uses double-quote delimiters and Git escapes for BEL/BS/TAB/LF/VT/FF/
CR, quote/backslash, or exactly3octal digits with value<=255. I re-encode the decoded
path with canonical core.quotePath=true rules and require byte equality to the
input field: no unnecessary quoting/escape aliases, raw controls/high bytes,
unknown/short/overflow escapes, trailing garbage or embedded NUL. I decode bytes,
not Unicode and not Python string escapes. Paths split ONLY on decoded '/' and
require nonempty components, no '.'/'..', no leading/trailing slash, and the
bounds above. Control/high bytes inside a component remain data and are never
passed to filesystem APIs or a subprocess. No whitespace stripping is applied.

## My iterative Merkle reducer

I maintain only active directory frames and their already completed child entries.
A frame holds its basename, bytearray body, last sibling name/key and child count.
Before opening a new frame, I close all frames beyond the common directory prefix
with the new decoded path. I hash a completed frame as a tree object using its
exact body length, then append its mode40000/basename/raw20byte-ID entry to its
parent. Blob rows append mode100644 or100755/name/raw20byte-ID to their parent.
I close all remaining frames and root at EOF. I never recurse on Python's stack.

Each append checks a strict Git sibling key (name plus '/' for directories,
name plus NUL for files), rejects a repeated basename even across file/dir kinds,
and accounts its exact body bytes BEFORE extending. Strict sibling ordering
rejects duplicates/reopened or reordered subtrees. File/directory prefix conflicts
refuse. I also require successive complete decoded leaf paths to increase in
byte order, so no duplicate/out-of-order leaf can hide in another frame.
Empty directories are not represented by recursive -r output; any omission of
an empty tree would change the pinned original root and therefore refuse.

I count inferred directories/rows before allocating/accepting another item. A
finished child body is released after hashing and replaced by its one parent
entry; aggregate live body payload is decremented accordingly. Hash work includes
header and payload and is bounded BEFORE hashing. The result includes rows,
directories, quoted paths, max depth and raw-list bytes/SHA256, not a mutable
678,632-entry mapping or decoded file names. Future selected-blob/source-content
bindings remain a separate reader task and cannot be inferred from these stats.

## My error and source/model controls

I import stdlib only. No filesystem/network/process/exec/importlib/eval/pickle or
callbacks exist in the library. All internal parse/limit/hash failures abort the
call with one dedicated fixed-text GitTreeRefusal, best-effort under allocation
failure. I catch without retaining raw exceptions and construct the fixed refusal
outside their handlers. As in the approved byte store, a helper clears only the
new fixed exception's cause/context and bare re-raises, including caller-handler
contexts. No raw path/data/exception is formatted or stored. The function is
stateless: there is no partial result, resumed parse or cached successful prefix.

I use independently generated small Git hash-object oracle fixtures (read-only
Git plumbing run by the development driver, outside the checker) for tree framing,
mode changes, directory/file ordering and quoted/high/control byte names. Test
checkers themselves forbid process/FS reads during library calls. Mutations cover
malformed/alternate quoting, row grammar/modes/IDs/newline, duplicate/reordered/
prefix-conflicting paths, exact/over bounds, work/live-body limits, wrong commit,
wrong root and raw-list changes, plus fixed errors without payload/context. I run
the same explicit checks on isolated3.15/3.12 and both optimized modes, no asserts.

I also reconstruct the ACTUAL118,559,218byte/678,632entry original listing, with
19quoted paths and observed encoded-path max394/depth11, from its rehashed private
shared-storage copy. It must derive b1c806d7... and bind the exact original282byte
commit. I keep that large file outside Git. This is real data correspondence,
not native/provider/whole-reader or runtime-cost qualification. I retain original
input/source hashes, model outputs, actual reviews and independent digest readback.
