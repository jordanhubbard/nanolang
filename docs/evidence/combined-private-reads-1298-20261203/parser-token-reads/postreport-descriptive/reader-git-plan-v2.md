# My controlling Git-tree design corrections

I preserve reader-git-plan.md and its actual changes-requested review. This file
controls its remaining ambiguities. No runtime Git-reader file exists yet. My
scope remains source/data only; all existing code, original55/three#1322paths5.1/
product9d/Puck/originalbounds/failed-original/native/workflow gates remain intact.

## My independent end-to-end oracle

I retain the19read-only hash-object fixtures for binary framing. I additionally
permit ONE isolated development-driver write domain: a fresh throwaway bare Git
repository on private tmpfs, deleted after fixture capture. I force SHA1object
format, an empty template/no hooks, no global/system config, a private HOME/XDG
and remove inherited GIT_* settings. The driver names /usr/bin/git explicitly.
No production repository, original data or retained artifact is modified.

I use git mktree --missing -z with placeholder blob IDs and real child tree
objects. Names contain a fixed prefix/suffix around each byte0x01through0xFF
except slash (254names), so even the dot byte forms a valid basename. NUL and
slash are not Git filename bytes. The fixture includes a.b next to a/x, a- next
to directorya, a0, and mixed100644/100755 modes. I capture real git ls-tree -r
with core.quotePath=true plus the actual root OID and input byte names as data.
I require derive(stdout).root_oid to equal that independently emitted OID.
The checkers/library themselves still launch no process or filesystem read.
The scratch oracle is a reversible fixture write, not a native product/helper/C
build or an observation. I retain commands/version/source hashes and outputs.

## My immutable API and cheap original check

I return an actual frozen-slots dataclass with named scalar fields: root_oid
(exact lowercase40hexstr), raw_sha256(exact64hexstr), rows/directories/quoted_paths/
max_depth/max_encoded_path/input_bytes/hashed_tree_bytes/peak_live_body_bytes
(exactints), original_commit_checked and source_tree_git_correspondence_checked
(exactbools, False from generic derive and True only after verify_original).
Fixed flags blob_bytes_checked/provider_packet_checked/independent_full_reader_checked/
whole_main_approved/native_execution/release_accepted stayFalse. I expose no map
of paths or mutable parser state. Frozen does not claim isolation from hostile
Python introspection/object.__setattr__ in the trusted caller interpreter.

verify_original checks COMMIT FIRST: exactbytes and exactly282bytes, hashes the
Git commit header+body to9d7ce352cabbc374fae0e3d7bfbe5f21908f66c3, and checks its
first line equals 'tree b1c806d7b08aae74c908de94859d82bcddac6c2e'. Only then it
derives the listing and compares its root. A captured mock call count outside
normalization proves wrong-commit inputs never enter the large derive. The checker,
not the library, compares the actual118559218bytes/678632rows/19quoted/maxencoded394/
depth11/rawSHA256 facts. No observed-count/hash shortcut enters the derivation.

I use ordinary protocol SHA1 via hashlib.sha1(usedforsecurity=False), not sha1dc
collision detection. Correspondence assumes no adversarial SHA1collision; I grant
no collision-attack resistance, authenticated host or signing attestation. A SHA1
constructor failure is a fixed refusal, with no alternate hash fallback.

## My exact grammar, ordering and errors

Input is empty or ends LF. EVERY row including the last ends LF; an empty row
refuses. I never skip/strip rows or bareCR. DEL/ESC must use canonical octal177/033
inside quotes and refuse unquoted. All canonical letter-escape and high-byte
values are independently exercised by the scratch Git listing. Existing strict
bounds, byte components/quoting, regular-blob modes and object framing surviveV1.

I retain both full decoded-leaf byte order and directory-aware sibling checks.
For otherwise valid hierarchical regular-file paths these orderings agree; I do
not fabricate a public input that satisfies one complete ordering but violates
the equivalent other. I test sibling-key refusal in the private append kernel
with the leaf guard out of the call path, and a deliberate leaf-order-guard-disabled
variant rejects a/x,b/y,a/z through sibling ordering. Both file-then-directory
and directory-then-file same-basename conflicts refuse, not merely duplicate
full paths. Exact/over depth/component/path bounds and an empty derived tree
rejected by the pinned-original-root check are explicit cases.

The fixed budgets remain256MiB input vs118.56MBobserved,1Mrows vs678632,depth64
vs11,256MiBlive body payload and1GiBtree hash work. The actual run reports real
inferred-directory count, peak logical live-body bytes and tree-header/body hash
work rather than assuming a tens-of-MB estimate. I count only logical payload,
not exact allocator/RSS. When closing a frame, I release its body reference after
hashing and before charging/appending its compact parent entry.

I catch Exception only and construct a fixed GitTreeRefusal outside its raw
handler, clearing context on only the new fixed exception as in the approved
byte store. KeyboardInterrupt/SystemExit/otherBaseException propagate unchanged;
there is no live owner or mutable library state to resume. Exception allocation
under severe MemoryError is best effort; I retain no preallocated traceback.
All original public-error/privacy/cap/mutation/real-data/4Python-mode obligations
survive unless explicitly replaced above. Actual source review precedes landing;
full-reader/provider/blob-content/outcome/ZIP/CLI/whole-main/native acceptance
stays undone regardless of this component's result.
