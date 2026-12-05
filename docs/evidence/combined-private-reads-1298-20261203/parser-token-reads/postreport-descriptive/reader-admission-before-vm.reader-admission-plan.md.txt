# My restoration and resource admission reader

I continue #1298 from 793419d96e1906a56b2a05e684dd8e0c0d857517. I add only
reader_admission.py, check_reader_admission.py and their evidence. I preserve all
existing reader/producer/native/C/Puck source, the 55 commitments, all three #1322
paths in 5.1, original 9d, failed job 144958147517 and original bounds. Actual
restricted design approval precedes runtime edits and source/model review precedes
landing. I run no native helper/product/C build, preprocessing or execution,
workflow installation or hosted observer dispatch.

## My two pure record binders

verify_restore(intent_raw,restored_raw,policy_raw) takes exact bytes. My trusted
code pins restoration policy SHA256
713d143d7b6fbb55ef66d1d05872e7bad62f79c8e0518f2a06bbb6d81f4ddd59.
The separately admitted policy DATA comes from the exact 73,993,603-byte/f2b8
original provider ZIP: 13 paths, 52,644,168 bytes, six images, six host generations
and the generated index. The generator rehashes every member and records its own
source hash. I check policy kind, original product/source root/run/job/artifact and
ZIP identity, exact ordered entries and strict field types. No artifact-selected
policy, approval boolean or public pin override grants authority.

I parse the complete original restore-intent document and the restored subobject
from documents/prepared.json. A future strict whole-prepared parser must reject
duplicates BEFORE projecting that subobject and bind its original bytes/storage;
this binder does not validate the full prepared document. I reuse reader_roots'
bounded JSON, key/type/path and exact-type equality helpers from separately pinned
code, with a 1 MiB input limit here. I do not modify their limits or execute code
from any artifact. Ordinary failures normalize to a fixed AdmissionRefusal with
no payload/cause/context; KeyboardInterrupt and SystemExit propagate unchanged.

The intent schema is exactly root/complete/files/plan: fixed original source root,
complete False, empty files and the exact ordered 13-entry plan. The restored schema
is exactly kind/complete/files/source_host_identity_only/native_execution_approved,
with its fixed kind, True completion/source-identity-only and False execution flag.
The file map is exactly the plan's paths. Each nine-field restoration record binds
its absolute source-host path, device/inode, expected byte/hash/mode, complete True,
written count and nine-field metadata. Counts/hashes/modes match the policy; file
and metadata IDs agree; IDs are distinct across live restored files; regular type,
one link and exact requested 0600/0700 permissions match. Timestamps are bounded
integers; bool is not int. I never open source-host paths or compare their inodes,
mode or IDs with transported copies. UID/GID are not recorded by observer_file;
I do not invent a UID proof from their absence.

verify_resources(original_raw,normalized_raw,refreshes) takes two exact byte strings
and an exact seven-tuple in fixed six-control/product order. Each JSON is at most
1 MiB. Original and normalized values match by exact types, not just Python equality.
Every receipt has exactly disks/memory. Disks are three exact path/free/total rows:
fixed original source root, one claimed canonical absolute RUNNER_TEMP path, /tmp.
The claimed temporary path stays equal across all nine records; I do not call it
authenticated environment or open it. Counts are exact integers, 0<=free<=total,
free>=20 GiB and free/total>=10 percent. Memory has exact MemTotal/MemAvailable/
vm_stat/page_size fields, positive totals/page sizes and available/total>10 percent.
I enforce integer cross-products AND the original producer's float predicate, so I
do not admit a boundary its own frozen code would refuse. No deadline changes.

I independently rederive page_size and MemAvailable from the retained vm_stat
header and its one each Pages free/inactive/speculative counters. I reject missing,
duplicate, malformed and ambiguous target counters/headers; other ordinary vm_stat
rows are data. The synthetic test text follows the frozen source parser's contract.
MemTotal has no retained raw sysctl stdout, and disks have no retained raw statfs;
these remain internally checked reported fields, not independent host observations.
Raw free-inode observations also remain unqualified; I keep that output flag False.

Both results are frozen scalar/tuple DATA. Positive names describe reported record
relations, not native acceptance. Source restoration bytes in the host, resource
observation authenticity, UID, full prepared semantics/reference closure, trusted
outcome, full reader, whole main, native execution and release remain False.
There is no IO, process, callback, network, exec or CLI in the library. The future
full reader must still bind role copies/member bytes, selected tool/SDK/helper and
observer closure, all prepared fields, controls/product semantics, outcome, transport,
CLI and final readback. These two binders do not complete reader steps 2 through 5.

## My validation

I retain a policy generator and independently check its member hashes against the
fixed original ZIP. I model the original-root intent/restoration records using
actual provider byte hashes and explicit source-host metadata models. They claim no
native file observations. A separately labeled private-policy/root variant exercises
actual trusted RestoredFiles install/evidence/verify on private tmpfs without running
its executable-byte files; the public API has no override. I preserve all original
metadata paths from that model rather than rewriting them into reader paths.

I also call the frozen resource admission functions with explicit mocked Darwin
command and disk data, preserving their function AST/source and normal assertions.
No actual vm_stat/sysctl or native helper executes. Actual publication normalizes
that record. Four reader modes use the retained model DATA; optimized startup is
not weakened for producer code. Real Tree models reopen/read/verify/close artifacts
and prevent outside result publication after late mutation or failed close.

I pair otherwise-valid mutations with passing controls. Guard-disabled authored
variants isolate intent plan, restoration metadata count/hash/identity, original
normalization, resource thresholds and vm_stat arithmetic/uniqueness. I cover wrong
policy pins, missing/extra/alias records, duplicate keys, exact types, bounds, cross-
record temp paths, canonical absolute path refusal and scalar flags. Source/model
review, independent digest/readback and scoped diff precede commit/pull/push and
issue evidence. All native/original-platform/security/adoption/release gates stay open.
