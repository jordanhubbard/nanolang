# My corrected effective-Git-context design

I continue #1298 from eacc8bb77329b488747594628046e2ada30a29f7.
My first design review requests changes; I preserve it and the first plan.
This is designed admission work for the complete main, not a completed main.
I preserve all 55 commitments, three #1322 paths in 5.1, product 9d7ce352,
Puck ownership and original assertions/deadlines. I change no existing runtime,
C/product/inverse file; no native helper/product, C build/preprocessing, workflow
installation or hosted attempt occurs here.

## My assumed boundary

I trust the collector, its Python/stdlib and the existing OS /usr/bin/git command.
I do not claim authenticated host/job attestation or qualify Git's shim/transitive
image. Those are limits, not newly added release commitments. Whole-tool/SDK and
main admission remain open. Existing actual environment and Git settings stay
unchanged. This component observes effective config; it does not validate every
Git option's operational safety or prove what unhooked reads used between checks.

I add main_git_context.py. It requires the active verified bundle and the exact
native_controller.py module object from that bundle's loaded-module registry.
The existing admitted_environment checks actual job/env and rejects all inherited
GIT_* variables. I require actual Darwin ARM64 host identity, the fixed canonical
source root and canonical HOME directory owned by the current UID, without
other-user/group write. The source guard still owns HEAD/tree/blob admission.

Every query re-reads dict(os.environ), job/host, HOME/root directory identities
and /usr/bin/git metadata. I compare them with initial observations. Directory
custody excludes timestamps and permits unrelated entries. XDG_CONFIG_HOME is
included in the complete environment comparison; its resulting effective options
are included in the query, not independently censused as ignored files.

## My private execution and public result

I use exactly ['/usr/bin/git','--no-pager','config','--null','--show-origin',
'--show-scope','--list'] through the existing owned_command, same cwd/root,
actual environment and fixed 60-second maximum. Each query gets a distinct
unpredictably named capture child created with fd-relative mkdir(mode0700)
under existing canonical RUNNER_TEMP. That parent must be a directory owned by
the current UID with no group/world write. A symlinked or missing parent refuses.
I open/recheck the child's dev/ino/uid/gid/mode0700 and bind its parent FD too.
The resolved capture may be neither inside nor an ancestor of either the source
root or the bundle root. RUNNER_TEMP may contain those roots if the new child
is a disjoint sibling; the child, not that whole parent, is the private capture.

Raw key names, values and paths may contain credentials. I keep the complete
owned_command result (buffers, manifest and storage) only as a query-local private
object. I never return, copy or serialize it into public evidence. My public
return is a new closed-key dict containing only fixed kind/algorithm/limit flags,
counts/scopes, keyed digests and integer source-host metadata. No public field
contains raw HOME/root/config/private paths, config keys/values, or command
manifests/storage. I test a recursive walk and rendered traceback against markers.

I generate a private 32-byte key per context using os.urandom. Public comparisons
use domain-separated keyed BLAKE2b-256 for query/config/path/environment/job/host
fingerprints. The key stays in process memory and is never exported. A remote
reader can compare within-run continuity but cannot reconstruct the secret
contents; this is trusted-collector evidence, not independent secret-content proof.
The existing core's other unsalted digests are unchanged and outside this claim.

I catch only Exception and raise a fixed-text GitContextRefusal from None. I hold
its original only in a private attribute and leave __context__ intact, so the
bootstrap fatal graph walker can still find any wrapped ownership error. I do
not catch, wrap or delete on BaseException, including UnclosedOwnership,
ControllerInterrupted, KeyboardInterrupt and FatalBoundaryFailure. The context
keeps a private capture registry for trusted in-process/runner cleanup. Main must
not serialize exception __dict__ or upload RUNNER_TEMP/private capture siblings.

## My parser and origin census

I bound raw output to8MiB, rows to4096, distinct origin files to64 and path bytes
to4096. Empty effective output is valid. Otherwise it ends with NUL and consists
of exactly scope NUL origin NUL opaque-key-and-optional-value NUL triples.
Scope is system/global/local/worktree. Origin starts file: and has a nonempty
UTF-8 path. Command/stdin/blob, malformed, quoted/ambiguous origins and empty
opaque option fields refuse. Valueless keys need no newline; multiline values
remain opaque. I parse exactly the bytes whose keyed digest I record.

Relative origins resolve against cwd and may escape that root because global/
system/include config can legitimately live elsewhere. I bind reported spelling
and canonical target. Parent aliases (including macOS /etc) are allowed as an
explicit single-controller custody limit; I do not check every ancestor's mode
or isolate against concurrent hostile writers. A final-file symlink refuses.
I resolve parents, open the canonical file with O_NOFOLLOW|O_NONBLOCK|O_CLOEXEC,
and re-resolve/recheck the same path and fstat identity after reading. Each file
must be regular, one-link, UID root/current and not group/world writable.
I allow size0..1MiB explicitly, reusing observer_file.read_descriptor with my own
empty-capable open checks. No report-file empty rule changes.

I make two queries around the initial census and require equal output/mappings,
then re-read all origin snapshots. verify repeats that query/census under the
same actual facts. Producing origins only are covered; ignored, unmatched or empty
files which produced no option are not a complete config-file census. Whole-main
must bracket preparation/control/product phases; no refusal permits a later stage.

## My deletion preconditions

I never delete in finally or except. A query must return normally through the
unchanged owned_command: closed owner, no pending signal, complete healthy capture
and successful manifest publication/readback. I additionally read back its manifest
and require finalization_complete, no interruption/restoration error, one clean
zero-return git-config process and matching captured bytes before cleanup.

Before the first unlink I require the recorded private parent's dev/ino/uid/gid/
mode0700 to match both its open FD and current parent-relative name. I validate
the entire expected tree: capture/ containing only git-config.stdout and
 git-config.stderr, and root manifest.json; all are owned regular one-link files,
no symlinks or unknown entries. I use fd-relative opens/stats/unlinks/rmdir with
nofollow checks, rechecking directory identities before removal. Only my closed
private capture can be deleted. A failure or BaseException stops deletion and
retains the directory; an error midway can leave a partially deleted private
tree, which is never represented as fully retained or successfully cleared.
Finally blocks close my directory FDs only, never ownership handles or files.

## My designed checks and remaining work

I test closed public schemas and synthetic credential/URL/path/key/value markers;
traceback suppression and fatal-context traversal; parser exact8MiB/limit+1 and
4096/4097-row edges,64/65 origins, malformed triples, valueless/multiline fields;
real file/link/UID/mode/empty/replacement/resolution cases; actual fact changes;
initial query divergence; private parent mode/UID/symlink/missing/containment;
fd-relative cleanup, symlink/swap/unknown entry/cancellation/unclosed/deletion
failure retention. A real-pipe owned-command model checks integration. Host/job
and command processes remain modeled; a separate actual Git format probe uses
synthetic fixtures only. No actual native product/helper runs.

I require corrected actual restricted design approval before runtime edits and
final source review after Python3.15/3.12 source/data replay. Complete main,
resource/tool/SDK closure, unhooked reads/repo scripts, all native clock/CLOEXEC/
cancellation controls, independent full-run reader, CLI/workflow and whole-observer
implementation review remain open. This component grants no native or release result.
