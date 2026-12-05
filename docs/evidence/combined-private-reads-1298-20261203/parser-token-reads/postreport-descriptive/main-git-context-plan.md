# My main Git-context admission plan

I continue #1298 from eacc8bb77329b488747594628046e2ada30a29f7.
Inspection confirms that my partial reader covers report data, not a whole run.
Before the main can prepare and admit native stages, it also needs custody of the
HOME/system/local Git configuration used by its existing read-only Git commands.
I implement that concrete admission gap here without claiming a complete main.

I preserve all 55 commitments, all three #1322 paths in 5.1, product source
9d7ce352, Puck module_builder ownership and every original assertion/deadline.
I change no existing runtime/C/product/inverse file, install no workflow and
perform no native helper/product, C preprocessing/build or hosted execution.

I add main_git_context.py, using the already verified bundle and actual private
native_controller module. I require an active bundle, that exact module object
in its verified native_controller.py module records, actual admitted job/environment
and Darwin ARM64 host identity, the fixed source root, canonical HOME owned by the
controller, and no inherited GIT_* redirection (the existing admission rule).
The component checks flags/thread via the bundle. It does not alter HOME, XDG,
Git config, environment, cwd, credential state or any Git setting.

I run only ['/usr/bin/git','--no-pager','config','--null','--show-origin','--show-scope','--list']
through the existing owned_command, cwd=fixed root, actual environment, <=60s.
This is config observation, not a policy that arbitrary Git options are safe.
I fingerprint /usr/bin/git before/after; an OS shim's transitive execution still
needs the separate full tool/SDK gate. I do not claim authenticated host attestation.

Raw config output can contain credentials, including names with credential URLs.
I create a fresh 0700 private temporary capture directory under canonical RUNNER_TEMP,
outside both the product root and the bundle, and never publish its raw output or
forensics into the public packet. The main/workflow must upload an explicit packet
directory, not RUNNER_TEMP or that private sibling. After an ordinary completed
query I delete only my own closed private capture. On failure I retain its private
0700 path for local/runner cleanup without putting raw strings in exported errors.
A fatal owner remains strongly referenced and is re-raised unchanged so the verified
fatal-stage boundary can exit; I do not delete files while that owner is active.

My parser accepts the observed NUL triples: scope, file:origin, opaque key/value
field. I bound raw output to8MiB, option rows to4096 and unique origin files to64.
I accept only system/global/local/worktree file origins and reject command/stdin,
malformed/unterminated/quoted/unresolvable paths and ambiguous records. I do not
parse, classify or export the key/value field. Empty effective config is allowed.
I snapshot every unique reported origin file with bounded nofollow regular one-link
reads, owner root/current UID, no group/world write and stable metadata. An origin
path may be relative to cwd; I reject a final-file symlink but permit parent aliases, binding the exact reported-to-canonical mapping across observations (including macOS /etc aliases).

I query twice around the initial file census, require identical raw output digests,
origin ordering and file snapshots, and store the exact initial environment digest,
host/job, root/HOME directory identities, raw-output digest and origin metadata.
verify repeats the query/census and compares all records. This binds observed
effective config, including includes which actually produced options; it does not
census ignored/empty/unmatched files, prove bytes used between observations or
isolate against hostile writers. Whole-main must bracket each preparation/control/
product phase and retain the same actual environment. No later stage follows a
refusal. The existing source guard still owns exact product/source Git admission.

My public evidence contains only opaque path/config/query/environment hashes,
counts, scopes and source-host inode/mode stamps; it contains no raw configuration,
keys, values, HOME paths or private capture paths. Private-path provenance is attached
to exceptions only for trusted in-process cleanup. I keep parser failures fixed-text
and never interpolate an offending field. The actual collector remains trusted;
a remote reader cannot independently reconstruct secret config contents from this
projection. That limit matches the existing opaque environment-digest boundary and
must stay explicit in whole-main/reader review.

I test parser corruption/limits, multiline/valueless opaque fields, privacy markers,
transitive origin census, changed/replaced/linked/nonregular/uid/mode files, changed
HOME/root/env/tool/query and ordered repeated-query faults, real-pipe modeled owned
command failure/cancellation retention, private-dir cleanup/retention and exact no
public secret leakage. I preserve actual Git fixture format evidence with synthetic
values only. Source/data tests model the native host/job and process command; no
native product/helper runs. Actual restricted design review precedes runtime edits;
final source review and Python3.15/3.12 data checks follow final bytes.

Remaining main work is fixed once-only orchestration, resource/tool/SDK closure,
unhooked runtime data and repo-script admission, all native controls including clock/
CLOEXEC/cancellation, independent full-run reader, final CLI/workflow and complete
implementation review. This Git-context component grants no native or release result.

My query observation is an opaque effective-config fingerprint, not validation of
all Git configuration semantics or every possible Git process. I do not disable
system/global config or weaken the existing inherited-GIT-variable refusal.
The system Git binary is the existing trusted OS command; its shim/transitive
image and the full host-tool closure remain separate admission requirements.
I retain no raw key names either, since URL subsections may themselves contain
credentials. A valueless or multiline option is one opaque record; I use only
its scope/origin structure and the whole output hash. Unmatched/empty include
files are outside the producing-origin census. Normal errors become fixed-text
public refusals with no printed exception cause; original exceptions/private
capture paths stay in private in-process attributes. Direct BaseExceptions,
including owned fatal/cancellation errors, are re-raised unchanged. The existing
fatal boundary still inspects wrapped cause/context if needed. A later main must
never serialize exception __dict__ or upload private query directories.
