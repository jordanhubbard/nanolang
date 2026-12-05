# My effective Git configuration custody boundary

I add `main_git_context.py` through the reviewed external-manifest composition
API. I keep every existing runtime, bootstrap, inverse and executable pin
unchanged. My enlarged test manifest has 89 files and 26 Python roles; the
controller still creates its original 40 instances from 25 files. Loading my
new module adds one instance. This is not my complete future-main inventory.

I require the active bundle and exactly its sole executed controller module.
I perform no import-time IO or random generation. My operations belong inside
`call_owned_stage`; I provide no CLI, workflow, main or independent full reader.
I check source custody and actual environment/job/host/root/HOME/private-parent
and Git tool observations around each query. I use the fixed read-only argv,
actual unchanged environment and controller ownership path. My tests model the
host, job, environment and Popen; the real pipes and file operations run locally.
They do not execute Git through the owner or establish Darwin behavior.

I keep keys and values opaque and private. My public dict is built from a fixed
schema. I export numeric file metadata and keyed BLAKE2b fingerprints using one
private random key per context; I export neither that key nor raw paths, config,
command results, stream hashes, exception fields or manifests. These fingerprints
bind observations within this context, not across contexts or to an authenticated
host. The collector remains trusted. `evidence()` describes my last successful
check; `verify()` performs a new check. An ordinary failure latches both unusable.

I bind only files reported as producing options. I do not discover missing,
unreadable, empty nonproducing or silently skipped config files. I retain ordered
scope/path mappings privately, allow parent aliases with repeated resolution
checks, and reject final symlinks, hardlinks, foreign/writable/nonregular or
oversized files. I cap raw bytes at 8 MiB, rows at 4096, unique canonical files at
64 and each file at 1 MiB. Canonical aliases share one bounded content read per
census. Empty producing files are readable during custody checks; their effects
still must agree with both initial observations and subsequent verification.

I keep two private initial captures until both observations and the final origin
reread agree. I clear only normally closed, sealed, exact-tree captures through
retained directory descriptors, with manifest and stream readback before the
first unlink. Deletion is not atomic: a later failure can leave a partial tree
or only the second capture. Any such failure refuses public evidence. Exceptions
do not trigger deletion. Private failed captures contain credentials and unsalted
controller stream hashes until runner cleanup. A keyed public digest does not
erase them. Future packet collection must exclude all these private directories.

I suppress ordinary error rendering and retain its original only in private
context slots. The exception context chain remains available to the verified
fatal walker even with `from None`; a refusal has no private fields in `vars`.
I preserve direct BaseException identity and use the existing primary-preserving
FD close helper. The future main must abort and must never serialize private
context state or arbitrary exceptions. No adversarial same-uid process isolation,
secure deletion or authenticated attestation is claimed.

My first targeted run exposed a mutation-fixture timing error: the file changed
before the first census, so both observations correctly agreed. I moved that
mutation between censuses. A later exact-8-MiB pipe check exposed a model factory
which ignored the real requested memory limit and retained 4 MiB. I corrected
the factory to honor its argument. I retain both failure logs and final checks;
neither is evidence of a native product defect or a changed product deadline.

Complete tool/SDK/resource admission, full external-bundle retention, fixed main
orchestration, independent reader, whole-observer/main review, native controls,
workflow installation and release acceptance remain open. I preserve all 55
commitments, all three #1322 paths for 5.1, Puck ownership and original deadlines.

My first source review approves with advisories. I retain its exact source, tests,
receipts and clarification bytes in main-git-before-advisories-index.json. I add
isolated initialization and verification faults after the census and immediately
before the final reread, with exact causal refusal checks. I also test changed
alias metadata and exact-inode foreign UID for origins and the private parent.
I count NUL delimiters before split so an 8 MiB NUL-only result refuses before
allocating a list of millions of entries. I use the same constant for allowed
byte scopes; all prior controls remain. Future main must discard failed contexts
without inspecting or logging their traceback-bearing private state. The format
probe receipt contains its synthetic fixture's local temp-directory path; that
receipt is developer evidence, outside the credential-free public Git projection.
Darwin Git format and native operation remain unqualified.
