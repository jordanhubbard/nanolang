# My Git-context composition and retention decisions

This is the controlling correction to main-git-context-plan-v2.md. I preserve
both earlier plans and actual reviews. I still change no existing runtime,
product, C or inverse/pin file. Complete main and native acceptance stay open.

## My verified admission mechanism

I disagree with the second review's mandatory RUNTIME_FILES-edit inference.
VerifiedBundle.controller() checks that the legacy observer_paths are a SUBSET
of preverified files. Its _spec hook admits any name explicitly listed in the
external manifest's python_files. Neither requires equality to RUNTIME_FILES.
I use that existing composition API rather than changing native_controller.py.

The final external files/python_files manifest adds main_git_context.py, and its
expected digest changes. The main first loads the existing controller, then uses
bundle.load(alias,'main_git_context.py'). The new module imports only allowed
stdlib (hashlib, json, os, pathlib, stat, types) and reaches owned_command/files/
publication/product/admission/owner only through the exact registered, successfully
executed native_controller module object. It imports no sibling module or copied
loader. I test that the new file is absent from legacy observer_paths yet loads
through the enlarged manifest, passes scan_python and is covered by verify_disk.

The existing preparation collector still retains its LEGACY input set only.
That is not a new complete-main claim: whole-main must separately retain the
full external verified bundle (including new admission/main files and its digest)
via verified_bytes. This packaging/reader obligation remains open. I leave
observer_bootstrap.py, EXEC_NODES, native_controller.py line207 and every earlier
source inverse unchanged. The known external input floor grows from88to89 here.

## My observation and deletion order

I retain two separate private query captures during initial admission. For each
I require normal owned_command return, complete non-interrupted owner/capture,
empty stderr and clean manifest publication/readback, then parse exactly its
stdout bytes and collect origin snapshots. I compare both query fingerprints,
origin mappings/fingerprints and fact sets, then re-read origin custody. Only
AFTER every comparison succeeds do I delete either capture. A successful query
followed by a later refused observation is retained privately. Verification uses
one new query/census compared with that established baseline, then rechecks files
before clearing that private capture. Cleanup is the last step before a public
return. Any deletion error refuses and returns no public dict; if clearing a
second directory fails, the first may already be deleted, which I record privately.

No finally or except path deletes files. I use fd-relative nofollow exact-tree
cleanup only on normal completion, after checking the private parent and files.
All finally FD closes use core.files.close_descriptor, preserving a propagating
primary. Direct BaseExceptions are not caught or wrapped. I catch Exception only,
raise the fixed public refusal from None and retain the original privately; the
original __context__ chain remains available to the bootstrap fatal walker.
I latch the context unusable on ANY incomplete public operation using a success
flag/finally assignment (no catch or deletion for BaseException). No later query
or public evidence is allowed after a refusal, even if a caller catches it.

Retained failure captures contain raw credentials and the old owner's unsalted
stream hashes, all in a 0700 private sibling excluded from the packet. Keyed
public evidence does NOT protect those private files or erase disk remnants.
The caller/runner must retire them; a non-ephemeral runner may retain them unless
explicitly cleaned. I do not promise secure erasure or everlasting confidentiality.
Main's final packet collector must never upload RUNNER_TEMP/private directories.

I refuse any nonempty stderr. I do not detect silently skipped unreadable files;
only origins which produced options are censused, as already limited in v2.
I allow empty producing-file snapshots with explicit0..1MiB checks; a race to empty
will ordinarily make the two effective-query fingerprints differ and refuse.

## My review evidence and remaining limits

The second review observed its own output while the CLI was still running. Its
file was then empty by construction, not a missing completed review. I retain the
terminal nonempty parsed review and invocation; I do not mislabel it as absent.

I retain all v2 parser, HOME/root/environment/job/host/tool, RUNNER_TEMP, fd and
privacy rules. Public returns are closed schemas constructed from scratch, never
a command-result copy. Public config/path/query/job/host/env digests use a private
per-context BLAKE2b key, not public unsalted config hashes. Git's transitive tool
and full source/tool/SDK/resource/main/reader/CLI/workflow/native gates remain open.
Authenticated attestation remains unprovided; it is not an added release criterion.
All55commitments and three#1322paths5.1/Puck/originaldeadlines remain preserved.
