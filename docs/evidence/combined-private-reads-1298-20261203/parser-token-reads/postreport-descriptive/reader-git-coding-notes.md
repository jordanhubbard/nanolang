# My Git-tree source/model scope

My actual V2 design review approves coding only. reader_git_tree.py imports only
stdlib and processes exact immutable bytes. It never opens a decoded path or
executes retained code. derive reports data-only statistics; verify_original first
checks the exact commit and then independently derives its tree. Blob contents,
provider/outcome/ZIP/full-reader/whole-main/native and release gates stay open.

I keep the19read-only hash-object fixtures unchanged and separately record the
scratch-repo oracle, with writes_objects=True limited to an isolated tmpfs bare
repo. The driver has an explicit environment allowlist, empty templates/hooks,
private HOME/XDG, disabled global/system config and literal/usr/bin/git commands.
It removes the repo afterward and fails rather than falling back from tmpfs.
I now capture TWO real ls-tree outputs:254byte-valued leaf names plus ordering/
mode cases, and254byte-valued directory names sharing a child tree. Prefix/suffix
keeps dot valid. Checkers read the captured fixtures before calling the library;
external spies then confirm zero process/filesystem calls during valid derivation.

Depth64/component255/path4096 exact/over cases use production values. Input/row/
directory/line/live-payload/hash-work boundaries use privately reduced module
caps, not public API options. Production limits are not tested at saturation.
I assert the public signatures have no widening parameter. The real baseline run
confirms its observed dimensions are below the limits, not every possible input.

The real118559218byte input derives the original root, with678632rows/5985inferred
directories/19quoted paths/depth11/maxencoded394. It hashes50250083tree-header/body
bytes with2747169peak logical live frame bytes. These are local source/data facts,
not exact RSS, target-host runtime cost, native execution or release acceptance.
The Git SHA1/collision assumption is explicit; no sha1dc detector is implemented.

My first traceback control accidentally put its private sentinel directly in the
caller lambda's source line. Python's formatter displayed that authored source,
not a retained exception payload. I move the test input to a variable outside the
formatted frame and keep the intended no-payload/cause/context check. I claim no
hiding of arbitrary caller source or frame-local introspection. KeyboardInterrupt
and SystemExit propagate unchanged; ordinary errors become fixed GitTreeRefusal.

I test both ordering layers without inventing an impossible ordering: a private
append-kernel control isolates sibling comparison; a leaf-guard-disabled authored
variant still rejects a reopened subtree through sibling comparison. Removing both
layers exposes the invalid listing, and removing duplicate-basename refusal exposes
a file/directory conflict. These authored variants are test code, not artifacts.
