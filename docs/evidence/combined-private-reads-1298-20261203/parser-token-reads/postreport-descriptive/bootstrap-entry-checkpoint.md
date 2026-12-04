# My verified-bootstrap prerequisite checkpoint

I continue #1298 from 678dc8b5a81920e94bf4cb56275a89c7368d1878.
I add observer_bootstrap.py and its source/data controls. I change no existing
runtime, product, C, source inverse or pins. My complete standalone observer main
is still absent; this checkpoint supplies its verified-import and fatal-stage
prerequisites, not a native attempt or release result.

My [first design review](current-postreport-bootstrap-entry-design-1298-review.json)
requests changes. I preserve it and the first plan. My [corrected design review](current-postreport-bootstrap-entry-design-fixed-1298-review.json)
approves [the revised plan](bootstrap-entry-plan-v2.md). My first implementation
review approves with test advisories. I retain its [exact source/test/receipt
history](bootstrap-entry-before-advisories-index.json) before correcting them.
My [final implementation review](current-postreport-bootstrap-entry-implementation-fixed-1298-review.json)
approves source retention with no blocking finding. Every review uses only
Read/Glob/Grep with empty MCP and no execution, shell, edits or nested agents.
The reviewer recomputes no hashes or test results; my shell readbacks do that.

I preverify an externally pinned bounded flat manifest before local code imports.
The known inventory has 88 inputs and 25 executable Python files. This is a known
floor, not transitive completeness. Digests, code/data roles, names, proof inputs,
limits, regular one-link identity, owner/mode and stable reads are checked first.
I hold the root FD through the active context and close input descriptors after
each read. Root metadata excludes timestamps; undeclared entries are tolerated
but cannot import through the hook. Ancestors and hostile writers are not isolated.

My hook compiles retained verified source with optimize=0 and dont_inherit=True;
it never selects disk code or pyc and inserts no sys.path or sys.modules aliases.
I preserve every fresh private module instance and exception identity. The actual
current controller loads 40 instances from 25 files with Popen blocked. Nested
loads work; active recursion, foreign loaders/paths, reentry and excess instances
refuse. The hook and root FD are restored on context exit while preserving an
existing primary. verified_bytes returns the initial immutable bytes; existing
runtime data reads are deliberately not redirected. Whole-main must admit them
and repo-root scripts/tools separately.

My direct-syntax scanner permits only the six exact existing exec/compile nodes
in three separately admitted statements. I retain [both interpreters' actual
hashes](bootstrap-ast-portability-replay.json): ast.dump display hashes differ,
while structural JSON AST hashes match for these six nodes. This is not a claim
about arbitrary AST portability or arbitrary Python isolation. Conservative
shadow-name refusal and TypeError for unrepresentable pin constants remain limits.

call_owned_stage checks custody around an action whose reviewed normal-return
contract closes ownership. I maintain no owner-instance registry. For raised
errors I discover actual UnclosedOwnership classes from verified private owner
modules and inspect cause/context/groups through builtin descriptors. Shared DAGs
pass; actual matches, cycles, classification errors and 256-node/1,024-edge bounds
take the fatal path. Group edges are bounded before copying. I latch before the
call-time os._exit(70), with no extra publication, formatting or cleanup. Exact
owner/error/module references survive until exit; real exit discards memory and
may abandon live children to external job cleanup. All exits here are mocked.

I correct the first review's test weakness: exit callbacks store observations;
assertions run outside the helper and require no unexpected exit_error. Input and
manifest UID faults each target one exact inode. A latched stage refuses before
classification, with no second exit or action. The loader-frame Barry-flag test
checks dont_inherit semantics. I retain its test-teardown correction separately.
My [review fixes](bootstrap-entry-review-fixes.md) preserve each decision.

My [current replay](bootstrap-entry-replay.json) passes 365 checks on Python 3.15.2
and the identical 365 controls on Python 3.12.3, both with real -I -S -B startup.
The optimized run performs only five admission-refusal checks. The total is 735;
it is not three complete positive-mode runs. Every stderr file is empty. My
[endpoint](bootstrap-entry-checkpoint.json) independently rechecks all 25 final
review inputs, stdout sizes/digests/counts and flags, the earlier 713-check history,
all 88 actual Git inputs, the six portable pins and unchanged product/Puck source.
An initial endpoint comparison mistook Python tuples versus JSON arrays for drift;
I retain its diagnosis and normalize only that representation. Reviewed bytes
remain unchanged. No later source edit invalidates the final approval.

I keep the final review's main-level obligations open: once-only bundle creation,
ordinary-error/interrupt aborts, the normal-return ownership-close contract and
latched-interrupt aperture before the real exit. The latch is per bundle, not a
process-wide recovery guard. Scanner parsing and executing flags are not strictly
symmetric; the current six nodes are tested, and future main must review that
limit. The impostor case exits its context but skips a dedicated restoration
assertion; other normal-exit controls explicitly check restoration.

Complete code/data inventory approval, unhooked reads, repo-root script/Git/tool/
SDK/resource admission, fixed native-control/product sequencing, independent
artifact reader, CLI/workflow and whole-observer review remain open. Native
kernel/clock/CLOEXEC/race/cancellation, actual fatal-owner exit and child-cleanup
qualification remain unperformed. I build/preprocess/execute no native helper or
product, install no workflow and dispatch no hosted attempt.

My product remains 9d7ce352cabbc374fae0e3d7bfbe5f21908f66c3. Puck's module_builder.c
is unchanged. All 55 commitments and all three #1322 paths remain in 5.1. The
original failed Darwin emitter is unwaived; no observation, cost, speedup, original
gate, adoption or release acceptance follows from this component.
