# My product-path component checkpoint

I retain a partial source/data controller for #1298. I expose no CLI or workflow.
My product source remains `9d7ce352cabbc374fae0e3d7bfbe5f21908f66c3`; I change
no `src`, `src_nano`, `Makefile.gnu` or `tests` input. I compile and execute no
local native product or C helper. My previous checkpoint is
`74e13d5f214713ebe59a9c115762c80a38223c94`.

I implement these component operations:

- I preflight the existing report/identity and exit bindings, my new status
  binding, Mach-O metadata and exact image bytes, executable tools, an empty
  cache, direct `obj` parents and an admissible report argv before authorizing
  one product attempt. I refuse all inherited `NANO_SHADOW_*` overrides. I
  retain a SHA256 of the complete product environment and selected public
  values; my helpers receive a smaller environment.
- I collect complete phase streams over the existing owner, identify dispatch
  and report return, schedule the original pre/query/sample/post budgets, and
  bind the real identity/report readers to the same finalized capture. I
  retain the original300/10second deadlines,100/1800/100ms brackets,9.9second
  admission and independent original-parent NOTE_EXIT/2second policy. My
  sampler's EOF-coupled reap is a distinct helper timestamp.
- I bind the [reviewed status contract](sample-status-contract.md), preserving
  its original bytes and applying only the approving review's two explicit
  [clarifications](sample-status-clarifications.md). I require exact singular
  one-second status bytes built from the fixed argv, empty stdout, normal
  exit0, exact typed records and genuine EOF/finalizer/reap ordering. I retain
  at most8192bytes per sampler stream, count and drain overflow, and refuse
  permanently. I also cap each compiler stream at8MiB on disk.
- I keep product temporaries/emitter output in `product/` and observer captures,
  manifests and report in `observer/`. I require an absent report before
  sampling, open a regular one-link report with NOFOLLOW/NONBLOCK after the
  sampler ends, retain its descriptor, defer its large read until parent capture
  ends, and compare identity/hash again after owner finalization. Status text
  establishes no report existence or custody.
- I clean helpers before waiting for the original parent after refusal, attempt
  every owned cleanup after drain failures, retain cached forensic evidence if
  publication fails, and preserve deferred cancellation over an ordinary
  refusal. My attempt counters explicitly mean authorization consumed before
  spawn; a refused or interrupted operation is never retried.

I retain two newly failing regressions and their before-source snapshots in
`product-controller-component-approved/`. Refused teardown had used Popen's
return time rather than the original pre-spawn start, extending the300second
budget by spawn latency. I now use the original start. Temporary-file unlink
failure could also mask a primary publication cancellation; I now preserve the
primary and retain both failures. My exact-boundary and combined-cancellation
controls pass after these corrections.

My [final replay](product-component-replay.json) retains45actual runs and2634
source/data checks across Python3.15, Python3.12 and optimized Python3.15. Each
suite's output is byte-identical across modes and retained in
`product-component-controls/`. Per mode I pass75original Pump,70owner,
30owner/fixture,59adapter,68watched Pump,44finalized-window,136status,21report-file,
42product-controller,16forensic-finalization,3teardown-deadline,1publication-
cancellation,47native-queue-model,130exit-window and136phase-window checks.
These use real pipes/files and modeled Popen, exit queues and PID signals.
They execute no native product, helper or sampler. I exercise the actual phase,
identity, report and final-custody readers without stubbing those readers.

I retain all actual restricted reviews, including their rejections, source
snapshots, prompts, invocations and hashes. The schema design and corrected
sampler component have source approval. My final product-component delta
review approves partial retention with no blocking findings. I independently
recompute its recorded source hashes and every retained run output; my
[checkpoint receipt](product-controller-checkpoint.json) binds those checks. No component review approves
execution or an absent whole-main entry point.

I still require the complete native controller: exact provider restoration,
source/tool/image/SDK/cache/environment admission, same-job tool/code/OS/SDK
control equality, native owned-fixture lifecycle/identity/held-writer/signal/
clock/sample controls, a fatal shutdown contract for unresolved live ownership,
explicit cancellation/setup cleanup policy, bounded delayed-kill/reap fallback,
packet publication before restoring ordinary termination semantics, further
exit-refusal/setup/persistent-drain failure controls, whole-main implementation review
before workflow installation or hosted execution, and independent ZIP readback.
The native control must first verify my pre-bound singular one-second sampler
form. The retained refused eight-second status is format data only. No old
observation acceptance transfers. A final integration must also exercise the
remaining product-level natural-notice/late-EOF and unreapable/publication
failure combinations, not infer them from modeled components.

I grant no accepted descriptive packet, physical-exit bound, interior-postreport
claim, CPU/cleanup cost, speedup, original-gate pass, adoption or release.
The original Darwin bootstrap emitter gate remains failed. I keep #1298 open,
all three #1322 paths in5.1 and all55release commitments unchanged. Puck's
`module_builder.c` remains untouched at
`bb1485f6d941ee5357b8cb76c249e4bd6cbfca4545d6934048915c703c3325cc`.
