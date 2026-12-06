# My implementation choices for the approved held-writer advisories

I preserve the approved contract bytes and apply its actual source review's
six mechanical requests. These notes grant no native or whole-main approval.

I deliberately refuse a writer packet whose first BSD read is SZOMB and second
read is ESRCH. I retain it as a terminal transition refusal, not a slot state or
inconclusive success. Only full matching zombie or full ESRCH packets fit the
approved two-state slot schema. Every slot checks its exact reap+offset anchor,
outer start/end and cleanup deadline; reap equals the owned row terminal_ns.

My enforced alarm-related guard is action <= g native acknowledgment+10 s.
The nominal margin is 5 s minus the child's arm-to-ack latency; I prove no
physical 5 s margin or kernel delivery bound. The control still records all
actual clocks and refuses early writer death, late intent/notice or a bad group.

controller_io.collect_query_after_refusal is the additive raw-query mode.
controller_io.py is therefore an amended executed input. Both the fixed binding
loop and its files-list branch include held-writer-contract-binding.json.
identity.before-held.py.txt, native-controller.before-held.py.txt,
controller-io.before-held.py.txt and held-pre-source-pins.json are Git-bound
inverse baselines. The first rejected design and invocation are retained
historical evidence, never an approving record.

On any terminal refusal I produce no guard record or classification. Raw query
packets, final/forensic owner manifests and attached paths preserve evidence.
A refused packet may stay undecoded. I never relabel failure as a clean zombie
inconclusive outcome, which requires all three valid zombie slots.

I read getpgid(writer) only after the detached-query outer end, before the drain
refusal/freeze, under the existing 10 ms coverage. Its actual before/after clock
bracket is retained. Lookup failure or a group other than the reserved original
parent group is terminal unresolved ownership; I never signal that writer PID.
