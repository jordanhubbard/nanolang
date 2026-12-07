# My missing row-policy retention, in the same full-reader integration

I find two source-visible missing-data obligations while wiring the approved
reader. I import or execute no project source to establish these facts.

My current product_controller.capture_product retains sampler_status, but not
owned_session, cleanup_decided or reap_after_finalizers from the actual sample
row. The finalized owner serializer's PROCESS_KEYS/EXIT_KEYS retain none of those
three private fields. sample_status.record_from_row consumes cleanup_decided and
reap_after_finalizers. Inventing them from an expected passing policy violates
my full-reader design.

My held_writer.record_from_row consumes owned_session and cleanup_decided from
the actual held-parent row. Its guard record, pre_cleanup and finalized owner
contain no actual private-field snapshot. forced_cleanup and exit_notice_required
are retained under exit_observation and require no new field.

I propose one batched successor change inside this integration, with the current
selected epoch untouched until full changed-input review/qualification:

1. Extend sampler_policy with fixed-label capture_held and verify_unchanged_held
   APIs, using the same exact six primitive fields and types, for held-parent.
   Existing capture/verify_unchanged continue to require the sample label. No
   callback, mutable flag injection or arbitrary expected-label public option.
2. Product capture snapshots sampler_policy.capture immediately after collect_sample
   from pump.children['sample'], retains it under sampler_row_policy in the packet,
   and checks the identical cached row/PID and unchanged flags after finalization,
   before successful classification. Publication failure handling stays unchanged.
3. Held control snapshots capture_held(row) after the guarded cleanup row is
   finalized enough for record_from_row, retains it as data.row_policy, and checks
   the same cached held-parent row/PID and unchanged flags after owner finalization.
4. Update exact held document/frontier literals and the new integration product
   packet schema to require those fields. Current sampler policy readers stay
   sample-only. The whole-reader held adapter validates the held capsule's exact
   primitive schema/PID and reported owned-session/cleanup values against the
   finalized held row/actions. Reap policy is retained as data and type checked;
   I do not invent a True requirement for held-parent.
5. Freeze the candidate producer and reader manifest/policy/epoch pins together
   after these changes. Existing selected wrappers and Q files stay unchanged;
   this candidate is copied into the one integration, never independently adopted.

I change no command, deadline, owner operation, retry, cleanup order, native gate,
compiler, C code or platform requirement. I add actual snapshots and refusal on
changed row/policy, not expected passing values. Product/held serializers remain
reported data with original False authority flags. The source/COMPLETE/security
review is batched with the complete artifact integration before any new helper,
model, test or variant is executed. Focused new controls exercise actual source
serializers under the reviewed bounded model harness, flags/PID/row mutation,
ordinary and KeyboardInterrupt/SystemExit failure during capture/final check,
publication/finalization refusal, and guard-disabled same-invalid witnesses.
No old passing controls run absent these changed-input requirements.

I also correct a design-table overconstraint: alarm's strict_attempt is rederived
from death_sampler.record_from_row exactly. The actual serializer permits either
accepted=True or its specific strict-status refusal; I must compare its retained
outcome, not invent a rule requiring rejection. Neither outcome authenticates
native attachment or changes the original FAILED provider/product gate.

This is a required change to retained inputs for the already approved full-reader
contract, not a new helper acceptance or adoption round. I seek design-to-code
approval for this delta only; execution and actual production acceptance remain
separate mandatory gates.
