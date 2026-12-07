"""I rederive a held guard from retained data without a live owner or path IO."""
from dataclasses import dataclass

from .contracts import canonical, integer, keys, need, same, sha
from .samplers import retained_row, row_data


@dataclass(frozen=True, slots=True)
class _ExitNoticeDatum:
    notice_ns: int


@dataclass(frozen=True, slots=True)
class HeldRelations:
    parent_pid: int
    guard_sha256: str
    policy: tuple
    stream_paths: tuple
    reported_guard_rederived: bool = True
    reported_final_owner_fields_bound: bool = True
    actual_owner_custody_checked: bool = False
    clock_authenticated: bool = False
    native_execution: bool = False
    independent_full_reader_checked: bool = False


def verify_held(parsers, data, owner, raw_streams):
    need(type(data) is dict and 'row_policy' in data)
    retained = retained_row(owner, 'held-parent')
    adapted, paths = row_data(retained, data['row_policy'], raw_streams,
                              'controls/held-writer/', label='held-parent')
    capsule = data['row_policy']
    need(capsule['owned_session'] is True and capsule['cleanup_decided'] is True)
    # reap_after_finalizers remains a retained bool; held capture does not use
    # the sample-only finalizer policy and I impose no such requirement.
    ex = retained['exit_observation']
    need(ex['exit_notice_required'] is True and ex['forced_cleanup'] is True and
         ex['exit_origin_kind'] == 'owned_parent_native_exit_notice' and
         ex['queue_closed'] is True and ex['errors'] == [])
    adapted['exit_notice_required'] = ex['exit_notice_required']
    adapted['exit_notice'] = _ExitNoticeDatum(integer(ex['exit_notice_ns']))
    record = data['guard']
    need(type(record) is dict)
    generations = {'parent': record['parent_generation'], 'child': record['writer_generation']}
    derived = parsers.callable('held_writer', 'record_from_row')(
        adapted, generations=generations, g_ack_ns=record['g_ack_ns'],
        pre_cleanup=record['pre_cleanup'], absence_attempts=record['absence_attempts'])
    need(same(derived, record))
    actions = retained['forced_actions']
    need(type(actions) is list and len(actions) == 1 and
         actions[0]['group'] is True and actions[0]['call_completed'] is True and
         actions[0].get('reserved_group_absent', False) is False)
    need(same(actions, [record['cleanup_action']]) and
         retained['capture_complete'] is False and retained['returncode'] == 0 and
         retained['pid'] == record['parent_pid'] == capsule['pid'] and
         retained['terminal_ns'] == record['reap_observation_ns'] and
         same(ex['exit_refusals'], record['refusal_messages']))
    protocol = data['protocol']
    need(record['pipes']['stdout']['sha256'] == protocol['stdout_sha256'] and
         record['pipes']['stdout']['total_bytes'] == protocol['stdout_bytes'])
    custody = data['final_custody']
    keys(custody, ('final_owner_and_origin_checked', 'retained_protocol_and_queries_checked',
                   'full_artifact_readback_not_checked'))
    need(all(value is True for value in custody.values()))
    # The qualified control gate checks raw helpers/protocol/query/lifecycle and
    # owner publication. I do not call the host-path-reading bind_finalized.
    return HeldRelations(retained['pid'], sha(canonical(derived)),
                         tuple((key, capsule[key]) for key in
                               ('owned_session', 'cleanup_decided', 'reap_after_finalizers')),
                         paths)
