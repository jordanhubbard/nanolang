"""I compare reported sampler policy data; I authenticate no native observation."""

from dataclasses import dataclass

CAPSULE_FIELDS = frozenset(('schema', 'label', 'pid', 'owned_session',
                           'cleanup_decided', 'reap_after_finalizers'))
KINDS = {'live': 'owned_sampler_status_v1',
         'alarm': 'death_control_sampler_v1',
         'forced': 'forced_control_sampler_v1'}
FORCED_REASON = 'I exercise owned sampler timeout cleanup.'


class PolicyRefusal(RuntimeError):
    def __init__(self, reason):
        self.reason = reason
        super().__init__('I refuse my reported sampler policy relation.')


def _need(condition, reason):
    if not condition:
        raise PolicyRefusal(reason) from None


def _pid(value, reason):
    _need(type(value) is int and 1 <= value <= 2**31 - 1, reason)


@dataclass(frozen=True, slots=True)
class Result:
    control: str
    label: str
    pid: int
    policy: tuple
    reported_sampler_policy_consistent: bool = True
    owner_stream_schema_verified: bool = False
    full_status_schema_verified: bool = False
    source_host_authenticated: bool = False
    clock_authenticated: bool = False
    native_execution: bool = False
    independent_full_reader_checked: bool = False
    whole_main_approved: bool = False
    release_accepted: bool = False


def verify(control, capsule, row, status):
    """I check only this relation; my caller must verify the complete raw inputs."""
    _need(type(control) is str and control in KINDS, 'control')
    _need(type(capsule) is dict and set(capsule) == CAPSULE_FIELDS,
          'capsule_schema')
    _need(type(capsule['schema']) is int and capsule['schema'] == 1,
          'schema_version')
    _need(type(capsule['label']) is str and capsule['label'] == 'sample', 'label')
    _pid(capsule['pid'], 'capsule_pid')
    _need(all(type(capsule[key]) is bool for key in
              ('owned_session', 'cleanup_decided', 'reap_after_finalizers')),
          'flag_types')
    _need(type(row) is dict and all(key in row for key in
              ('label', 'pid', 'returncode', 'forced_actions', 'exit_observation')),
          'row_schema')
    _need(type(status) is dict and all(key in status for key in
              ('kind', 'clock', 'label', 'sampler_pid', 'target_pid',
               'returncode', 'forced_cleanup')), 'status_schema')
    _need(type(row['label']) is str and row['label'] == 'sample' and
          type(status['label']) is str and status['label'] == 'sample',
          'row_status_label')
    _pid(row['pid'], 'row_pid')
    _pid(status['sampler_pid'], 'status_pid')
    _pid(status['target_pid'], 'target_pid')
    _need(capsule['pid'] == row['pid'] == status['sampler_pid'], 'identity')
    _need(status['target_pid'] != row['pid'], 'target_collision')
    _need(type(status['kind']) is str and status['kind'] == KINDS[control] and
          type(status['clock']) is str and status['clock'] == 'CLOCK_MONOTONIC',
          'status_identity')
    forced = control == 'forced'
    _need(capsule['owned_session'] is True, 'owned_session')
    _need(capsule['reap_after_finalizers'] is True, 'finalizer_policy')
    _need(capsule['cleanup_decided'] is forced, 'cleanup_policy')
    exit_data = row['exit_observation']
    _need(type(exit_data) is dict and all(key in exit_data for key in
              ('forced_cleanup', 'exit_refusals')), 'exit_schema')
    _need(type(exit_data['forced_cleanup']) is bool and
          exit_data['forced_cleanup'] is forced and
          type(status['forced_cleanup']) is bool and
          status['forced_cleanup'] is forced, 'forced_cleanup')
    _need(type(exit_data['exit_refusals']) is list and
          exit_data['exit_refusals'] == [], 'exit_refusals')
    _need(type(row['returncode']) is int and type(status['returncode']) is int and
          row['returncode'] == status['returncode'], 'returncode_binding')
    _need(type(row['forced_actions']) is list, 'action_list')
    if forced:
        _need(row['returncode'] == -9, 'forced_returncode')
        _need(len(row['forced_actions']) == 1 and
              type(status.get('forced_actions')) is list and
              len(status['forced_actions']) == 1, 'forced_action_count')
        for action in (row['forced_actions'][0], status['forced_actions'][0]):
            _need(type(action) is dict and set(action) ==
                  {'reason', 'group', 'monotonic_ns', 'call_completed'},
                  'action_schema')
            _need(type(action['reason']) is str and
                  action['reason'] == FORCED_REASON and action['group'] is True and
                  action['call_completed'] is True and
                  type(action['monotonic_ns']) is int and
                  0 <= action['monotonic_ns'] <= 2**127 - 1, 'action_policy')
        _need(row['forced_actions'] == status['forced_actions'], 'action_binding')
    else:
        _need(row['forced_actions'] == [], 'natural_actions')
        _need(status.get('normal_exit') is True, 'natural_exit')
        _need(row['returncode'] == 0 if control == 'live'
              else 0 <= row['returncode'] <= 255, 'natural_returncode')
    return Result(control, 'sample', capsule['pid'],
                  tuple((key, capsule[key]) for key in
                        ('owned_session', 'cleanup_decided', 'reap_after_finalizers')))
