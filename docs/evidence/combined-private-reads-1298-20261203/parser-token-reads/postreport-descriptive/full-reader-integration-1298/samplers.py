"""I rederive sampler records from retained rows, streams and actual policy data."""
from dataclasses import dataclass

from .contracts import digest, integer, keys, need, same, sha

SOURCE = '/Users/runner/work/nanolang/nanolang'
OUTPUT = SOURCE + '/.test_output/postreport-descriptive-native'
CAPSULE_KEYS = ('schema', 'label', 'pid', 'owned_session', 'cleanup_decided', 'reap_after_finalizers')
FLAGS = ('owned_session', 'cleanup_decided', 'reap_after_finalizers')
STATUS_KEYS = {'live': 'sampler_status', 'alarm': 'negative_sampler',
               'forced': 'forced_sampler', 'product': 'sampler_status'}


@dataclass(frozen=True, slots=True)
class SamplerRelations:
    route: str
    sampler_pid: int
    target_pid: int
    record_sha256: str
    stream_paths: tuple
    checked_fields: tuple
    record_only_fields: tuple
    reported_status_rederived: bool = True
    native_row_policy_authenticated: bool = False
    source_host_authenticated: bool = False
    clock_authenticated: bool = False
    native_execution: bool = False
    independent_full_reader_checked: bool = False


def retained_row(owner, label):
    need(type(owner) is dict and type(owner.get('processes')) is list)
    rows = [row for row in owner['processes'] if type(row) is dict and row.get('label') == label]
    need(len(rows) == 1)
    return rows[0]


def row_data(retained, capsule, raw_streams, relative_base, *, label='sample'):
    """I adapt explicit data fields, never a pump, process or source-host path IO."""
    keys(capsule, CAPSULE_KEYS)
    integer(capsule['schema'], 1, 1)
    need(label in ('sample', 'held-parent') and capsule['label'] == label and
         retained['label'] == label)
    integer(capsule['pid'], 1, (1 << 31) - 1)
    need(type(retained['pid']) is int and retained['pid'] == capsule['pid'])
    for flag in FLAGS:
        need(type(capsule[flag]) is bool)
    need(type(raw_streams) is dict)
    keys(retained['files'], ('stdout', 'stderr'))
    keys(retained['channels'], ('stdout', 'stderr'))
    buffers = {}
    paths = []
    absolute = OUTPUT + '/' + relative_base
    for channel in ('stdout', 'stderr'):
        relative = relative_base + 'capture/' + label + '.' + channel
        file = retained['files'][channel]
        keys(file, ('path', 'bytes', 'sha256'))
        need(file['path'] == absolute + 'capture/' + label + '.' + channel)
        integer(file['bytes'], 0, 8192)
        digest(file['sha256'])
        need(relative in raw_streams)
        raw = raw_streams[relative]
        need(type(raw) is bytes and len(raw) == file['bytes'] and sha(raw) == file['sha256'])
        state = retained['channels'][channel]
        need(state['retained_bytes'] == len(raw) and type(state['retained_bytes']) is int)
        buffers[channel] = raw
        paths.append(relative)
    result = dict(retained)
    result['buffers'] = buffers
    for flag in FLAGS:
        result[flag] = capsule[flag]
    exit_data = retained['exit_observation']
    need(type(exit_data) is dict)
    for field in ('forced_cleanup', 'exit_refusals'):
        need(field in exit_data)
        result[field] = exit_data[field]
    return result, tuple(paths)


def verify_sampler(parsers, controls, route, data, owner, raw_streams):
    """I require a retained capsule; a missing product capsule must refuse."""
    need(type(route) is str and route in STATUS_KEYS and type(data) is dict)
    key = STATUS_KEYS[route]
    need(key in data and 'sampler_row_policy' in data)
    status = data[key]
    need(type(status) is dict)
    retained = retained_row(owner, 'sample')
    capsule = data['sampler_row_policy']
    # This already-qualified primitive relation binds the exact reported policy
    # to the same row/status. Product follows its own serializer below.
    if route != 'product':
        controls.callable('reader_sampler_policy', 'verify')(route, capsule, retained, status)
    base = 'single-product/observer/' if route == 'product' else 'controls/' + route + '/'
    adapted, paths = row_data(retained, capsule, raw_streams, base)
    if route == 'product':
        need(capsule['pid'] == status['sampler_pid'] and capsule['label'] == status['label'] and
             capsule['reap_after_finalizers'] is True and capsule['cleanup_decided'] is False and
             status['forced_cleanup'] is False)
        # owned_session is retained as an exact bool. The product status parser
        # does not authenticate it or impose the control fixture's True policy.
    start = integer(status['sample_start_ns'])
    if route in ('live', 'product'):
        derived = parsers.callable('sample_status', 'record_from_row')(
            adapted, sample_start_ns=start)
    elif route == 'alarm':
        derived = parsers.callable('death_sampler', 'record_from_row')(
            adapted, sample_start_ns=start)
        # I compare the actual strict_attempt, which the serializer permits to
        # be either accepted or refused. I do not invent an alarm-only failure.
    else:
        derived = parsers.callable('forced_sampler', 'record_from_row')(
            adapted, sample_start_ns=start, startup=status['startup'],
            refusal_ns=status['refusal_ns'])
    need(same(derived, status))
    need(status['sampler_reap_observation_ns'] == retained['terminal_ns'] and
         type(status['sampler_reap_observation_ns']) is int)
    if route in ('alarm', 'forced'):
        custody = data['sampler_custody']
        expected = (('finalized_sampler_metadata_checked', 'retained_sampler_bytes_checked',
                     'full_artifact_readback_not_checked') if route == 'alarm' else
                    ('final_owner_checked', 'expected_forced_sampler_only',
                     'retained_sampler_bytes_checked', 'full_artifact_readback_not_checked'))
        keys(custody, expected)
        need(all(custody[name] is True for name in expected))
        # True in the source receipt remains a reported claim. The byte checks
        # above establish local consistency, never the original live owner IO.
    from .contracts import canonical
    return SamplerRelations(
        route, retained['pid'], status['target_pid'], sha(canonical(derived)), paths,
        (key, 'sampler_row_policy', 'retained_sampler_streams'),
        ('original_sample_start_clock', 'native_owned_session_and_finalizer_origin'))
