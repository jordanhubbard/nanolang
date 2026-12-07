"""I copy reported private sampler policy; I perform no ownership operation."""

FIELDS = ('schema', 'label', 'pid', 'owned_session', 'cleanup_decided',
          'reap_after_finalizers')
FLAGS = ('owned_session', 'cleanup_decided', 'reap_after_finalizers')
_SAMPLE_LABEL = 'sample'
_HELD_LABEL = 'held-parent'


class PolicyRefusal(RuntimeError):
    def __init__(self, reason):
        self.reason = reason
        super().__init__('I refuse my retained sampler row policy.')


def _need(condition, reason):
    if not condition:
        raise PolicyRefusal(reason) from None


def _capsule(value, expected_label):
    _need(type(value) is dict and set(value) == set(FIELDS), 'capsule_schema')
    _need(type(value['schema']) is int and value['schema'] == 1, 'schema_version')
    _need(type(value['label']) is str and value['label'] == expected_label, 'label')
    _need(type(value['pid']) is int and 1 <= value['pid'] <= 2**31 - 1, 'pid')
    _need(all(type(value[key]) is bool for key in FLAGS), 'flag_types')


def _capture(row, expected_label):
    """I retain a fresh primitive copy of the actual row's reported values."""
    _need(type(row) is dict, 'row_type')
    _need(all(key in row for key in FIELDS[1:]), 'row_fields')
    value = dict(schema=1)
    value.update((key, row[key]) for key in FIELDS[1:])
    _capsule(value, expected_label)
    return value


def capture(row):
    return _capture(row, _SAMPLE_LABEL)


def capture_held(row):
    return _capture(row, _HELD_LABEL)


def _unchanged(capsule, row, expected_label):
    _capsule(capsule, expected_label)
    current = _capture(row, expected_label)
    _need(capsule == current, 'changed_cached_policy')


def verify_unchanged(capsule, row):
    """I preserve the sample-only public boundary."""
    _unchanged(capsule, row, _SAMPLE_LABEL)


def verify_unchanged_held(capsule, row):
    """I check the same retained held-parent policy without changing it."""
    _unchanged(capsule, row, _HELD_LABEL)
