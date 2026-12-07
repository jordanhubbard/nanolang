"""I copy reported private sampler policy; I perform no ownership operation."""

FIELDS = ('schema', 'label', 'pid', 'owned_session', 'cleanup_decided',
          'reap_after_finalizers')
FLAGS = ('owned_session', 'cleanup_decided', 'reap_after_finalizers')


class PolicyRefusal(RuntimeError):
    def __init__(self, reason):
        self.reason = reason
        super().__init__('I refuse my retained sampler row policy.')


def _need(condition, reason):
    if not condition:
        raise PolicyRefusal(reason) from None


def _capsule(value):
    _need(type(value) is dict and set(value) == set(FIELDS), 'capsule_schema')
    _need(type(value['schema']) is int and value['schema'] == 1, 'schema_version')
    _need(type(value['label']) is str and value['label'] == 'sample', 'label')
    _need(type(value['pid']) is int and 1 <= value['pid'] <= 2**31 - 1, 'pid')
    _need(all(type(value[key]) is bool for key in FLAGS), 'flag_types')


def capture(row):
    """I retain a fresh primitive copy of the actual row's reported values."""
    _need(type(row) is dict, 'row_type')
    _need(all(key in row for key in FIELDS[1:]), 'row_fields')
    value = dict(schema=1)
    value.update((key, row[key]) for key in FIELDS[1:])
    _capsule(value)
    return value


def verify_unchanged(capsule, row):
    """I detect a changed cached row without changing it or the retained copy."""
    _capsule(capsule)
    current = capture(row)
    _need(capsule == current, 'changed_cached_policy')

