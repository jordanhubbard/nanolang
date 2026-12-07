"""I share bounded data contracts; I grant no artifact or native authority."""
from dataclasses import dataclass
import hashlib
import json
import re


class _Invalid(Exception):
    pass


class ArtifactRefusal(RuntimeError):
    pass


def need(value):
    if not value:
        raise _Invalid()


def refuse():
    try:
        raise ArtifactRefusal('I refuse my independent artifact read.')
    except ArtifactRefusal as error:
        error.__cause__ = None
        error.__context__ = None
        error.__suppress_context__ = False
        raise


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(value, length=64):
    need(type(value) is str and len(value) == length and
         all(char in '0123456789abcdef' for char in value))
    return value


def integer(value, minimum=0, maximum=(1 << 127) - 1):
    need(type(value) is int and minimum <= value <= maximum)
    return value


def keys(value, expected):
    need(type(value) is dict and set(value) == set(expected))


def same(left, right):
    if type(left) is not type(right):
        return False
    if type(left) is dict:
        return set(left) == set(right) and all(same(left[k], right[k]) for k in left)
    if type(left) in (list, tuple):
        return len(left) == len(right) and all(same(a, b) for a, b in zip(left, right))
    return left == right


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=True, allow_nan=False).encode('ascii')


def path(value):
    need(type(value) is str and value and value.isascii() and len(value) <= 4096)
    parts = value.split('/')
    need(len(parts) <= 24 and all(0 < len(part) <= 200 and part not in ('.', '..') and
         re.fullmatch(r'[A-Za-z0-9_.-]+', part) is not None for part in parts))
    return value


def _pairs(items):
    result = {}
    for key, value in items:
        need(key not in result)
        result[key] = value
    return result


def _int_text(raw):
    need(len(raw) <= 40)
    return integer(int(raw), -(1 << 127))


def _no_number(raw):
    raise _Invalid()


def document(raw, limit, *, depth=32, tokens=2_000_000, string=1_048_576):
    """I bound JSON shape before parsing and reject duplicate/noninteger numbers."""
    need(type(raw) is bytes and 0 < len(raw) <= limit)
    quoted = False
    escape = False
    start = 0
    stack = []
    count = 0
    for pos, char in enumerate(raw):
        if quoted:
            need(pos - start <= string)
            if escape:
                escape = False
            elif char == 92:
                escape = True
            elif char == 34:
                quoted = False
        elif char == 34:
            quoted = True
            start = pos + 1
        elif char in (123, 125, 91, 93, 58, 44):
            count += 1
            need(count <= tokens)
            if char in (123, 91):
                stack.append(char)
                need(len(stack) <= depth)
            elif char in (125, 93):
                need(bool(stack) and stack.pop() == (123 if char == 125 else 91))
    need(not quoted and not stack)
    value = json.loads(raw.decode('utf-8'), object_pairs_hook=_pairs,
                       parse_int=_int_text, parse_float=_no_number,
                       parse_constant=_no_number)
    need(type(value) is dict)
    pending = [value]
    count = 0
    while pending:
        item = pending.pop()
        count += 1
        need(count <= tokens)
        if type(item) is dict:
            for key, child in item.items():
                need(type(key) is str and len(key) <= string)
                pending.append(child)
        elif type(item) is list:
            pending.extend(item)
        elif type(item) is str:
            need(len(item) <= string and not any(0xD800 <= ord(c) <= 0xDFFF for c in item))
        else:
            need(item is None or type(item) in (bool, int))
    return value


@dataclass(frozen=True, slots=True)
class Ref:
    role: str
    path: str
    bytes: int
    sha256: str


def reference(role, relative, size, checksum):
    need(type(role) is str and 0 < len(role.encode('utf-8')) <= 8192 and
         not any(ord(c) < 32 or 127 <= ord(c) <= 159 or 0xD800 <= ord(c) <= 0xDFFF for c in role))
    path(relative)
    integer(size, 0, 1024 ** 3)
    digest(checksum)
    return Ref(role, relative, size, checksum)


def inventory(rows):
    need(type(rows) is tuple and 0 < len(rows) <= 16384)
    previous = ''
    total = 0
    result = {}
    for row in rows:
        need(type(row) is tuple and len(row) == 3)
        name, size, checksum = row
        path(name)
        need(previous < name)
        previous = name
        integer(size, 0, 1024 ** 3)
        digest(checksum)
        total += size
        need(total <= 8 * 1024 ** 3)
        result[name] = (size, checksum)
    return result
