"""I validate token framing as data; native source correspondence is separate."""
import re
if not __debug__: raise RuntimeError("I refuse optimized native frame validation.")

STRING_KIND = 3
EOF_KIND = 0
TOKEN_KEYS = {'channel', 'index', 'kind', 'line', 'column', 'raw_length',
              'value_bytes', 'raw_hex', 'decoded_hex'}


def integer(value):
    assert type(value) is int
    return value


def unhex(value):
    assert isinstance(value, str) and re.fullmatch(r'(?:[0-9a-f]{2})*', value)
    return bytes.fromhex(value)


def decode_source_string(raw):
    """I independently decode the shared decoder's seven escape spellings."""
    escapes = {ord('n'): 10, ord('t'): 9, ord('r'): 13, ord('0'): 0,
               ord('\\'): 92, ord("'"): 39, ord('"'): 34}
    output = bytearray()
    index = 0
    while index < len(raw):
        byte = raw[index]
        index += 1
        if byte == 92 and index < len(raw):
            code = raw[index]
            index += 1
            if code in escapes:
                byte = escapes[code]
            else:
                output.append(92)
                byte = code
        output.append(byte)
    return bytes(output)


def token(row, expected_index):
    assert set(row) == TOKEN_KEYS and row['channel'] == 'token'
    assert integer(row['index']) == expected_index
    assert integer(row['kind']) >= 0
    assert integer(row['line']) >= 1 and integer(row['column']) >= 1
    assert integer(row['raw_length']) >= 0 and integer(row['value_bytes']) >= 0
    if row['raw_hex'] is None:
        assert row['decoded_hex'] is None and row['raw_length'] == row['value_bytes'] == 0
        return None, None
    raw, decoded = unhex(row['raw_hex']), unhex(row['decoded_hex'])
    assert b'\0' not in raw and len(raw) == row['raw_length']
    assert len(decoded) == row['value_bytes']
    expected = decode_source_string(raw) if row['kind'] == STRING_KIND else raw
    assert decoded == expected
    return raw, decoded


def token_stream(rows):
    assert rows, 'I refuse an empty or lexically refused native token stream.'
    values = [token(row, index) for index, row in enumerate(rows)]
    assert rows[-1]['kind'] == EOF_KIND
    assert all(row['kind'] != EOF_KIND for row in rows[:-1])
    return values


def native_header(row):
    assert row["channel"] == "header" and integer(row["format"]) == 1
    assert integer(row["TOKEN_EOF"]) == EOF_KIND
    assert integer(row["TOKEN_STRING"]) == STRING_KIND
    assert integer(row["ast_kinds"]) == 48
    assert integer(row["tokens"]) > 0 and integer(row["source_bytes"]) >= 0
