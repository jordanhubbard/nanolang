"""I project retained model coordinates, never authenticated observations.

I preserve the original captures separately. I declare every physical-to-logical
path mapping and rederive dependent byte lengths and digests. Private row flags,
PIDs, ownership decisions and clocks are never supplied by this projection.
"""
import hashlib
import json

SOURCE = '/Users/runner/work/nanolang/nanolang'
OUTPUT = SOURCE + '/.test_output/postreport-descriptive-native'


def need(value, message):
    if not value:
        raise RuntimeError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def encode(value, *, compact=False):
    return (json.dumps(value, ensure_ascii=True, allow_nan=False,
                       **({'separators': (',', ':')} if compact else {'indent': 2})) + '\n').encode()


class Projection:
    def __init__(self, route, capture):
        self.route = route
        self.source = capture
        self.output = OUTPUT + ('/single-product' if route == 'product' else '/controls/' + route)
        mapping = {
            capture['source_root']: SOURCE,
            capture['output_root']: self.output,
            capture['query_path']: OUTPUT + '/fixed-preparation/helpers/query_identity',
        }
        root = capture['physical_root']
        if route != 'product':
            helper = 'owned_held_writer' if route == 'held-writer' else 'owned_fixture'
            folder = 'held-helper' if route == 'held-writer' else 'helpers'
            mapping[root + '/' + helper] = OUTPUT + '/fixed-preparation/' + folder + '/' + helper
        else:
            mapping[capture['sample_tool']] = '/usr/bin/sample'
        self.mapping = tuple(sorted(mapping.items(), key=lambda row: (-len(row[0]), row[0])))
        self.pins = {}

    def text(self, value):
        for before, after in self.mapping:
            value = value.replace(before, after)
        return value

    def raw(self, value):
        for before, after in self.mapping:
            value = value.replace(before.encode(), after.encode())
        return value

    def value(self, value):
        if type(value) is str:
            if value in self.pins:
                return self.pins[value][1]
            return self.text(value)
        if type(value) is list:
            return [self.value(item) for item in value]
        if type(value) is not dict:
            return value
        result = {self.text(key): self.value(item) for key, item in value.items()}
        for key in value:
            if key.endswith('_hex') and type(value[key]) is str:
                raw = bytes.fromhex(value[key])
                # Query packets are one compact LF JSON record. Their embedded
                # path result lengths must describe the projected bytes too.
                if key == 'raw_hex' and raw.startswith(b'{'):
                    raw = encode(self.value(json.loads(raw)), compact=True)
                else:
                    raw = self.raw(raw)
                result[key] = raw.hex()
                if key == 'bytes_hex' and 'result' in result and value['result'] > 0:
                    result['result'] = len(raw)
                if key == 'raw_hex':
                    for length in ('retained_bytes', 'total_bytes'):
                        if length in result:
                            need(value[length] == len(bytes.fromhex(value[key])),
                                 'I refuse to normalize truncated model stream data.')
                            result[length] = len(raw)
                    if 'sha256' in result:
                        result['sha256'] = sha(raw)
        old_digest = value.get('sha256')
        if old_digest in self.pins:
            size, digest = self.pins[old_digest]
            result['sha256'] = digest
            for key in ('bytes', 'size'):
                if key in result:
                    result[key] = size
            if type(result.get('metadata')) is dict and 'size' in result['metadata']:
                result['metadata']['size'] = size
        # A raw owner row binds each retained channel to one actual file. All
        # positive model streams are complete; I reject any truncated baseline.
        if type(value.get('files')) is dict and type(value.get('channels')) is dict:
            for channel, file in value['files'].items():
                if type(file) is dict and file.get('sha256') in self.pins:
                    size, _ = self.pins[file['sha256']]
                    original = value['channels'][channel]
                    need(original['retained_bytes'] == original['total_bytes'] == file['bytes'],
                         'I require untruncated positive model owner streams.')
                    result['channels'][channel]['retained_bytes'] = size
                    result['channels'][channel]['total_bytes'] = size
        return result

    def files(self, originals, *, opaque=()):
        """I solve only the acyclic file/hash relations, with a finite bound."""
        need(type(originals) is dict and len(originals) <= 1024,
             'I require a bounded retained model file set.')
        projected = {}
        for iteration in range(16):
            changed = False
            for name, raw in sorted(originals.items()):
                if name in opaque:
                    body = raw
                elif name.endswith(('.json', '.stdout')) and raw.startswith(b'{'):
                    try:
                        parsed = json.loads(raw)
                    except (ValueError, UnicodeError):
                        body = self.raw(raw)
                    else:
                        compact = name.endswith('.stdout')
                        body = encode(self.value(parsed), compact=compact)
                        if body == encode(parsed, compact=compact):
                            body = raw
                else:
                    body = self.raw(raw)
                new = (len(body), sha(body))
                old = sha(raw)
                need(old not in self.pins or self.pins[old][0] >= 0,
                     'I require an existing model pin.')
                if self.pins.get(old) != new:
                    self.pins[old] = new
                    changed = True
                projected[name] = body
            if not changed:
                return projected
        raise RuntimeError('I refuse cyclic or nonconvergent model reference projection.')

    def receipt(self):
        return dict(kind='explicit_synthetic_model_coordinate_projection_v1',
                    route=self.route, paths=[list(row) for row in self.mapping],
                    source_captures_preserved=True, byte_relations_rederived=True,
                    private_row_flags_projected=False, clocks_projected=False,
                    source_host_authenticated=False, native_execution=False)
