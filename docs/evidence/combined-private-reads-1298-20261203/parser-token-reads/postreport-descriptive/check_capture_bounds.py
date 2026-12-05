"""I compare reference primitives, never native destinations or producer returns."""
import ast
import builtins
import contextlib
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
from unittest.mock import patch

B = Path(__file__).resolve().parent
PIN_SHA = '4be6f05a9bb49c7f446e8e5634437eef6572c73924c266fcedfa3dee1671c594'
checks, cases, routes = [], [], []


def check(name, ok):
    if not ok:
        raise RuntimeError('I fail my capture bounds control: ' + name)
    checks.append(dict(name=name, passed=True))


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


check('isolated no-site no-bytecode Python', sys.flags.isolated == sys.flags.no_site == 1 and sys.dont_write_bytecode)
check('evidence inode floor', os.statvfs(B).f_favail > 1000)
pin_raw = (B / 'capture-bounds-source-pins.json').read_bytes()
check('frozen source manifest', sha(pin_raw) == PIN_SHA)
pins = json.loads(pin_raw)
sealed = {}
for name, row in pins['files'].items():
    raw = (B / name).read_bytes()
    check('sealed exact source/data ' + name, len(raw) == row['bytes'] and sha(raw) == row['sha256'])
    sealed[name] = raw
puck_path = B.parents[4] / 'src/module_builder.c'
puck_raw = puck_path.read_bytes()
check('protected Puck input sealed', sha(puck_raw) == 'bb1485f6d941ee5357b8cb76c249e4bd6cbfca4545d6934048915c703c3325cc')
current = (B / 'native_controller.py').read_bytes()
delta_raw = (B / 'capture-bounds-delta.json').read_bytes()
delta = json.loads(delta_raw)
old = sealed[delta['archive']]
check('controller epochs', sha(old) == delta['before_sha256'] and sha(current) == delta['after_sha256'])
inverse = current.decode()
for row in reversed(delta['replacements']):
    check('unique source inverse row', inverse.count(row['after']) == 1)
    inverse = inverse.replace(row['after'], row['before'])
check('complete source inverse', inverse.encode() == old)
old_defs = {n.name: n for n in ast.parse(old).body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
defs = {n.name: n for n in ast.parse(current).body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
check('definition set unchanged', set(old_defs) == set(defs))
for name in sorted(old_defs.keys() - {'completed_capture_reference'}):
    check('other AST unchanged ' + name, ast.dump(old_defs[name], include_attributes=False) == ast.dump(defs[name], include_attributes=False))

# Reproduce every prior parent check at its exact source epoch. Nested adapters
# in that checker still see their own older source, not the new controller.
read_map = {str(B / name): raw for name, raw in sealed.items()}
read_map[str(B / 'native_controller.py')] = old
read_map[str(puck_path)] = puck_raw


def read_sealed(path):
    if os.fspath(path) not in read_map:
        raise RuntimeError('I refuse an unmapped historical capture source read.')
    return read_map[os.fspath(path)]


parent = dict(__file__=str(B / 'check_parent_custody.py'), __name__='capture_historical_parent')
captured = io.StringIO()
original_read = Path.read_bytes
with patch.object(Path, 'read_bytes', read_sealed), contextlib.redirect_stdout(captured):
    exec(compile(sealed['check_parent_custody.py'], parent['__file__'], 'exec'), parent)
check('outer read adapter restored', Path.read_bytes is original_read)
historical_raw = captured.getvalue().encode()
historical = json.loads(historical_raw)
check('exact parent epoch assertions and output preserved', historical_raw == sealed['parent-custody-315.stdout.json'] and historical['count'] == 1638)
check('nested historical prefix preserved', historical['historical_prefix_checks'] == 2714)
reader = sys.modules['reader_inputs']
ns = parent['ns']
history = parent['history']
history['raw'] = current
history['checks'] = []
policy = ns['capture_policy']
words = ns['dependency_words']
check('reader and producer ceiling agree', reader.MAX_RESOLUTION_RECEIPT == policy.MAX_MANIFEST == 32 * 1024**2)


def install(predicate):
    parent['install'](defs['prepare'])
    exec(compile(ast.Module(body=[predicate], type_ignores=[]), '<actual-reference-predicate>', 'exec'), ns)


def prepare():
    return ns['prepare'](archive='model', metadata='model', job='model', output=parent['history']['OUT'])


def public(context):
    names = ('command_values', 'command_storage', 'command_attempts', 'resource_values', 'resource_storage', 'resource_attempts')
    return ns['helper_commands_public'](context['toolchain'], *(context[name] for name in names))


nominal, references = [], []
for label, predicate in (('old', old_defs['completed_capture_reference']), ('current', defs['completed_capture_reference'])):
    install(predicate)
    context = prepare()
    nominal.append(ns['prepared_unchanged'](context))
    check('normal ten-command model completes ' + label, len(history['M'].commands) == history['M'].finalizations == 10 and not history['M'].fds)
    if label == 'current':
        for key in policy.COMMAND_KEYS:
            references.append(('owner:' + key, context['command_values'][key]['outcome']['storage'], policy.MAX_MANIFEST))
            references.append(('command:' + key, context['command_storage'][key], policy.MAX_COMMAND_RECEIPT))
        for group, _ in policy.GROUPS:
            references.append(('resource:' + group, context['resource_storage'][group], policy.MAX_RESOURCE_RECEIPT))
check('nominal full projection unchanged', nominal[0] == nominal[1])
check('exact normal reference count', len(references) == 22)
for role, reference, limit in references:
    before = copy.deepcopy(reference)
    check('normal producer reference ' + role, ns['completed_capture_reference'](reference, limit) is None)
    check('normal reader reference ' + role, reader._capture_reference(reference, reference['path'], limit) == (reference['device'], reference['inode']))
    check('normal row unchanged ' + role, reference == before)

BASE = dict(path='/reports/command.json', published=True, error=None, temporary_path='/reports/.owned-capture-a',
            temporary_removed=True, nlink=1, bytes=1, sha256='a' * 64, device=0, inode=1)
old_ns = dict(ns)
exec(compile(ast.Module(body=[old_defs['completed_capture_reference']], type_ignores=[]), '<pinned-old-reference-predicate>', 'exec'), old_ns)
OLD = old_ns['completed_capture_reference']
TIGHTENED = set()
for field in ('path', 'temporary_path'):
    TIGHTENED.update(field + '/' + name for name in ('relative', 'root-only', 'trailing', 'double-slash', 'dot', 'dotdot', 'NUL', 'LF', 'DEL', 'C1', 'nonASCII'))
    TIGHTENED.update((field + '/one-over4096', field + '/legacy-maximum8192'))
TIGHTENED.update(('temporary suffix/0', 'temporary suffix/201', 'temporary grammar/bad$', 'temporary grammar/bad.',
                  'temporary grammar/bad space', 'temporary grammar/é', 'wrong temporary parent', 'wrong temporary prefix', 'limit/one-over'))


def outcome(call):
    try:
        return True, call(), None, None
    except Exception as error:
        return False, None, type(error).__name__, str(error)


def case(name, value, limit, expected, *, expected_reader=None, absolute=None, expected_legacy_message=None):
    absolute = value.get('path', BASE['path']) if absolute is None and isinstance(value, dict) else BASE['path'] if absolute is None else absolute
    old_accept, _, old_error, old_message = outcome(lambda: OLD(value, limit))
    p, _, pe, pm = outcome(lambda: ns['completed_capture_reference'](value, limit))
    r, identity, reader_error, reader_message = outcome(lambda: reader._capture_reference(value, absolute, limit))
    expected_reader = expected if expected_reader is None else expected_reader
    check('explicit joint primitive case ' + name, p is expected and r is expected_reader)
    check('no producer acceptance broadening ' + name, not p or old_accept)
    check('exact intended tightening set ' + name, (old_accept and not p) is (name in TIGHTENED))
    if not old_accept:
        check('legacy refusal class/message preserved ' + name, (pe, pm) == (old_error, old_message))
    elif not p:
        check('new refusal has declared cause ' + name, (pe, pm) in {
            ('Refusal', 'I refuse invalid completed capture reference numbers.'),
            ('Refusal', 'I refuse invalid completed capture reference text.'),
            ('Refusal', 'I refuse an invalid completed capture temporary path.'),
            ('DependencyRefusal', 'I refuse my helper dependency words.')})
    if expected_legacy_message is not None:
        check('earliest existing check wins ' + name, old_message == pm == expected_legacy_message)
    if r:
        check('exact reader identity ' + name, identity == (value['device'], value['inode']))
    cases.append(dict(case=name, expected_producer=expected, expected_reader=expected_reader, producer=p, reader=r,
                      old_producer=old_accept, old_error=old_error, old_message=old_message,
                      producer_error=pe, producer_message=pm, reader_error=reader_error, reader_message=reader_message))


class IntValue(int):
    pass


class TextValue(str):
    pass


def path_of_size(size, leaf):
    left = size - len(leaf) - 2
    # Keep components bounded without claiming OS existence or Tree namespace.
    components = []
    while left > 191:
        components.append('a' * 190)
        left -= 191
    components.append('b' * left)
    return '/' + '/'.join(components) + '/' + leaf


io_attempts = []
def forbidden(*args, **kwargs):
    io_attempts.append(True)
    raise RuntimeError('I forbid reference predicate IO.')


with patch.object(os, 'open', forbidden), patch.object(builtins, 'open', forbidden), patch.object(Path, 'resolve', forbidden), patch.object(Path, 'read_bytes', forbidden):
    cap = 32 * 1024**2
    case('nominal', dict(BASE), cap, True)
    root = dict(BASE, path='/x', temporary_path='/.owned-capture-a')
    case('root-level path', root, cap, True)
    case('path equals temporary parity only', dict(BASE, path='/reports/.owned-capture-x', temporary_path='/reports/.owned-capture-x'), cap, True)
    for field in ('path', 'temporary_path'):
        for label, value in (('relative', 'relative'), ('root-only', '/'), ('empty', ''), ('trailing', '/reports/'),
                             ('double-slash', '/reports//bad'), ('dot', '/reports/./bad'), ('dotdot', '/reports/../bad'),
                             ('NUL', '/reports/bad\0'), ('LF', '/reports/bad\n'), ('DEL', '/reports/bad\x7f'),
                             ('C1', '/reports/bad\x80'), ('nonASCII', '/reports/é'), ('bytes', b'/reports/bad'),
                             ('None', None), ('bool', True), ('subclass', TextValue(BASE[field]))):
            row = dict(BASE); row[field] = value
            case(field + '/' + label, row, cap, False)
    leaf = 'x' * 16
    maximum = path_of_size(4096, leaf)
    row = dict(BASE, path=maximum, temporary_path=maximum.rpartition('/')[0] + '/.owned-capture-a')
    check('independent maximum path lengths', len(row['path']) == len(row['temporary_path']) == 4096)
    case('path and temporary exact4096', row, cap, True)
    for field in ('path', 'temporary_path'):
        over = dict(row); over[field] += 'x'
        case(field + '/one-over4096', over, cap, False)
        for length in (8192, 8193):
            legacy = dict(BASE); legacy[field] = '/' + 'x' * (length - 1)
            case(field + ('/legacy-maximum8192' if length == 8192 else '/legacy-one-over8193'), legacy, cap, False)
    for length, expected in ((0, False), (1, True), (200, True), (201, False)):
        case('temporary suffix/' + str(length), dict(BASE, temporary_path='/reports/.owned-capture-' + 'a' * length), cap, expected)
    for suffix in ('a-b_c0', 'bad$', 'bad.', 'bad space', 'é'):
        case('temporary grammar/' + suffix, dict(BASE, temporary_path='/reports/.owned-capture-' + suffix), cap, suffix == 'a-b_c0')
    case('wrong temporary parent', dict(BASE, temporary_path='/elsewhere/.owned-capture-a'), cap, False)
    case('wrong temporary prefix', dict(BASE, temporary_path='/reports/.other-a'), cap, False)
    case('printable canonical path remains accepted', dict(BASE, path='/reports/a b"c\\d.json'), cap, True)
    high = (1 << 127) - 1
    for field in ('device', 'inode'):
        for label, value, expected in (('zero', 0, field == 'device'), ('one', 1, True), ('maximum', high, True), ('overflow', high + 1, False),
                                       ('negative', -1, False), ('bool', True, False), ('float', 1.0, False), ('str', '1', False), ('subclass', IntValue(1), False)):
            row = dict(BASE); row[field] = value
            case(field + '/' + label, row, cap, expected)
    for label, limit in (('owner', cap), ('command', 16 * 1024**2), ('resource', 65536)):
        for suffix, size, expected in (('one', 1, True), ('maximum', limit, True), ('one-over', limit + 1, False), ('zero', 0, False),
                                        ('negative', -1, False), ('bool', True, False), ('float', 1.0, False), ('subclass', IntValue(1), False)):
            case(label + ' bytes/' + suffix, dict(BASE, bytes=size), limit, expected)
    for label, limit, expected in (('one', 1, True), ('maximum', cap, True), ('one-over', cap + 1, False), ('zero', 0, False),
                                  ('negative', -1, False), ('bool', True, False), ('float', float(cap), False), ('str', '1', False), ('subclass', IntValue(1), False)):
        case('limit/' + label, dict(BASE), limit, expected)
    for field, values in (('published', (False, 1, None)), ('error', (False, 'failure', 0)), ('temporary_removed', (False, 1, None)), ('nlink', (0, 2, True, 1.0, '1'))):
        for number, value in enumerate(values):
            row = dict(BASE); row[field] = value
            case(field + '/invalid' + str(number), row, cap, False)
    for label, value in (('uppercase', 'A' * 64), ('short', 'a' * 63), ('long', 'a' * 65), ('nonhex', 'g' * 64), ('bytes', b'a' * 64), ('subclass', TextValue('a' * 64))):
        case('digest/' + label, dict(BASE, sha256=value), cap, False)
    for key in BASE:
        row = dict(BASE); del row[key]
        case('missing key/' + key, row, cap, False)
    case('extra key', dict(BASE, extra=None), cap, False)
    for name, value, message in (
        ('keys', dict(BASE, extra=None, published=False, bytes=0, sha256='bad'), 'I refuse an incomplete completed capture reference.'),
        ('status', dict(BASE, published=False, bytes=0, sha256='bad'), 'I refuse an unclean completed capture reference.'),
        ('numbers', dict(BASE, bytes=0, sha256='bad'), 'I refuse invalid completed capture reference numbers.'),
        ('text', dict(BASE, sha256='bad'), 'I refuse invalid completed capture reference text.')):
        case('existing check precedence/' + name, value, cap, False, expected_legacy_message=message)
    for name, value in (('none', None), ('list', []), ('tuple', tuple(BASE.items()))):
        case('row type/' + name, value, cap, False)
    case('reader expected destination remains independent', dict(BASE), cap, True, expected_reader=False, absolute='/other/command.json')
    original_counter = json.loads(sealed['capture-bounds-original-countermodels.json'])
    check('original countermodel source pin', original_counter['producer_sha256'] == sha(old))
    counter_replays = []
    for recorded in original_counter['cases']:
        row = dict(BASE); mode = recorded['case']; limit = cap
        if mode == 'path-one-over': row['path'] = '/' + 'x' * 4096
        elif mode == 'nonASCII': row['path'] = '/reports/é.json'
        elif mode == 'relative': row['path'] = 'reports/command.json'
        elif mode == 'control-byte': row['path'] = '/reports/bad\n.json'
        elif mode == 'wrong-temp-parent': row['temporary_path'] = '/other/.owned-capture-a'
        elif mode == 'empty-temp-suffix': row['temporary_path'] = '/reports/.owned-capture-'
        elif mode == 'temp-suffix-one-over': row['temporary_path'] = '/reports/.owned-capture-' + 'a' * 201
        elif mode == 'limit-one-over': limit += 1
        else: check('only original nominal counter case', mode == 'nominal')
        old_accept, _, _, _ = outcome(lambda: OLD(row, limit))
        new_accept, _, _, _ = outcome(lambda: ns['completed_capture_reference'](row, limit))
        reader_accept, _, _, _ = outcome(lambda: reader._capture_reference(row, row['path'], limit))
        check('reproduce exact pre-edit countermodel ' + mode,
              old_accept is recorded['producer_accepts'] is True and reader_accept is recorded['reader_accepts'] and
              new_accept is (mode == 'nominal') and limit == recorded['limit'] and
              len(row['path']) == recorded['path_characters'] and len(row['temporary_path']) == recorded['temporary_characters'])
        counter_replays.append(dict(case=mode, old_producer=old_accept, current_producer=new_accept, reader=reader_accept))
    check('every intended tightening case exercised', TIGHTENED == {row['case'] for row in cases if row['old_producer'] and not row['producer']})
check('direct primitive IO never attempted', io_attempts == [])


def corrupt(context, role, corruption):
    key = policy.COMMAND_KEYS[0]
    if role == 'owner':
        reference = context['command_values'][key]['outcome']['storage']
        field = 'path' if corruption == 'canonical' else 'temporary_path'
        reference[field] = '/reports/é.json' if corruption == 'canonical' else '/elsewhere/.owned-capture-a'
        context['command_values'][key]['receipt']['owner_manifest'][field] = reference[field]
    elif role == 'command':
        context['command_storage'][key]['path' if corruption == 'canonical' else 'temporary_path'] = '/reports/é.json' if corruption == 'canonical' else '/elsewhere/.owned-capture-a'
    else:
        context['resource_storage']['helpers']['path' if corruption == 'canonical' else 'temporary_path'] = '/reports/é.json' if corruption == 'canonical' else '/elsewhere/.owned-capture-a'


for role, corruption in ((role, corruption) for role in ('owner', 'command', 'resource') for corruption in ('canonical', 'temporary')):
    for route in ('public', 'readback', 'prepare'):
        install(defs['completed_capture_reference'])
        stopped = []
        if route == 'prepare':
            original_public = ns['helper_commands_public']
            names = ('command_values', 'command_storage', 'command_attempts', 'resource_values', 'resource_storage', 'resource_attempts')
            def intercept(toolchain, *values):
                corrupt(dict(zip(names, values)), role, corruption)
                stopped.append((len(history['M'].events), len(history['M'].commands), history['M'].finalizations))
                try:
                    return original_public(toolchain, *values)
                except Exception as error:
                    stopped.append(error)
                    raise
            ns['helper_commands_public'] = intercept
            action = prepare
        else:
            context = prepare()
            corrupt(context, role, corruption)
            stopped.append((len(history['M'].events), len(history['M'].commands), history['M'].finalizations))
            action = (lambda: public(context)) if route == 'public' else (lambda: ns['prepared_unchanged'](context))
        caught = None
        try:
            action()
        except BaseException as error:
            caught = error
        label = role + '/' + corruption + '/' + route
        model = history['M']
        expected_class = words.DependencyRefusal if corruption == 'canonical' else history['Refusal']
        expected_message = 'I refuse my helper dependency words.' if corruption == 'canonical' else 'I refuse an invalid completed capture temporary path.'
        check('reference refusal remains fatal ' + label, type(caught) is expected_class and str(caught) == expected_message)
        check('no later model work after refusal ' + label, stopped[0] == (len(model.events), len(model.commands), model.finalizations) and not model.fds)
        if route == 'prepare':
            check('prepare retains exact canonical refusal ' + label, caught is stopped[1] and caught.native_preparation_custody['product_attempted'] is False and
                  caught.native_preparation_custody['full_entry_point_must_not_continue'] is True)
        routes.append(dict(role=role, corruption=corruption, route=route, error_type=type(caught).__name__, returned=False, later_work=False))
check('current modeled callbacks pass', all(row['passed'] is True for row in history['checks']))
print(json.dumps(dict(kind='completed_capture_reference_primitive_correspondence_controls', count=len(checks), checks=checks, cases=cases, routes=routes, counter_replays=counter_replays,
                     normal_reference_count=len(references), historical_parent_checks=historical['count'], historical_nested_checks=historical['historical_prefix_checks'],
                     historical_parent_stdout_sha256=sha(historical_raw), current_model_callback_checks=len(history['checks']), current_model_callback_results=history['checks'],
                     source_sha256=sha(current), delta_sha256=sha(delta_raw), source_pins_sha256=PIN_SHA, puck_sha256=sha(puck_raw),
                     conditional_primitive_correspondence_checked=True, actual_current_predicate_AST=True, actual_destination_binding_checked=False,
                     full_JSON_or_Tree_namespace_checked=False, actual_producer_returns_checked=False, actual_FD_qualification=False,
                     native_execution=False, whole_main_approved=False, release_accepted=False), sort_keys=True))
