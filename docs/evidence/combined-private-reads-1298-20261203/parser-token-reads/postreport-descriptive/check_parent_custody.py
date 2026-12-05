"""I preserve preparation primaries in actual source ASTs with modeled operations."""
import ast
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import types
from unittest.mock import patch

B = Path(__file__).resolve().parent
PIN_SHA = '11f25a652ff58de7bfa47a939efc09be318269d1ccf71a2b78aee3c486296521'
checks = []


def check(name, ok):
    if not ok:
        raise RuntimeError('I fail my parent custody control: ' + name)
    checks.append(dict(name=name, passed=True))


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


check('isolated no-site no-bytecode Python', sys.flags.isolated == sys.flags.no_site == 1 and sys.dont_write_bytecode)
check('evidence inode floor', os.statvfs(B).f_favail > 1000)
pin_raw = (B / 'parent-custody-source-pins.json').read_bytes()
check('frozen trusted input manifest', sha(pin_raw) == PIN_SHA)
pins = json.loads(pin_raw)
sealed = {}
for name, row in pins['files'].items():
    raw = (B / name).read_bytes()
    check('trusted exact bytes ' + name, len(raw) == row['bytes'] and sha(raw) == row['sha256'])
    sealed[name] = raw
current = (B / 'native_controller.py').read_bytes()
delta_raw = (B / 'parent-custody-delta.json').read_bytes()
delta = json.loads(delta_raw)
before = sealed[delta['archive']]
check('original and current source epochs', sha(before) == delta['before_sha256'] and sha(current) == delta['after_sha256'])
inverse = current.decode()
for row in reversed(delta['replacements']):
    check('unique whole-source inverse row', inverse.count(row['after']) == 1)
    inverse = inverse.replace(row['after'], row['before'])
check('complete byte inverse', inverse.encode() == before)
old_defs = {node.name: node for node in ast.parse(before).body if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
new_defs = {node.name: node for node in ast.parse(current).body if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
check('no definitions added or removed', set(old_defs) == set(new_defs))
for name in sorted(old_defs.keys() - {'prepare'}):
    check('other source AST unchanged ' + name, ast.dump(old_defs[name], include_attributes=False) == ast.dump(new_defs[name], include_attributes=False))
old_try = next(n for n in old_defs['prepare'].body if isinstance(n, ast.Try))
new_try = next(n for n in new_defs['prepare'].body if isinstance(n, ast.Try))
check('entire successful try body unchanged', ast.dump(ast.Module(body=old_try.body, type_ignores=[]), include_attributes=False) ==
      ast.dump(ast.Module(body=new_try.body, type_ignores=[]), include_attributes=False))
handler = new_try.handlers[0]
guard = handler.body[0]
check('outer primary name and raise aperture', handler.name == 'error' and len(handler.body) == 2 and isinstance(handler.body[-1], ast.Raise) and
      handler.body[-1].exc is None and all(h.name is None for h in ast.walk(guard) if isinstance(h, ast.ExceptHandler)))
check('normal reporting construction unchanged', ast.dump(old_try.handlers[0].body[0], include_attributes=False) == ast.dump(guard.body[0], include_attributes=False))
fallback_guard = guard.handlers[0].body[0]
for label, value in (('reporting', guard), ('fallback', fallback_guard)):
    check('exact BaseException guard shape ' + label, isinstance(value, ast.Try) and len(value.body) == len(value.handlers) == 1 and
          not value.orelse and not value.finalbody and isinstance(value.handlers[0].type, ast.Name) and value.handlers[0].type.id == 'BaseException' and value.handlers[0].name is None)
check('fallback exception body only suppresses reporting', len(fallback_guard.handlers[0].body) == 1 and isinstance(fallback_guard.handlers[0].body[0], ast.Pass))
fallback_ast = ast.parse("{'preparation_custody_projection_failed':True,'product_attempted':False,'full_entry_point_must_not_continue':True}", mode='eval').body
check('exact data-free literal fallback AST', isinstance(fallback_guard.body[0], ast.Assign) and
      ast.dump(fallback_guard.body[0].value, include_attributes=False) == ast.dump(fallback_ast, include_attributes=False) and
      ast.dump(fallback_guard.body[0].targets[0], include_attributes=False) == ast.dump(guard.body[0].targets[0], include_attributes=False))


# Replay the exact old checker against its own exact source, never a weakened successor.
read_map = {str(B / name): raw for name, raw in sealed.items()}
read_map[str(B / 'native_controller.py')] = before
puck_path = B.parents[4] / 'src/module_builder.c'
puck_raw = puck_path.read_bytes()
check('seal exact Puck source before historical execution', sha(puck_raw) == 'bb1485f6d941ee5357b8cb76c249e4bd6cbfca4545d6934048915c703c3325cc')
read_map[str(puck_path)] = puck_raw


def read_sealed(path):
    absolute = os.fspath(path)
    if absolute not in read_map:
        raise RuntimeError('I refuse an unmapped historical source read.')
    return read_map[absolute]


class Loader:
    def __init__(self, filename):
        self.filename = filename

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        module.__file__ = str(B / self.filename)
        exec(compile(sealed[self.filename], module.__file__, 'exec'), module.__dict__)


def spec_sealed(name, path, *args, **kwargs):
    filename = Path(path).name
    if os.fspath(path) != str(B / filename) or filename not in sealed or not filename.endswith('.py') or args or kwargs:
        raise RuntimeError('I refuse an unmapped historical source import.')
    return importlib.util.spec_from_loader(name, Loader(filename))


history = dict(__file__=str(B / 'check_producer_hardening.py'), __name__='parent_historical_controls')
captured = io.StringIO()
original_read, original_spec = Path.read_bytes, importlib.util.spec_from_file_location
with patch.object(Path, 'read_bytes', read_sealed), patch.object(importlib.util, 'spec_from_file_location', spec_sealed), contextlib.redirect_stdout(captured):
    exec(compile(sealed['check_producer_hardening.py'], history['__file__'], 'exec'), history)
check('historical adapters restored', Path.read_bytes is original_read and importlib.util.spec_from_file_location is original_spec)
historical_raw = captured.getvalue().encode()
historical = json.loads(historical_raw)
check('all original historical assertions and output preserved', historical_raw == sealed['producer-hardening-315.stdout.json'] and
      historical['count'] == len(historical['checks']) == 2714 and all(row['passed'] is True for row in historical['checks']))
history['checks'] = []
history['raw'] = current
ns = history['ns']
base_ns = dict(ns)
owner_types = dict(__name__='parent_actual_exception_classes')
owner_ast = {n.name: n for n in ast.parse(sealed['controller_owner.py']).body if isinstance(n, ast.ClassDef)}
exec(compile(ast.Module(body=[owner_ast['ControllerInterrupted'], owner_ast['UnclosedOwnership']], type_ignores=[]), '<trusted-exception-class-ASTs>', 'exec'), owner_types)


def install(node):
    ns.clear()
    ns.update(base_ns)
    history['reset']()
    exec(compile(ast.fix_missing_locations(ast.Module(body=[copy.deepcopy(node)], type_ignores=[])), '<current-or-pinned-prepare-AST>', 'exec'), ns)


def call_prepare():
    return ns['prepare'](archive='model', metadata='model', job='model', output=history['OUT'])


success = []
for label, node in (('old', old_defs['prepare']), ('current', new_defs['prepare'])):
    install(node)
    context = call_prepare()
    success.append(ns['prepared_unchanged'](context))
    model = history['M']
    check('unchanged ten-command successful model ' + label, len(model.commands) == model.finalizations == 10 and not model.fds and context['native_execution_approved'] is False)
check('complete success projection remains identical', success[0] == success[1])

FALLBACK = dict(preparation_custody_projection_failed=True, product_attempted=False, full_entry_point_must_not_continue=True)
SITES = ('output', 'restored', 'nested', 'deepcopy', 'first-scan', 'published-scan', 'slot-get', 'command-call', 'attachment', 'fallback-denied', 'stale-denied')
cases = []


def exercise(node, primary_kind, site, secondary_kind, *, reporting=True):
    install(node)
    armed, assignments, scans = [False], [0], [0]
    injected = []
    secondary = secondary_kind('synthetic-reporting')
    def reporting_error():
        injected.append(site)
        raise secondary
    base = {'RuntimeError': RuntimeError, 'KeyboardInterrupt': KeyboardInterrupt, 'SystemExit': SystemExit, 'MemoryError': MemoryError,
            **owner_types}[primary_kind]
    class Primary(base):
        def __setattr__(self, name, value):
            if name == 'native_preparation_custody' and armed[0] and site in ('attachment', 'fallback-denied', 'stale-denied') and reporting:
                assignments[0] += 1
                if site != 'attachment' or assignments[0] == 1:
                    reporting_error()
            super().__setattr__(name, value)
    if primary_kind == 'ControllerInterrupted':
        primary = Primary(15)
    elif primary_kind == 'UnclosedOwnership':
        primary = Primary(types.SimpleNamespace(final_manifest={'modeled': True}), RuntimeError('modeled-inner'))
    else:
        primary = Primary('synthetic-primary')
    if site == 'stale-denied':
        primary.native_preparation_custody = {'stale': True}
    def origin():
        raise primary
    recorded = []
    def stopped_build(*args, **kwargs):
        if site == 'slot-get' and reporting:
            class Slot(dict):
                def get(self, *args):
                    reporting_error()
            kwargs['resolution_storage']['synthetic-key'] = Slot()
        armed[0] = True
        model = history['M']
        recorded.append((len(model.events), len(model.commands), model.finalizations))
        origin()
    ns['build_helpers'] = stopped_build
    def string(value):
        if armed[0] and site == 'output' and reporting:
            reporting_error()
        return str(value)
    ns['str'] = string
    restored = ns['RestoredFiles']
    class Reported(restored):
        def evidence(self):
            if armed[0] and site == 'restored' and reporting:
                reporting_error()
            return super().evidence()
    ns['RestoredFiles'] = Reported
    def get(value, name, *default):
        if armed[0] and site == 'nested' and name == 'native_restoration_custody' and reporting:
            reporting_error()
        return getattr(value, name, *default)
    ns['getattr'] = get
    def copied(value):
        if armed[0] and site == 'deepcopy' and reporting:
            reporting_error()
        return copy.deepcopy(value)
    ns['copy'] = types.SimpleNamespace(deepcopy=copied)
    def sorted_values(value):
        if armed[0] and sys._getframe(1).f_code is ns['prepare'].__code__:
            scans[0] += 1
            if reporting and ((site == 'first-scan' and scans[0] == 1) or (site == 'published-scan' and scans[0] == 2)):
                reporting_error()
        return sorted(value)
    ns['sorted'] = sorted_values
    if site == 'command-call' and reporting:
        def projection(*args):
            reporting_error()
        ns['safe_command_failure_custody'] = projection
    caught = None
    try:
        call_prepare()
    except BaseException as error:
        caught = error
    model = history['M']
    check('no later launch or event ' + primary_kind + '/' + site + '/' + secondary_kind.__name__ + '/' + str(reporting),
          recorded == [(len(model.events), len(model.commands), model.finalizations)] and not model.commands and not model.fds)
    check('exact reporting injection frontier ' + primary_kind + '/' + site + '/' + secondary_kind.__name__ + '/' + str(reporting),
          injected == ([site] * (2 if site in ('fallback-denied', 'stale-denied') else 1) if reporting else []))
    return primary, secondary, caught, origin, assignments[0]


for primary_kind in ('RuntimeError', 'KeyboardInterrupt', 'SystemExit', 'MemoryError', 'ControllerInterrupted', 'UnclosedOwnership'):
    for site in SITES:
        # A same-frontier unmutated failure must retain the normal detailed shape.
        primary, _, caught, origin, _ = exercise(new_defs['prepare'], primary_kind, site, RuntimeError, reporting=False)
        label = primary_kind + '/' + site
        check('baseline keeps exact primary ' + label, caught is primary and 'preparation_custody_projection_failed' not in primary.native_preparation_custody and
              set(primary.native_preparation_custody) == {'output', 'last_completed_stage', 'active_stage', 'restored', 'nested_restoration', 'product_attempted',
                                                       'helper_resolution_storage', 'helper_resolution_attempted_keys', 'helper_resolution_published_keys', 'command_capture', 'full_entry_point_must_not_continue'})
        for secondary_kind in (RuntimeError, KeyboardInterrupt, SystemExit, MemoryError):
            primary, secondary, caught, origin, assignments = exercise(new_defs['prepare'], primary_kind, site, secondary_kind)
            suffix = label + '/' + secondary_kind.__name__
            check('exact original primary survives ' + suffix, caught is primary and primary.__context__ is not secondary)
            tb = primary.__traceback__
            while tb.tb_next:
                tb = tb.tb_next
            check('original traceback origin survives ' + suffix, tb.tb_frame.f_code is origin.__code__)
            value = primary.__dict__.get('native_preparation_custody')
            if site == 'fallback-denied':
                check('denied fallback may be absent ' + suffix, value is None and assignments == 2)
            elif site == 'stale-denied':
                check('denied fallback may remain stale ' + suffix, value == {'stale': True} and assignments == 2)
            else:
                check('fixed distinguishable fallback ' + suffix, value == FALLBACK and set(value) == set(FALLBACK) and 'command_capture' not in value and 'active_stage' not in value and
                      'synthetic-' not in json.dumps(value))
            cases.append(dict(primary=primary_kind, site=site, secondary=secondary_kind.__name__, primary_identity=True, origin_preserved=True, later_launch=False))

normal_shapes = []
for node in (old_defs['prepare'], new_defs['prepare']):
    primary, _, caught, _, _ = exercise(node, 'RuntimeError', 'output', OSError, reporting=False)
    check('normal report retains original primary', caught is primary)
    normal_shapes.append(list(primary.native_preparation_custody.items()))
check('normal failure values and key order unchanged', normal_shapes[0] == normal_shapes[1])

# Current code must also keep the old nested command-projection assertion exactly.
install(new_defs['prepare'])
primary, secondary = RuntimeError('synthetic-primary'), OSError('synthetic-reporting')
def fail_primary(*args):
    raise primary
def fail_secondary(*args):
    raise secondary
ns['admission'] = types.SimpleNamespace(SourceAdmission=fail_primary, ROOT=history['ROOT'])
ns['command_failure_custody'] = fail_secondary
caught = None
try:
    call_prepare()
except BaseException as error:
    caught = error
check('original nested command guard assertion unchanged on current prepare', caught is primary and caught.native_preparation_custody['command_capture'] == {'projection_failed': True})
check('original nested payload exclusion unchanged', all(word not in json.dumps(caught.native_preparation_custody) for word in ('synthetic-primary', 'synthetic-reporting')))

mutant = copy.deepcopy(new_defs['prepare'])
mutant_handler = next(n for n in mutant.body if isinstance(n, ast.Try)).handlers[0]
mutant_handler.body[0].handlers[0].body.append(mutant_handler.body.pop())
primary, secondary, caught, _, _ = exercise(mutant, 'RuntimeError', 'output', OSError)
check('misplaced raise countermodel propagates secondary', caught is secondary and caught is not primary)
check('all current modeled callback assertions pass', all(row['passed'] is True for row in history['checks']))
print(json.dumps(dict(kind='complete_parent_failure_custody_source_controls', count=len(checks), checks=checks, cases=cases,
                     historical_prefix_checks=historical['count'], historical_prefix_stdout_sha256=sha(historical_raw),
                     current_model_callback_checks=len(history['checks']), current_model_callback_results=history['checks'],
                     source_sha256=sha(current), delta_sha256=sha(delta_raw), source_pins_sha256=PIN_SHA, puck_sha256=sha(puck_raw), actual_current_prepare_AST=True,
                     actual_exception_class_AST_with_modeled_owner=True, actual_owner_or_Popen=False, actual_FD_qualification=False,
                     native_execution=False, whole_main_approved=False, release_accepted=False), sort_keys=True))
