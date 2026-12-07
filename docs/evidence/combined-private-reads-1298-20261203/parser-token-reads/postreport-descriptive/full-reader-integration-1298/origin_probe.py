"""I reproduce only my CPython 3.12 typing alias admission failure and repair."""
import argparse
import ast
import dataclasses
import hashlib
import importlib
import importlib.machinery
import json
import os
from pathlib import Path
import resource
import stat
import sys
import traceback
import types
from unittest.mock import patch
import zipfile

BASE = Path(__file__).resolve().parent
PRIOR = Path('/vol1/nanolang/qualification-sidecars/fullreader-cold-1796639572304937382/package/bootstrap.py')
PRIOR_SHA = 'c083ec31de89459127eebeb6465f12b6d575e4b8cc6bb4bc2e32a4fee3bb866a'
POLICY_SHA = 'caf91b29585dbdea07e5bfd364ea62476b21d70ceac0f330f30a1072bd358079'


def need(value, message):
    if not value:
        raise RuntimeError(message)


def snapshot(path, expected_size, expected_sha):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    try:
        before = os.fstat(fd)
        need(stat.S_ISREG(before.st_mode) and before.st_nlink == 1 and
             before.st_size == expected_size and 0 < expected_size <= 2 * 1024 ** 2,
             'I require a bounded single-link reviewed probe input.')
        raw = bytearray()
        while len(raw) < expected_size:
            chunk = os.read(fd, min(65536, expected_size - len(raw)))
            need(bool(chunk), 'I refuse a shortened probe input.')
            raw.extend(chunk)
        fields = ('st_dev', 'st_ino', 'st_mode', 'st_nlink', 'st_size', 'st_mtime_ns', 'st_ctime_ns')
        mark = lambda metadata: tuple(getattr(metadata, key) for key in fields)
        need(os.read(fd, 1) == b'' and mark(os.fstat(fd)) == mark(before) and
             hashlib.sha256(raw).hexdigest() == expected_sha,
             'I refuse changed reviewed probe bytes.')
        return bytes(raw)
    finally:
        os.close(fd)


def main():
    need(sys.version_info[:2] == (3, 12) and sys.flags.isolated and
         sys.flags.no_site and sys.dont_write_bytecode, 'I require my original failing isolated mode.')
    pins = json.loads((BASE / 'cold-execution-pins.json').read_bytes())
    own_pin = pins['qualification']['origin_probe.py']
    snapshot(Path(__file__).resolve(), own_pin['bytes'], own_pin['sha256'])
    raw_policy = snapshot(BASE / 'interpreter-policy.json', (BASE / 'interpreter-policy.json').stat().st_size, POLICY_SHA)
    interpreter = next(row for row in json.loads(raw_policy)['interpreters'] if row['version'] == sys.version)
    for name in interpreter['preload']:
        need(name.split('.')[0] in sys.stdlib_module_names, 'I preload only the pinned standard library.')
        importlib.import_module(name)
    old_raw = snapshot(PRIOR, PRIOR.stat().st_size, PRIOR_SHA)
    current_pin = pins['bootstrap']
    new_raw = snapshot(BASE / 'bootstrap.py', current_pin['bytes'], current_pin['sha256'])
    modules = []
    for label, raw in (('old', old_raw), ('new', new_raw)):
        module = types.ModuleType('_focused_bootstrap_origin_' + label)
        module.__file__ = str(PRIOR if label == 'old' else BASE / 'bootstrap.py')
        sys.modules[module.__name__] = module
        exec(compile(raw, module.__file__, 'exec', dont_inherit=True), module.__dict__)
        modules.append(module)
    old, new = modules
    owned = {id(module) for module in modules}
    checks = []
    def refuses(label, module, expected_name):
        failed = []
        original_need = module._need
        def traced(condition):
            if not condition:
                frame = sys._getframe(1)
                need(frame.f_code is module._origins.__code__, 'I attribute the exact origin predicate frame.')
                failed.append(frame.f_locals.get('name'))
            return original_need(condition)
        with patch.object(module, '_need', traced):
            try:
                module._origins(interpreter, owned)
            except module.BootstrapRefusal:
                need(failed == [expected_name], 'I require my refusal at the exact intended module name.')
                checks.append(label)
            else:
                raise RuntimeError('I require my focused origin refusal: ' + label)
    need(all(name in sys.modules for name in ('typing.io', 'typing.re')),
         'I require both observed aliases in this probe state.')
    refuses('unchanged failed source rejects actual typing.io', old, 'typing.io')
    with patch.dict(sys.modules):
        del sys.modules['typing.io']
        del sys.modules['typing.re']
        old._origins(interpreter, owned)
        checks.append('old source passes after removing only the two observed aliases')
    new._origins(interpreter, owned)
    checks.append('repaired source admits the same complete probe module state')
    for name in ('typing.io', 'typing.re'):
        replacement = types.ModuleType(name)
        replacement.__spec__ = importlib.machinery.ModuleSpec(name, loader=None, origin='frozen')
        with patch.dict(sys.modules, {name: replacement}):
            refuses('replacement object with forged frozen origin ' + name, new, name)
        with patch.dict(sys.modules, {name: object()}):
            refuses('replacement non-module object ' + name, new, name)
    with patch.dict(sys.modules, {'typing.unreviewed': types.ModuleType('typing.unreviewed')}):
        refuses('no typing namespace prefix exemption', new, 'typing.unreviewed')
    typing = sys.modules['typing']
    with patch.object(typing, '__spec__', importlib.machinery.ModuleSpec('typing', loader=None, origin='built-in')):
        refuses('alias parent origin refuses after generic parent admission', new, 'typing.io')
    print(json.dumps(dict(kind='focused_bootstrap_origin_repair', complete=True, checks=checks,
        old_bootstrap_sha256=PRIOR_SHA, new_bootstrap_sha256=current_pin['sha256'],
        probe=own_pin,
        interpreter=sys.version, full_suite_run=False, model_cases_run=False,
        native_execution=False, independent_full_reader_checked=False)))


if __name__ == '__main__':
    main()
