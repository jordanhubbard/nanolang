"""I check cold loading and transaction controls, not whole-artifact acceptance."""
import ast
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback
import types
from unittest.mock import patch
import zipfile


def require(value, label):
    if not value:
        raise RuntimeError(label)


def full_worker(entry, install, execution_bytes, execution_sha):
    loader = sys.modules[entry.__package__ + '.loader']
    raw = loader._safe_file(install, 'qualification-pins.json', int(execution_bytes),
                            execution_sha, 16 * 1024 ** 2)
    execution = json.loads(raw)
    pin = execution['qualification']['model_worker.py']
    raw = loader._safe_file(install, 'qualification/model_worker.py',
                            pin['bytes'], pin['sha256'], 16 * 1024 ** 2)
    module = types.ModuleType('_full_reader_whole_model_worker')
    module.__file__ = install + '/qualification/model_worker.py'
    sys.modules[module.__name__] = module
    exec(compile(raw, module.__file__, 'exec', dont_inherit=True), module.__dict__)
    return module, execution


def main():
    require(len(sys.argv) in (6, 7) and
            (len(sys.argv) == 6 or sys.argv[6] in ('owner-focus', 'projection-focus', 'preparation-focus', 'registered-focus')),
            'I require my fixed worker argument shapes.')
    install, bootstrap_sha, output, execution_bytes, execution_sha = sys.argv[1:6]
    output = Path(output)
    checks = []
    def check(name, value):
        require(value, name)
        checks.append(name)
    def exact(action, kind):
        try:
            action()
        except BaseException as error:
            check('exact error ' + kind.__name__, type(error) is kind)
            return error
        raise RuntimeError('I require the expected refusal.')
    def admit(parent):
        volume = Path('/vol1')
        require(volume.is_mount() and parent == parent.resolve(strict=True) and
                (parent == output or output in parent.parents) and
                parent.stat().st_dev == volume.stat().st_dev and
                os.statvfs(volume).f_favail > 1000 and os.statvfs(parent).f_favail > 1000,
                'I require my current mounted /vol1 allocation parent and inode floor.')
    opened = []
    sentinel = str(output / 'never-open-artifact')
    def audit(event, args):
        if (event.startswith(('subprocess.', 'os.spawn', 'os.posix_spawn', 'os.exec')) or
                event in ('os.system', 'os.fork', 'os.forkpty', 'pty.spawn', '_posixsubprocess.fork_exec')):
            raise RuntimeError('I refuse native child execution in my cold controls.')
        if event not in ('open', 'os.mkdir'):
            return
        if event == 'open' and type(args[0]) is int:
            return  # fdopen creates no filesystem object; path allocation is checked separately.
        try:
            normalized = os.fsdecode(os.fspath(args[0]))
        except (TypeError, ValueError, UnicodeError):
            raise RuntimeError('I refuse a cold-control path I cannot normalize.') from None
        require(type(normalized) is str, 'I require a normalized filesystem path.')
        if normalized.startswith(sentinel):
            opened.append(normalized)
        if event == 'open':
            mode = args[1]
            flags = args[2]
            if (type(flags) is int and flags & (os.O_CREAT | os.O_TRUNC)) or (type(mode) is str and any(c in mode for c in 'wax')):
                admit(Path(normalized).parent)
        else:
            admit(Path(normalized).parent)
    sys.addaudithook(audit)
    package_path = Path(install)
    raw = (package_path / 'bootstrap.py').read_bytes()
    check('bootstrap variant hash', hashlib.sha256(raw).hexdigest() == bootstrap_sha)
    bootstrap = types.ModuleType('_full_reader_cold_bootstrap')
    bootstrap.__file__ = str(package_path / 'bootstrap.py')
    sys.modules[bootstrap.__name__] = bootstrap
    exec(compile(raw, bootstrap.__file__, 'exec', dont_inherit=True), bootstrap.__dict__)
    entry = bootstrap.initialize()
    if len(sys.argv) == 7 and sys.argv[6] == 'registered-focus':
        core = sys.modules[entry.__package__ + '.loader']
        execution = json.loads(core._safe_file(install, 'qualification-pins.json', int(execution_bytes),
            execution_sha, 16 * 1024**2))
        probe_pin = execution['qualification']['registration_probe.py']
        probe_raw = core._safe_file(install, 'qualification/registration_probe.py',
            probe_pin['bytes'], probe_pin['sha256'], 16 * 1024**2)
        probe = types.ModuleType('_registration_fixture_probe')
        exec(compile(probe_raw, str(package_path / 'qualification/registration_probe.py'),
            'exec', dont_inherit=True), probe.__dict__)
        return probe.qualify(entry, install, output, execution)
    if len(sys.argv) == 7:
        full, execution = full_worker(entry, install, execution_bytes, execution_sha)
        if sys.argv[6] == 'owner-focus':
            return full.qualify_owner(entry, install, output, execution['qualification'])
        if sys.argv[6] == 'projection-focus':
            return full.qualify_projection(entry, install, output, execution['qualification'])
        return full.qualify_preparation(entry, install, output, execution['qualification'])
    runtime = entry._runtime()
    manifest = json.loads((package_path / 'package-manifest.json').read_bytes())
    for name in ('prep', 'controls', 'parsers'):
        loader = getattr(runtime, name)
        check('complete cold namespace ' + name,
              set(loader._modules) == set(manifest['namespaces'][name]['modules']) and
              all(state == 'ready' for state in loader._states.values()))
    check('separate roots modules', runtime.prep._modules['reader_roots'] is not
          runtime.controls._modules['reader_roots'])
    check('separate Reference classes', runtime.prep._modules['reader_roots'].Reference is not
          runtime.controls._modules['reader_roots'].Reference)
    for loader in (runtime.prep, runtime.controls, runtime.parsers):
        for module in loader._modules.values():
            check('verified module snapshot ' + module.__name__,
                  module.__file__.startswith(install + '/') and module._bundle_data is loader._bundle)
        for (alias, relative), target in loader._aliases.items():
            spec = loader._spec(alias, install + '/' + relative)
            check('single module per file ' + alias, loader._from_spec(spec) is loader._modules[target])
    refusal_type = sys.modules[entry.__package__ + '.contracts'].ArtifactRefusal
    original_runtime = runtime
    authority_present = original_runtime.authority_store is not None
    authority_scope = ('registered_lookup_refused_before_backend' if authority_present else
                       'store_absent_refused_before_authority')
    for value in ('missing-registration', entry.ModelResult(None, None, runtime.package_sha256)):
        if original_runtime.authority_store is not None:
            store = type(original_runtime.authority_store)(original_runtime.authority_store._pins)
            entry._RUNTIME = dataclasses.replace(original_runtime, authority_store=store)
        try:
            with patch.object(entry, 'Tree', side_effect=RuntimeError('unexpected backend construction')) as backend:
                try:
                    raise RuntimeError('I keep this private outer exception out of my public refusal.')
                except RuntimeError:
                    error = exact(lambda: entry.read_registered(value, sentinel, 'directory'), refusal_type)
                check(authority_scope, backend.call_count == 0)
                check('private public refusal', error.args == ('I refuse my independent artifact read.',) and
                      error.__cause__ is None and error.__context__ is None and error.__suppress_context__ is False)
        finally:
            entry._RUNTIME = original_runtime
    check('zero artifact open', opened == [])
    tree_module = sys.modules[entry.__package__ + '.tree']
    transaction_module = sys.modules[entry.__package__ + '.transaction']
    contracts = sys.modules[entry.__package__ + '.contracts']
    root = output / 'tree-basic'
    root.mkdir(mode=0o700)
    body = b'I retain these exact bounded bytes.\n'
    (root / 'data.txt').write_bytes(body)
    (root / 'data.txt').chmod(0o600)
    session = transaction_module._ReferenceSession(tree_module.Tree(str(root)), 'directory')
    session.enter()
    ref = session.ref('data', 'data.txt', len(body))
    with session.stage((ref,)) as stage:
        check('real Tree bytes', stage.read('data') == body)
    done = session.finish(allowed_empty_directories=())
    check('Tree summary after close', session._closed and session._backend._closed and
          session._backend._root_fd is None and done.indexed_files == 1)
    for error in (KeyboardInterrupt('original'), SystemExit(19)):
        backend = tree_module.Tree(str(root))
        backend.__enter__()
        before = backend._root_fd
        with patch.object(tree_module.os, 'read', side_effect=error):
            caught = exact(backend.index, type(error))
        check('original Tree interrupt identity', caught is error and backend._failed)
        try:
            backend.close()
        except BaseException as close_error:
            check('original interrupt after close', close_error is error)
        check('interrupt closes held root', backend._root_fd is None and backend._closed)
    archive = output / 'tree-basic.zip'
    info = zipfile.ZipInfo('data.txt')
    info.create_system = 3
    info.external_attr = (0o100600 << 16)
    info.compress_type = zipfile.ZIP_DEFLATED
    with zipfile.ZipFile(archive, 'w', allowZip64=False) as target:
        target.writestr(info, body)
    data = archive.read_bytes()
    fd = os.open(archive, os.O_RDONLY)
    try:
        backend = runtime.zip_tree(fd, size=len(data), sha256=hashlib.sha256(data).hexdigest())
        session = transaction_module._ReferenceSession(backend, 'zip')
        session.enter()
    finally:
        os.close(fd)
    ref = session.ref('data', 'data.txt', len(body))
    with session.stage((ref,)) as stage:
        check('real ZipTree bytes', stage.read('data') == body)
    done = session.finish(allowed_empty_directories=())
    check('ZipTree summary after close', session._closed and backend._closed and done.indexed_files == 1)
    class Backend:
        def __init__(self, failure=None):
            self.calls = []
            self.failure = failure
        def __enter__(self):
            self.calls.append('enter')
            return self
        def index(self):
            self.calls.append('index')
            return (('data.txt', len(body), hashlib.sha256(body).hexdigest()),)
        def directories(self):
            return ()
        def read(self, name, limit):
            self.calls.append('read')
            return body
        def verify(self):
            self.calls.append('verify')
            if self.failure == 'verify':
                raise RuntimeError('modeled verify failure')
        def close(self):
            self.calls.append('close')
            if self.failure == 'close':
                raise RuntimeError('modeled close failure')
    for failure in ('verify', 'close'):
        backend = Backend(failure)
        session = transaction_module._ReferenceSession(backend, 'directory')
        session.enter()
        ref = session.ref('data', 'data.txt', len(body))
        with session.stage((ref,)) as stage:
            stage.read('data')
        primary = exact(lambda: session.finish(allowed_empty_directories=()), RuntimeError)
        check('no summary on failed ' + failure, session._summary is None)
        caught = exact(lambda: session.close_after_failure(primary), RuntimeError)
        check('transaction primary identity ' + failure, caught is primary)
        expected = ['enter', 'index', 'read', 'verify', 'close']
        check('no repeated close or later IO ' + failure, backend.calls == expected)
    def variant_function(module, name, before, after):
        source_path = Path(module.__file__)
        relative = str(source_path.relative_to(package_path))
        pin = manifest['files'][relative]
        verified = loader_module._safe_file(install, relative, pin['bytes'], pin['sha256'], 16 * 1024**2)
        check('verified witness source ' + pin['sha256'],
              len(verified) == pin['bytes'] and hashlib.sha256(verified).hexdigest() == pin['sha256'])
        source = verified.decode('utf-8', errors='strict')
        tree = ast.parse(source)
        if '.' in name:
            owner_name, function_name = name.split('.')
            owner = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == owner_name)
            node = next(n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == function_name)
            original = getattr(getattr(module, owner_name), function_name)
        else:
            function_name = name
            node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
            original = getattr(module, name)
        body_source = ast.get_source_segment(source, node)
        check('one exact sensitivity edit ' + name, body_source.count(before) == 1)
        changed = body_source.replace(before, after, 1)
        check('exact sensitivity inverse ' + name, changed.replace(after, before, 1) == body_source)
        code = compile(changed, module.__file__, 'exec', dont_inherit=True)
        functions = [v for v in code.co_consts if type(v) is types.CodeType and v.co_name == function_name]
        check('sensitivity code shape ' + name, len(functions) == 1 and functions[0].co_freevars == original.__code__.co_freevars)
        value = types.FunctionType(functions[0], module.__dict__, function_name, original.__defaults__, original.__closure__)
        value.__kwdefaults__ = original.__kwdefaults__
        return value
    loader_module = sys.modules[entry.__package__ + '.loader']
    relative = 'core/contracts.py'
    pin = manifest['files'][relative]
    bad_digest = '0' * 64
    exact(lambda: loader_module._safe_file(install, relative, pin['bytes'], bad_digest, 16 * 1024**2),
          loader_module._Invalid)
    unchecked = variant_function(loader_module, '_safe_file',
        '_need(hashlib.sha256(buffer).hexdigest() == digest)', '_need(True)')
    witness = unchecked(install, relative, pin['bytes'], bad_digest, 16 * 1024**2)
    check('same wrong pin exposed without digest guard', hashlib.sha256(witness).hexdigest() == pin['sha256'] != bad_digest)
    no_close = variant_function(transaction_module, '_ReferenceSession.finish',
                                'self._backend.close()', 'pass')
    backend = Backend('close')
    session = transaction_module._ReferenceSession(backend, 'directory')
    session.enter()
    ref = session.ref('data', 'data.txt', len(body))
    with session.stage((ref,)) as stage:
        stage.read('data')
    unsafe = no_close(session, allowed_empty_directories=())
    check('same close failure exposed without close guard', unsafe is not None and 'close' not in backend.calls)
    class Extra(Backend):
        def index(self):
            rows = super().index()
            return rows + (('unreferenced.txt', len(body), hashlib.sha256(body).hexdigest()),)
    def unreferenced(finish):
        backend = Extra()
        session = transaction_module._ReferenceSession(backend, 'directory')
        session.enter()
        ref = session.ref('data', 'data.txt', len(body))
        with session.stage((ref,)) as stage:
            stage.read('data')
        return finish(session, allowed_empty_directories=())
    exact(lambda: unreferenced(transaction_module._ReferenceSession.finish), contracts._Invalid)
    no_closure = variant_function(transaction_module, '_ReferenceSession.finish',
        'need(self._consumed == set(self._index))', 'need(True)')
    unsafe = unreferenced(no_closure)
    check('same extra file admitted without closure guard', unsafe.indexed_files == 2 and len(unsafe.references) == 1)
    full, execution = full_worker(entry, install, execution_bytes, execution_sha)
    whole = full.qualify(entry, install, output, execution['qualification'])
    return dict(kind='full_reader_consolidated_controls', complete=True, checks=checks,
                count=len(checks), package_sha256=runtime.package_sha256,
                interpreter=sys.version, optimized=sys.flags.optimize,
                authority_store_present=authority_present, authority_check_scope=authority_scope,
                whole_artifact=whole,
                whole_artifact_graph_tested=True, native_execution=False,
                independent_full_reader_checked=False, product_accepted=False,
                release_accepted=False)


if __name__ == '__main__':
    try:
        print(json.dumps(main(), sort_keys=True))
    except BaseException:
        traceback.print_exc()
        raise
