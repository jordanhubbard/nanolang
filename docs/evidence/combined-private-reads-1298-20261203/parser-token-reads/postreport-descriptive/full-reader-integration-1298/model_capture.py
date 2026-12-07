"""I retain one producer model per route before its temporary directory closes.

I am qualification code, never an artifact parser or installed authority. My
caller supplies only a reviewed, root-protected source installation. I run the
existing individual positive cases, not their main functions or old matrices.
The resulting files still need model projection and independent whole-graph
readback; capture by itself establishes no artifact acceptance.
"""
import contextlib
import ast
import copy
import hashlib
import importlib
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import types
from unittest.mock import patch

MIB = 1024 ** 2
MAX_FILES = 1024
MAX_FILE = 256 * MIB
MAX_ROUTE = 512 * MIB
ROUTES = (
    ('live', 'check_native_live_control', 'live_fixture_control', ()),
    ('wrong-parent', 'check_native_identity_controls', 'identity_fixture_control', ('wrong-parent',)),
    ('nonfatal', 'check_native_identity_controls', 'identity_fixture_control', ('nonfatal',)),
    ('alarm', 'check_native_alarm_control', 'alarm_fixture_control', ()),
    ('forced', 'check_native_forced_control', 'forced_fixture_control', ()),
    ('held-writer', 'check_native_held_writer', 'held_writer_control', ()),
    ('product', 'check_product_controller', 'capture_product', ()),
)


def need(value, message):
    if not value:
        raise RuntimeError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def encoded(value):
    return (json.dumps(value, ensure_ascii=True, allow_nan=False, indent=2) + '\n').encode()


def admit(parent, output):
    volume = Path('/vol1')
    need(volume.is_mount() and parent == parent.resolve(strict=True) and
         (parent == output or output in parent.parents) and
         parent.stat().st_dev == volume.stat().st_dev and
         os.statvfs(volume).f_favail > 1000 and os.statvfs(parent).f_favail > 1000,
         'I require my mounted model output parent and free inode floor.')


def write(path, raw, output):
    need(type(raw) is bytes, 'I write only a detached byte snapshot.')
    admit(path.parent, output)
    # I never overwrite an earlier failed capture or follow a preexisting link.
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW |
                 os.O_CLOEXEC, 0o600)
    try:
        with os.fdopen(fd, 'wb', closefd=False) as stream:
            need(stream.write(raw) == len(raw), 'I require a complete model snapshot write.')
    finally:
        os.close(fd)


def mkdir(path, output):
    admit(path.parent, output)
    path.mkdir(mode=0o700)


def audit_models(output):
    """I deny real child launch and signaling before evaluating model sources."""
    output = Path(output)
    admit(output, output)
    def audit(event, args):
        if (event.startswith(('subprocess.', 'os.spawn', 'os.posix_spawn', 'os.exec', 'ctypes.')) or
                event in ('os.system', 'os.fork', 'os.forkpty', 'pty.spawn',
                          '_posixsubprocess.fork_exec', 'os.kill', 'os.killpg',
                          'signal.pthread_kill', 'signal.pidfd_send_signal',
                          'socket.__new__', 'socket.connect', 'socket.bind')):
            raise RuntimeError('I refuse native launch, signaling and networking in producer models.')
        if event not in ('open', 'os.mkdir'):
            return
        # fdopen attaches a Python stream to an already owned pipe or file; it
        # creates no filesystem object. os.open's earlier path allocation event
        # is still checked. I do not treat this audit hook as a syscall sandbox.
        if event == 'open' and type(args[0]) is int:
            return
        try:
            name = os.fsdecode(os.fspath(args[0]))
        except (TypeError, ValueError, UnicodeError):
            raise RuntimeError('I refuse an unnormalizable model allocation path.') from None
        if event == 'os.mkdir':
            admit(Path(name).parent, output)
        else:
            mode, flags = args[1:3]
            if ((type(flags) is int and flags & (os.O_CREAT | os.O_TRUNC)) or
                    (type(mode) is str and any(char in mode for char in 'wax'))):
                admit(Path(name).parent, output)
    sys.addaudithook(audit)
    temporary = output / 'tmp'
    mkdir(temporary, output)
    tempfile.tempdir = str(temporary)


def capture_files(root, destination, output):
    """I copy bounded regular files while the model still owns its source root."""
    need(root == root.resolve(strict=True) and root.stat().st_dev == output.stat().st_dev,
         'I require a canonical model root on my output device.')
    rows = []
    total = 0
    mark_fields = ('st_dev', 'st_ino', 'st_mode', 'st_uid', 'st_gid', 'st_nlink',
                   'st_size', 'st_mtime_ns', 'st_ctime_ns')
    def mark(metadata):
        return tuple(getattr(metadata, name) for name in mark_fields)
    def descend(directory, target):
        nonlocal total
        with os.scandir(directory) as entries:
            names = sorted(entry.name for entry in entries)
        for name in names:
            need(name not in ('', '.', '..') and '/' not in name,
                 'I require a local model capture name.')
            source = directory / name
            metadata = source.lstat()
            if stat.S_ISDIR(metadata.st_mode):
                mkdir(target / name, output)
                descend(source, target / name)
                continue
            need(stat.S_ISREG(metadata.st_mode) and metadata.st_nlink == 1 and
                 0 <= metadata.st_size <= MAX_FILE and len(rows) < MAX_FILES and
                 total + metadata.st_size <= MAX_ROUTE,
                 'I refuse an unbounded or linked model capture file.')
            fd = os.open(source, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
            try:
                before = os.fstat(fd)
                need(mark(before) == mark(metadata), 'I refuse a changed model source identity.')
                raw = bytearray(before.st_size)
                position = 0
                while position < len(raw):
                    chunk = os.read(fd, min(65536, len(raw) - position))
                    need(bool(chunk), 'I refuse a shortened model source.')
                    raw[position:position + len(chunk)] = chunk
                    position += len(chunk)
                need(os.read(fd, 1) == b'' and mark(os.fstat(fd)) == mark(before) and
                     mark(source.lstat()) == mark(before),
                     'I refuse a changed model source snapshot.')
            finally:
                os.close(fd)
            body = bytes(raw)
            write(target / name, body, output)
            rows.append(dict(path=source.relative_to(root).as_posix(), bytes=len(body),
                             sha256=digest(body)))
            total += len(body)
    descend(root, destination)
    return dict(files=sorted(rows, key=lambda row: row['path']), bytes=total)


def model_loader(loader_module, install, manifest):
    """I reuse the verified snapshot loader with a separate model-only namespace."""
    need(type(manifest) is dict and manifest['kind'] == 'full_reader_producer_model_sources_v1',
         'I require my frozen model source map.')
    names = manifest['modules']
    files = manifest['files']
    def pin(relative):
        record = files[relative]
        return loader_module._Pin(relative, record['bytes'], record['sha256'])
    # The bootstrap already verifies every file in each interpreter tree.
    # Model-only standard imports are literal and recorded in this frozen map.
    standard = {}
    for name in manifest['imports']:
        need(name.split('.')[0] in sys.stdlib_module_names,
             'I refuse an ambient non-standard model import.')
        standard[name] = importlib.import_module(name)
        if '.' in name:
            standard[name.split('.')[0]] = sys.modules[name.split('.')[0]]
    os_model = types.ModuleType('os')
    os_model.__dict__.update(vars(os))
    os_model.getpid = lambda: 100
    class ModelLoader(loader_module._PinnedLoader):
        def _import(self, name, globals=None, locals=None, fromlist=(), level=0):
            if name == 'os' and level == 0:
                return os_model
            return super()._import(name, globals, locals, fromlist, level)
    instance = ModelLoader(str(install), 'parsers',
        {name: pin(relative) for name, relative in names.items()},
        {(alias, relative): target for alias, relative, target in manifest['aliases']},
        {name: pin(relative) for name, relative in manifest['data'].items()}, standard, {})
    instance._prefix = '_nanoreader_qualification_producer'
    need(not any(name.startswith(instance._prefix + '.') for name in sys.modules),
         'I require a fresh producer model namespace.')
    return instance


def owner_queue_type(original):
    class Queue(original):
        def __init__(self):
            super().__init__()
            self.closed = False
            self.close_calls = 0

        def close(self):
            self.close_calls += 1
            self.closed = True
    return Queue


@contextlib.contextmanager
def owner_model(original, owner, state, *args, **kwargs):
    active = None
    primary = None
    try:
        with original(*args, **kwargs) as active:
            need(state['active'] is None, 'I require one active model owner.')
            active.clock.value = state['clock']
            state['active'] = active
            try:
                yield active
            finally:
                state['clock'] = active.clock.value + 10 ** 9
                state['active'] = None
    except BaseException as error:
        primary = error
        raise
    finally:
        if active is not None:
            try:
                # The old fake used an integer close counter as .closed. The
                # real queue API exposes a bool; I keep both observations.
                notices = sum(row.get('exit_notice') is not None and
                              row['exit_notice'].queue is active.queue
                              for row in active.pump.children.values())
                need(type(active.queue.closed) is bool and
                     active.queue.close_calls == notices and
                     active.queue.closed is (notices > 0),
                     'I require exact modeled queue close calls and boolean state.')
                owner.verify_owner_boundary()
            except BaseException as error:
                state['boundary_errors'].append(dict(type=type(error).__name__, error=str(error)))
                if primary is None:
                    raise
                primary.add_note('I also failed my modeled owner boundary: ' + repr(error))


def owner_probe(loader_module, install, manifest, output):
    """I reproduce registry exhaustion and check actual guarded acknowledgment."""
    output = Path(output)
    admit(output, output)
    audit_models(output)
    loader = model_loader(loader_module, install, manifest)
    watched = loader._load('check_watched_pump')
    owner = loader._load('controller_owner')
    original = watched.model
    checks = []
    def check(name, condition):
        need(condition, name)
        checks.append(name)
    for number in range(2):
        with original(pump_type=owner.OwnedPump):
            pass
        check('closed owner remains registered ' + str(number + 1),
              len(owner._STAGE_OWNERS) == number + 1 and
              all(pump._owner_closed for pump in owner._STAGE_OWNERS))
    try:
        with original(pump_type=owner.OwnedPump):
            raise RuntimeError('I unexpectedly entered my third unacknowledged owner.')
    except RuntimeError as error:
        check('exact original third-owner failure', str(error) ==
              'I refuse my standalone owner boundary: too many unacknowledged owners.')
    else:
        raise RuntimeError('I require the reproduced owner registry failure.')
    owner.verify_owner_boundary()
    check('real boundary verifier acknowledges both closed owners', owner._STAGE_OWNERS == [])
    with original(pump_type=owner.OwnedPump):
        try:
            owner.verify_owner_boundary()
        except RuntimeError as error:
            check('real boundary verifier refuses unclosed owner without clearing it',
                  str(error) == 'I refuse my standalone owner boundary: an unclosed owner.' and
                  len(owner._STAGE_OWNERS) == 1)
        else:
            raise RuntimeError('I require an unclosed owner refusal.')
    owner.verify_owner_boundary()
    state = dict(active=None, clock=99 * 10 ** 9, boundary_errors=[])
    with patch.object(watched, 'Queue', owner_queue_type(watched.Queue)):
        for number in range(3):
            with owner_model(original, owner, state, pump_type=owner.OwnedPump) as active:
                if number == 0:
                    row = watched.spawn(active)
                    process = row['process']
                    if process.stdin is not None and not process.stdin.closed:
                        process.stdin.close()
                    process.finish()
                    watched.emit(active, row)
                    active.pump.tick(0)
                    check('actual fake-process pipe capture finishes', active.pump.done('parent'))
            check('corrected model acknowledges stage ' + str(number + 1),
                  owner._STAGE_OWNERS == [] and not state['boundary_errors'])
    check('source owner capacity remains two', owner.MAX_STAGE_OWNERS == 2)
    result = dict(kind='focused_model_owner_boundary_repair', complete=True,
        count=len(checks), checks=checks, full_suite_run=False, native_execution=False,
        independent_full_reader_checked=False, release_accepted=False)
    write(output / 'owner-probe.json', encoded(result), output)
    return result


def retention_controls(loader, state, images, output):
    """I check the changed policy APIs and both actual producer call sites."""
    policy = loader._load('sampler_policy')
    results = []
    def check(name, value):
        need(value, name)
        results.append(name)
    def refusal(name, action, reason):
        try:
            action()
        except policy.PolicyRefusal as error:
            check(name, error.reason == reason)
        else:
            raise RuntimeError('I require my retained policy refusal: ' + name)
    for route, label, capture_name, verify_name in (
            ('product', 'sample', 'capture', 'verify_unchanged'),
            ('held-writer', 'held-parent', 'capture_held', 'verify_unchanged_held')):
        value = json.loads((output / route / 'returned.json').read_bytes())
        capsule = value['sampler_row_policy'] if route == 'product' else value['data']['row_policy']
        row = {key: capsule[key] for key in policy.FIELDS[1:]}
        capture_api, verify_api = getattr(policy, capture_name), getattr(policy, verify_name)
        detached = capture_api(row)
        check('primitive detached copy ' + route, detached == capsule and detached is not capsule and detached is not row)
        verify_api(detached, row)
        other = dict(row, label='held-parent' if label == 'sample' else 'sample')
        refusal('cross label capture ' + route, lambda: capture_api(other), 'label')
        refusal('cross label verify ' + route, lambda: verify_api(capsule, other), 'label')
        refusal('exact PID type ' + route, lambda: capture_api(dict(row, pid=True)), 'pid')
        refusal('exact schema type ' + route,
                lambda: verify_api(dict(capsule, schema=True), row), 'schema_version')
        refusal('closed capsule keys ' + route,
                lambda: verify_api(dict(capsule, extra=False), row), 'capsule_schema')
        for flag in policy.FLAGS:
            changed = dict(row, **{flag: not row[flag]})
            refusal('changed ' + route + ' ' + flag,
                    lambda: verify_api(capsule, changed), 'changed_cached_policy')
            check('source capsule stays detached ' + route + ' ' + flag, capsule == detached)
            row[flag] = not row[flag]
            try:
                check('actual row mutation leaves copied capsule unchanged ' + route + ' ' + flag,
                      detached[flag] is not row[flag])
            finally:
                row[flag] = not row[flag]
            malformed = dict(row, **{flag: int(row[flag])})
            refusal('exact flag type ' + route + ' ' + flag,
                    lambda: capture_api(malformed), 'flag_types')
    # I compile one private equality-disabled witness from the same verified
    # policy bytes. It is never shipped or installed as a production module.
    raw = loader._read(loader._pins['sampler_policy'], 16 * MIB)
    tree = ast.parse(raw)
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == '_unchanged')
    needle = ast.parse("_need(capsule == current, 'changed_cached_policy')").body[0]
    matches = [node for node in function.body if ast.dump(node, include_attributes=False) == ast.dump(needle, include_attributes=False)]
    check('one exact unchanged-policy witness site', len(matches) == 1)
    function.body.remove(matches[0])
    scope = dict(vars(policy))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])),
                 '<reviewed-retained-policy-sensitivity>', 'exec', dont_inherit=True), scope)
    folder = output / 'retention-cases'
    mkdir(folder, output)
    for route, helper_name, target_name, capture_name, verify_name in (
            ('product', 'check_product_controller', 'capture_product', 'capture', 'verify_unchanged'),
            ('held-writer', 'check_native_held_writer', 'held_writer_control', 'capture_held', 'verify_unchanged_held')):
        helper = loader._load(helper_name)
        producer = helper.d if route == 'product' else helper.n
        state['image'] = images['nanoc_c' if route == 'product' else 'owned_held_writer']
        target = getattr(producer, target_name)
        for point, injected in ((capture_name, KeyboardInterrupt('model snapshot interrupt')),
                                (capture_name, SystemExit(23)),
                                (verify_name, KeyboardInterrupt('model final policy interrupt')),
                                (verify_name, SystemExit(29)), ('mutation', None), ('witness', None)):
            name = route + '-' + point + '-' + (type(injected).__name__ if injected is not None else 'row')
            destination = folder / name
            mkdir(destination, output)
            files = destination / 'files'
            mkdir(files, output)
            observed = dict(calls=0, policy_calls=0, returned=False)
            caught = []
            def observe(*args, **kwargs):
                observed['calls'] += 1
                try:
                    value = target(*args, **kwargs)
                    observed['returned'] = True
                    return value
                except BaseException as error:
                    caught.append(error)
                    observed['error_type'] = type(error).__name__
                    raise
                finally:
                    active = state['active']
                    primary = caught[-1] if caught else None
                    try:
                        observed['closed'] = active.pump._owner_closed
                        observed['snapshot'] = capture_files(Path(active.root), files, output)
                        write(destination / 'case.json', encoded(observed), output)
                    except BaseException as snapshot_error:
                        if primary is None:
                            raise
                        primary.add_note('I failed to retain policy control files: ' + repr(snapshot_error))
            def interrupt(*args, **kwargs):
                observed['policy_calls'] += 1
                raise injected
            finish_module = producer if route == 'product' else producer.product
            original_finish = finish_module.finish_owned
            def mutate(pump, *args, **kwargs):
                value = original_finish(pump, *args, **kwargs)
                label = 'sample' if route == 'product' else 'held-parent'
                row = pump.children[label]
                row['reap_after_finalizers'] = not row['reap_after_finalizers']
                observed['policy_calls'] += 1
                return value
            with contextlib.ExitStack() as hooks:
                hooks.enter_context(patch.object(producer, target_name, observe))
                if injected is not None:
                    hooks.enter_context(patch.object(policy, point, interrupt))
                else:
                    hooks.enter_context(patch.object(finish_module, 'finish_owned', mutate))
                    if point == 'witness':
                        hooks.enter_context(patch.object(policy, '_unchanged', scope['_unchanged']))
                result = None
                try:
                    result = helper.run_case()
                except BaseException as error:
                    if injected is not None:
                        check('original caller interrupt identity ' + name, error is injected)
                    elif point == 'mutation':
                        check('held caller mutation refusal ' + name, type(error) is policy.PolicyRefusal)
                    else:
                        raise
            check('one closed producer caller ' + name,
                  observed['calls'] == 1 and observed['closed'] is True and observed['policy_calls'] == 1)
            check('real modeled boundary passes ' + name, not state['boundary_errors'])
            if injected is not None:
                check('actual policy interrupt reached caller ' + name,
                      len(caught) == 1 and caught[0] is injected and not observed['returned'])
            elif point == 'mutation':
                check('private row mutation prevents result ' + name,
                      len(caught) == 1 and not observed['returned'])
                if route == 'product':
                    check('product mutation retains failed packet ' + name,
                          result['error'] is caught[0] and result['packet']['classification'] == 'observation_refused')
            else:
                check('same mutated row accepted without unchanged guard ' + name,
                      not caught and observed['returned'])
                if route == 'product':
                    check('witness is a real returned product packet', result['error'] is None)
    write(output / 'retention-controls.json', encoded(dict(checks=results, count=len(results),
        native_execution=False, changed_producer_callers_checked=True,
        independent_reader_checked=False, release_accepted=False)), output)
    return len(results)


def capture(loader_module, install, manifest, output, *, image_bytes, audit_output):
    """I retain seven actual positive calls and their unchanged private capsules.

    I install my deny-native audit hook before loading any producer source. All
    source bytes come from the protected model map. image_bytes contains the
    pinned preparation fixture images, never code to execute. I preserve source
    paths and records here; the assembler explicitly identifies any projection.
    """
    output = Path(output)
    admit(output, output)
    need(set(image_bytes) == {'owned_fixture', 'owned_held_writer', 'nanoc_c'} and
         all(type(raw) is bytes and 0 < len(raw) <= MAX_FILE for raw in image_bytes.values()),
         'I require all three pinned model image byte sets.')
    audit_output = Path(audit_output)
    need(audit_output in output.parents, 'I require my capture inside the worker audit root.')
    audit_models(audit_output)
    loader = model_loader(loader_module, install, manifest)
    watched = loader._load('check_watched_pump')
    mach = loader._load('check_macho_image')
    reports = loader._load('check_sample_report')
    parser = loader._load('macho_image')
    original_model = watched.model
    original_report = reports.report
    state = dict(active=None, clock=99 * 10 ** 9, image=None, boundary_errors=[])
    receipts = []

    @contextlib.contextmanager
    def owned_model(*args, **kwargs):
        with owner_model(original_model, loader._load('controller_owner'), state, *args, **kwargs) as active:
            yield active

    def report(*args, **kwargs):
        # I generate reports for the actual retained image, before the producer
        # parses them. I do not patch the independent parser's acceptance test.
        raw = original_report(*args, **kwargs)
        metadata = parser.image_metadata(state['image'])
        old_uuid = b'01020304-0506-0708-090A-0B0C0D0E0F10'
        raw = raw.replace(old_uuid, metadata['uuid'].encode('ascii'))
        load = 0x102810000
        end = metadata['text_file_backed_vm_range'][1] - metadata['preferred_load_address'] + load - 1
        need(end >= load + 0x40, 'I require room for my four modeled report frames.')
        raw = raw.replace(b'0x102811fff', ('0x%x' % end).encode('ascii'))
        return raw

    with patch.object(watched, 'Queue', owner_queue_type(watched.Queue)), \
         patch.object(watched, 'model', owned_model), patch.object(mach, 'fixture', lambda: state['image']), \
         patch.object(reports, 'report', report):
        for route, helper_name, target_name, arguments in ROUTES:
            helper = loader._load(helper_name)
            producer = helper.d if route == 'product' else helper.n
            target = getattr(producer, target_name)
            state['image'] = image_bytes['nanoc_c' if route == 'product' else
                                         'owned_held_writer' if route == 'held-writer' else 'owned_fixture']
            directory = output / route
            mkdir(directory, output)
            copied = directory / 'files'
            mkdir(copied, output)
            invocation = dict(route=route, target=target_name, calls=0, returned=False,
                              effective_uid=os.geteuid(), native_execution=False,
                              artifact_acceptance=False)

            def invoke(*args, **kwargs):
                invocation['calls'] += 1
                need(invocation['calls'] == 1 and state['active'] is not None,
                     'I require exactly one positive producer call per route.')
                active = state['active']
                root = Path(active.root)
                invocation['physical_root'] = str(root)
                if route == 'product':
                    invocation['source_root'] = str(kwargs['root'])
                    invocation['output_root'] = str(kwargs['output'])
                    invocation['query_path'] = str(kwargs['query_executable'])
                    invocation['sample_tool'] = str(producer.SAMPLE_TOOL)
                else:
                    invocation['source_root'] = str(args[0]['source'].root)
                    invocation['output_root'] = str(args[1])
                    invocation['query_path'] = args[0]['helpers']['query_identity']['path']
                primary = None
                value = None
                try:
                    value = target(*args, **kwargs)
                    invocation['returned'] = True
                    return value
                except BaseException as error:
                    primary = error
                    invocation['failure_type'] = type(error).__name__
                    invocation['failure'] = str(error)
                    raise
                finally:
                    try:
                        invocation['owner_closed'] = active.pump._owner_closed
                        invocation['final_clock_ns'] = active.clock.value
                        invocation['snapshot'] = capture_files(root, copied, output)
                        if value is not None:
                            write(directory / 'returned.json', encoded(value), output)
                        write(directory / 'capture.json', encoded(invocation), output)
                    except BaseException as snapshot_error:
                        # I preserve the original producer error, including
                        # cancellation, instead of replacing it with copy failure.
                        if primary is None:
                            raise
                        primary.add_note('I also failed to retain my model snapshot: ' + repr(snapshot_error))

            with patch.object(producer, target_name, invoke):
                result = helper.run_case(*arguments)
            need(invocation['calls'] == 1 and invocation['returned'] and invocation['owner_closed'],
                 'I require one returned positive with finalized modeled ownership.')
            need(not state['boundary_errors'], 'I require every modeled owner boundary to pass.')
            if route == 'product':
                need(result['error'] is None and result['packet'] == result['packet_disk'],
                     'I require the actual positive product packet and its disk publication.')
            receipts.append(invocation)
        retention_count = retention_controls(loader, state, image_bytes, output)
    write(output / 'captures.json', encoded(dict(kind='full_reader_producer_model_captures_v1',
        routes=receipts, retention_controls=retention_count,
        native_execution=False, independent_reader_checked=False,
        source_host_authenticated=False, release_accepted=False)), output)
    return tuple(receipts)
