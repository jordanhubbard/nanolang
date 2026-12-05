"""I exercise Tree descriptors over synthetic data, never producer or native code."""
import contextlib
import dataclasses
import errno
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import stat
import sys
import tempfile
import types
from unittest.mock import patch

B = Path(__file__).resolve().parent
PIN_SHA = '60bfe56109e4528d7c7082ddc0ddc94364bbf3892d2bb22e35dfc0ac163128c1'
CAP = 320 * 1024**2
RESERVE = 8192
INODES = 1001
checks, faults, summaries, mutation_clocks = [], [], [], []


class SetupRefusal(RuntimeError):
    def __init__(self, reason):
        self.reason = reason
        super().__init__('I refuse my FD harness setup: ' + reason)


def need(ok, name):
    if not ok:
        raise SetupRefusal(name)


def check(name, ok):
    if not ok:
        raise RuntimeError('I fail my current Tree FD control: ' + name)
    checks.append(dict(name=name, passed=True))


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def parts(path):
    need(type(path) is str and path.isascii() and 0 < len(path) <= 4096, 'relative path')
    result = path.split('/')
    need(len(result) <= 24 and all(0 < len(p) <= 200 and p not in ('.', '..') and
         re.fullmatch(r'[A-Za-z0-9_.-]+', p) for p in result), 'relative components')
    return result


def census():
    result = []
    # listdir closes its transient directory FD before the returned list is used.
    for name in os.listdir('/proc/self/fd'):
        try:
            result.append((int(name), os.readlink('/proc/self/fd/' + name)))
        except FileNotFoundError:
            pass
    return tuple(sorted(result))


def nofollow_directory(path):
    need(type(path) is str and path.startswith('/') and path != '/' and
         all(p and p not in ('.', '..') for p in path[1:].split('/')), 'absolute root')
    fd = os.open('/', os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        for component in path[1:].split('/'):
            child = os.open(component, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=fd)
            try:
                previous, fd = fd, child
                os.close(previous)
            except BaseException:
                raise
        return fd
    except BaseException:
        os.close(fd)
        raise


def fixture_bytes(root, path, row):
    chain = parts(path)
    parent = nofollow_directory(root)
    try:
        for name in chain[:-1]:
            child = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=parent)
            try:
                previous, parent = parent, child
                os.close(previous)
            except BaseException:
                raise
        fd = os.open(chain[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK, dir_fd=parent)
        try:
            before = os.fstat(fd)
            need(stat.S_ISREG(before.st_mode), 'fixture-regular-file')
            need(before.st_uid == os.geteuid(), 'fixture-owner')
            need(before.st_nlink == 1, 'fixture-links')
            need(before.st_size == row['bytes'] <= CAP, 'fixture-size')
            chunks, size = [], 0
            while size < before.st_size:
                raw = os.read(fd, min(65536, before.st_size - size))
                need(bool(raw), 'fixture short read')
                chunks.append(raw)
                size += len(raw)
            need(os.read(fd, 1) == b'', 'fixture growth')
            after = os.fstat(fd)
            fields = ('st_dev', 'st_ino', 'st_size', 'st_nlink', 'st_uid', 'st_mode', 'st_mtime_ns', 'st_ctime_ns')
            need(all(getattr(before, n) == getattr(after, n) for n in fields), 'fixture mutation')
            raw = b''.join(chunks)
            need(sha(raw) == row['sha256'], 'fixture digest')
            return raw
        finally:
            os.close(fd)
    finally:
        os.close(parent)


def shape(data, *, full):
    need(type(data) is dict and 0 < len(data) <= 190, 'file count')
    directories = {''}
    folded = set()
    for path, raw in data.items():
        chain = parts(path)
        need(type(raw) is bytes and len(raw) <= CAP, 'file bytes')
        need(path.lower() not in folded, 'case collision')
        folded.add(path.lower())
        directories.update('/'.join(chain[:n]) for n in range(1, len(chain)))
    need(not (folded & {d.lower() for d in directories}) and len(directories) <= 40, 'directory shape')
    need(len({d.lower() for d in directories}) == len(directories), 'directory case collision')
    total = sum(map(len, data.values()))
    raw_cap(total)
    if full:
        need((len(data), len(directories)) == (190, 40), 'exact successor shape')
    return directories, total


def raw_cap(total):
    need(type(total) is int and 0 <= total <= CAP, 'raw cap')


def budget(data, *, full, unit):
    need(type(unit) is int and 0 < unit <= 1024**2, 'allocation unit')
    directories, total = shape(data, full=full)
    allocated = sum(((len(raw) + unit - 1) // unit) * unit for raw in data.values())
    return dict(files=len(data), directories=len(directories), raw_bytes=total,
                file_allocation_bytes=allocated, unit=unit,
                required_bytes=allocated + len(directories) * unit + RESERVE,
                required_inodes=len(data) + len(directories) + INODES)


def capacity(spec, available_bytes, available_inodes):
    need(available_bytes >= spec['required_bytes'], 'capacity-bytes')
    need(available_inodes >= spec['required_inodes'], 'capacity-inodes')


def allocation(data, *, full):
    need(os.statvfs(B).f_favail > 1000, 'evidence-inodes')
    volume = os.statvfs('/dev/shm')
    spec = budget(data, full=full, unit=max(os.sysconf('SC_PAGE_SIZE'), volume.f_frsize))
    capacity(spec, volume.f_bavail * volume.f_frsize, volume.f_favail)
    return tempfile.TemporaryDirectory(prefix='nanolang-current-tree-fd-', dir='/dev/shm'), spec


def make_files(root, data):
    directories, _ = shape(data, full=False)
    root_fd = nofollow_directory(root)
    try:
        status = os.fstat(root_fd)
        need(stat.S_IMODE(status.st_mode) == 0o700 and status.st_uid == os.geteuid(), 'scratch root mode')
        for directory in sorted(directories - {''}, key=lambda d: (d.count('/'), d)):
            parent, _, leaf = directory.rpartition('/')
            parent_fd = nofollow_directory(root + ('/' + parent if parent else ''))
            try:
                os.mkdir(leaf, mode=0o700, dir_fd=parent_fd)
                fd = os.open(leaf, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=parent_fd)
                try:
                    s = os.fstat(fd)
                    need(stat.S_IMODE(s.st_mode) == 0o700 and s.st_uid == os.geteuid(), 'scratch directory mode')
                finally:
                    os.close(fd)
            finally:
                os.close(parent_fd)
        for path, raw in sorted(data.items()):
            parent, _, leaf = path.rpartition('/')
            parent_fd = nofollow_directory(root + ('/' + parent if parent else ''))
            try:
                fd = os.open(leaf, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600, dir_fd=parent_fd)
                try:
                    view = memoryview(raw)
                    while view:
                        count = os.write(fd, view)
                        need(0 < count <= len(view), 'scratch short write')
                        view = view[count:]
                    s = os.fstat(fd)
                    need(stat.S_ISREG(s.st_mode) and stat.S_IMODE(s.st_mode) == 0o600 and
                         s.st_uid == os.geteuid() and s.st_nlink == 1 and s.st_size == len(raw), 'scratch file mode/size')
                finally:
                    os.close(fd)
            finally:
                os.close(parent_fd)
    finally:
        os.close(root_fd)


@contextlib.contextmanager
def scratch(data, *, full=False):
    initial = census()
    temporary, spec = allocation(data, full=full)
    root = temporary.name
    try:
        try:
            make_files(root, data)
        except OSError as error:
            if error.errno in (errno.ENOSPC, errno.EDQUOT):
                raise SetupRefusal('storage-write') from None
            raise
        yield root, spec
    finally:
        temporary.cleanup()
        check('scratch directory removed', not os.path.lexists(root))
        check('scratch descriptor census restored', census() == initial)


# Every trusted byte is sealed before any repository module executes.
need(sys.flags.isolated == 1 and sys.flags.no_site == 1 and sys.dont_write_bytecode, 'isolated no-site no-bytecode Python')
need(os.statvfs(B).f_favail > 1000, 'initial evidence inodes')
need(os.path.ismount('/home/jkh/.local/share/fleet-migration/puck-volume'), 'fixture-volume-mountpoint')
pin_raw = (B / 'current-tree-fd-source-pins.json').read_bytes()
need(sha(pin_raw) == PIN_SHA, 'pin manifest')
pins = json.loads(pin_raw)
sealed = {}
for name, row in pins['files'].items():
    raw = (B / name).read_bytes()
    need(len(raw) == row['bytes'] and sha(raw) == row['sha256'], 'trusted source pin')
    sealed[name] = raw
meta = json.loads(sealed['reader-preparation-model.json'])
variant = json.loads(sealed['reader-preparation-provenance.json'])['variant_312']
need([meta['root'], variant['root']] == pins['fixture_roots'], 'literal fixture roots')
read_map = {str(B / name): raw for name, raw in sealed.items()}
before_fixture_fds = census()
for fixture in (meta, variant):
    need(len(fixture['files']) == 142, 'fixture count')
    for path, row in fixture['files'].items():
        absolute = fixture['root'] + '/' + path
        need(absolute not in read_map, 'fixture read-map collision')
        try:
            read_map[absolute] = fixture_bytes(fixture['root'], path, row)
        except OSError:
            raise SetupRefusal('fixture-open-or-read') from None
check('original fixture read descriptors closed', census() == before_fixture_fds)
check('exact sealed source/data and fixture read-map counts', len(sealed) == 29 and len(read_map) == 29 + 284)


def sealed_read(path):
    absolute = os.path.abspath(os.fspath(path))
    need(absolute == os.fspath(path) and absolute in read_map, 'unmapped trusted read')
    return read_map[absolute]


class SealedLoader:
    def __init__(self, name, filename):
        self.name, self.filename = name, filename

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        module.__file__ = str(B / self.filename)
        exec(compile(sealed[self.filename], module.__file__, 'exec'), module.__dict__)


def sealed_spec(name, path, *args, **kwargs):
    path = os.path.abspath(os.fspath(path))
    filename = Path(path).name
    need(path == str(B / filename) and filename in sealed and filename.endswith('.py') and not args and not kwargs,
         'unmapped trusted import')
    return importlib.util.spec_from_loader(name, SealedLoader(name, filename))


MODULES = ('reader_git_tree', 'reader_source', 'reader_roots', 'reader_admission', 'helper_build_argv',
           'helper_capture_policy', 'reader_inputs', 'reader_provider', 'helper_dependencies',
           'reader_dependency_resolution', 'reader_helper_resolutions', 'helper_command_deadline',
           'reader_helper_capture', 'macho_image', 'reader_helper_commands', 'reader_preparation',
           'helper_caller_model', 'reader_tree')
original_spec, original_read = importlib.util.spec_from_file_location, Path.read_bytes
with patch.object(Path, 'read_bytes', sealed_read), patch.object(importlib.util, 'spec_from_file_location', sealed_spec):
    for name in MODULES:
        spec = sealed_spec(name, str(B / (name + '.py')))
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    model_ns = dict(__file__=str(B / 'command-producer-capture-model.py.txt'))
    exec(compile(sealed['command-producer-capture-model.py.txt'], model_ns['__file__'], 'exec'), model_ns)
    m, t, models = (sys.modules[n] for n in ('reader_preparation', 'reader_tree', 'helper_caller_model'))
    packets = [models.Packet(meta, m.helper_commands, model_ns['model'], check),
               models.Packet(variant, m.helper_commands, model_ns['model'], check, held_different=True)]
    for packet in packets:
        packet.arguments()
check('trusted loader adapters restored', Path.read_bytes is original_read and importlib.util.spec_from_file_location is original_spec)
ORIGINAL_CLOSE, ORIGINAL_ENTER = os.close, t.Tree.__enter__
ORIGINAL_WRITE, ORIGINAL_STATVFS, ORIGINAL_TEMPORARY = os.write, os.statvfs, tempfile.TemporaryDirectory


def clean(owner):
    return owner._closed and owner._root_fd is None and not owner._fds and not owner._iterators


def adapters_restored():
    return (os.close is ORIGINAL_CLOSE and t.Tree.__enter__ is ORIGINAL_ENTER and os.write is ORIGINAL_WRITE and
            os.statvfs is ORIGINAL_STATVFS and tempfile.TemporaryDirectory is ORIGINAL_TEMPORARY and
            Path.read_bytes is original_read and importlib.util.spec_from_file_location is original_spec)


def arguments(owner, phase):
    def read(path, limit):
        phase[0] = 'read:' + path
        return owner.read(path, limit)
    phase[0] = 'index'
    index = owner.index()
    prepared = read('documents/prepared.json', m.inputs.MAX_PREPARED)
    documents = tuple((name, read('fixed-preparation/inputs/' + name + '.json', limit))
                      for name, limit in zip(m.inputs.DOCS, m.inputs.DOC_LIMITS))
    source = (('tree', read('fixed-preparation/inputs/provider-source-tree.txt', m.source.git_tree.MAX_INPUT)),
              ('commit', sealed['reader-original-product.commit.txt']),
              ('catalog', sealed['reader-source-catalog.json']),
              ('bootstrap-policy', sealed['reader-source-provider-sources.json']),
              ('generated-index', read('fixed-preparation/inputs/generated-index.json', 63328)),
              ('restoration-policy', sealed['reader-admission-restore-policy.json']))
    provider = tuple((name, read('entry-inputs/' + path, limit)) for name, path, limit in
                     (('zip', 'provider.zip', m.provider.ZIP_BYTES), ('metadata', 'provider-metadata.json', 1024**2), ('job', 'provider-job.json', 1024**2)))
    admission = (('restore-intent', read('fixed-preparation/restore-intent.json', m.admission.MAX_JSON)),
                 ('original-resources', read('fixed-preparation/admission.json', m.admission.MAX_JSON)),
                 *((name, read('resources/' + name + '/admission.json', m.admission.MAX_JSON)) for name in m.admission.LABELS))
    resolutions = []
    for helper, stage in m.helper_resolutions.PAIRS:
        group = 'held-helper' if helper == 'owned_held_writer' else 'helpers'
        base = 'fixed-preparation/' + group + '/' + helper + ('.before' if stage == 'preprocess' else '.after')
        resolutions.append((helper + ':' + stage, read(base + '.d', sys.modules['helper_dependencies'].MAX_RAW),
                            read(base + '.resolution.json', sys.modules['reader_dependency_resolution'].MAX_JSON)))
    commands = []
    for key in m.helper_commands.policy.COMMAND_KEYS:
        base = 'fixed-preparation/' + key.replace(':', '/')
        label = key.split(':')[1].replace('_', '-')
        commands.append((key, read(base + '/command.json', 16 * 1024**2), read(base + '/manifest.json', 32 * 1024**2),
                         read(base + '/capture/' + label + '.stdout', 8 * 1024**2), read(base + '/capture/' + label + '.stderr', 8 * 1024**2)))
    resources = tuple((group, read('fixed-preparation/' + group + '/compiler-resource-resolution.json', 65536))
                      for group, _ in m.helper_commands.policy.GROUPS)
    images = tuple((helper, read('fixed-preparation/' + ('held-helper' if helper == 'owned_held_writer' else 'helpers') + '/' + helper, 64 * 1024**2))
                   for helper in m.inputs.HELPERS)
    return prepared, documents, index, source, provider, admission, tuple(resolutions), tuple(commands), resources, images


def rewrite(root, path, case):
    target = Path(root) / path
    before = target.stat()
    raw = target.read_bytes()
    target.write_bytes(bytes([raw[0] ^ 1]) + raw[1:] if raw else b'x')
    after = target.stat()
    need(after.st_ctime_ns > before.st_ctime_ns, 'inconclusive mutation timestamp')
    mutation_clocks.append(dict(case=case, path=path, before_ctime_ns=before.st_ctime_ns, after_ctime_ns=after.st_ctime_ns))


def run_composition(root, expected, label, *, projected=None, after_read=None, interruption=None):
    phase, published = ['enter'], []
    owner = t.Tree(root)
    before_fds = census()
    error = None
    try:
        with owner:
            args = arguments(owner, phase)
            if projected is not None:
                check('actual Tree index and all ten groups match original packet ' + label, args == projected)
            phase[0] = 'composition'
            staged = m.verify(*args)
            if interruption is not None:
                raise interruption
            if after_read is not None:
                rewrite(root, after_read, label)
            phase[0] = 'verify'
            owner.verify()
            phase[0] = 'close'
        phase[0] = 'publication'
        published.append(staged)
    except BaseException as caught:
        error = caught
    check('composition descriptors closed ' + label, clean(owner) and census() == before_fds)
    if expected is not None:
        check('full positive unmocked result ' + label + ' failure=' + (type(error).__name__ if error is not None else 'none') +
              ' phase=' + phase[0], error is None and published == [expected])
        return staged
    check('failed composition never published ' + label, error is not None and not published)
    return error, phase[0], owner


def record_fault(label, error, phase, expected_phase, owner, expected_type):
    check('fault type/phase ' + label, type(error) is expected_type and phase == expected_phase)
    baseline = 'small positive closed' if label.startswith('small/') else 'full positive unmocked result ' + label.split('/')[0] + ' failure=none phase=publication'
    check('fault has prior exact positive baseline ' + label, any(row['name'] == baseline and row['passed'] is True for row in checks))
    record = dict(case=label, positive_baseline=baseline, phase=phase, error_type=type(error).__name__, failed=owner._failed,
                  closed=owner._closed, root_fd_present=owner._root_fd is not None,
                  owned_fds=len(owner._fds), iterators=len(owner._iterators))
    check('fault closure ' + label, record['closed'] and not record['root_fd_present'] and not record['owned_fds'] and not record['iterators'])
    faults.append(record)


def admission_controls():
    data = {'packet': b'abcd'}
    unit = max(os.sysconf('SC_PAGE_SIZE'), 1)
    spec = budget(data, full=False, unit=unit)
    capacity(spec, spec['required_bytes'], spec['required_inodes'])
    check('exact allocation formula', spec['required_bytes'] == unit + unit + RESERVE and spec['required_inodes'] == 2 + INODES)
    check('zero length still consumes inode and directory reserve', budget({'empty': b''}, full=False, unit=4096)['required_bytes'] == 4096 + RESERVE)
    raw_cap(CAP)
    check('hard raw cap exact boundary', True)
    refused = False
    try:
        raw_cap(CAP + 1)
    except SetupRefusal:
        refused = True
    check('hard raw cap one over', refused)
    real_stat = os.statvfs
    created = []
    def forbidden(*args, **kwargs):
        created.append(True)
        raise RuntimeError('I must refuse before scratch creation.')
    for field in ('bytes', 'inodes', 'exact'):
        created.clear()
        def observed(path):
            if os.fspath(path) != '/dev/shm':
                return real_stat(path)
            return types.SimpleNamespace(f_frsize=1, f_bavail=spec['required_bytes'] - (field == 'bytes'),
                                         f_favail=spec['required_inodes'] - (field == 'inodes'))
        caught = None
        with patch.object(os, 'statvfs', observed), patch.object(tempfile, 'TemporaryDirectory', forbidden):
            try:
                allocation(data, full=False)
            except (SetupRefusal, RuntimeError) as error:
                caught = error
        if field == 'exact':
            check('exact admission reaches create sentinel', type(caught) is RuntimeError and created == [True])
        else:
            check('admission one less before mkdtemp ' + field, type(caught) is SetupRefusal and
                  caught.reason == 'capacity-' + field and not created)
        check('admission adapters restored ' + field, adapters_restored())
    for bad in ({'../escape': b''}, {'A/file': b'', 'a/other': b''}, {'A': b'', 'a/b': b''}, {'a': b'', 'a/b': b''}, {str(n): b'' for n in range(191)}):
        caught = None
        try:
            shape(bad, full=False)
        except SetupRefusal as error:
            caught = error
        check('prewrite shape refusal ' + str(len(checks)), caught is not None)


def small_controls():
    data = {'packet': b'original'}
    with scratch(data) as (root, _):
        with t.Tree(root) as owner:
            owner.index()
            check('small exact read positive', owner.read('packet', 8) == data['packet'])
            owner.verify()
        check('small positive closed', clean(owner))
    for mode in ('after-index', 'after-read', 'short-limit', 'close-error'):
        with scratch(data) as (root, _):
            initial = census()
            phase = 'enter'
            owner = t.Tree(root)
            error = None
            published = []
            saved_fd = []
            def entered(value):
                result = ORIGINAL_ENTER(value)
                saved_fd.append(value._root_fd)
                return result
            def close(fd):
                ORIGINAL_CLOSE(fd)
                if fd in saved_fd:
                    raise OSError('I inject a failure after the actual root close.')
            with contextlib.ExitStack() as stack:
                if mode == 'close-error':
                    stack.enter_context(patch.object(t.Tree, '__enter__', entered))
                    stack.enter_context(patch.object(os, 'close', close))
                try:
                    with owner:
                        phase = 'index'
                        owner.index()
                        if mode == 'after-index':
                            rewrite(root, 'packet', 'small/' + mode)
                        phase = 'read:packet'
                        owner.read('packet', 7 if mode == 'short-limit' else 8)
                        if mode == 'after-read':
                            rewrite(root, 'packet', 'small/' + mode)
                        phase = 'verify'
                        owner.verify()
                        phase = 'close'
                    published.append(True)
                except t.TreeRefusal as caught:
                    error = caught
            check('small refusal prevents publication ' + mode, not published)
            check('small patches/census restored ' + mode, adapters_restored() and census() == initial)
            record_fault('small/' + mode, error, phase, 'verify' if mode == 'after-read' else 'close' if mode == 'close-error' else 'read:packet', owner, t.TreeRefusal)
            if mode in ('after-index', 'after-read'):
                refused = False
                try:
                    owner.read('packet', 8)
                except t.TreeRefusal:
                    refused = True
                check('Tree failure remains latched ' + mode, refused and owner._failed)
    for code in (errno.ENOSPC, errno.EDQUOT):
        caught = None
        def failed_write(*args):
            raise OSError(code, 'I inject a setup storage failure.')
        try:
            with patch.object(os, 'write', failed_write):
                with scratch(data):
                    raise RuntimeError('I must not enter after a failed write.')
        except SetupRefusal as error:
            caught = error
        check('storage setup separately refused ' + str(code), type(caught) is SetupRefusal and caught.reason == 'storage-write')
        check('storage setup adapters restored ' + str(code), adapters_restored())
    for mode in ('symlink', 'hardlink', 'fifo'):
        with scratch(data) as (root, _):
            if mode == 'symlink':
                os.symlink('packet', root + '/alias')
            elif mode == 'hardlink':
                os.link(root + '/packet', root + '/alias')
            elif mode == 'fifo':
                os.mkfifo(root + '/alias', 0o600)
            owner, phase, caught = t.Tree(root), 'enter', None
            try:
                with owner:
                    phase = 'index'
                    index = owner.index()
            except (t.TreeRefusal, SetupRefusal) as error:
                caught = error
            record_fault('small/' + mode, caught, phase, 'index', owner, t.TreeRefusal)


def pure_arguments(packet):
    a, data = packet.arguments(), packet.data
    source = (('tree', data['fixed-preparation/inputs/provider-source-tree.txt']),
              ('commit', sealed['reader-original-product.commit.txt']),
              ('catalog', sealed['reader-source-catalog.json']),
              ('bootstrap-policy', sealed['reader-source-provider-sources.json']),
              ('generated-index', data['fixed-preparation/inputs/generated-index.json']),
              ('restoration-policy', a[3]))
    provider = tuple((name, data['entry-inputs/' + path]) for name, path in
                     (('zip', 'provider.zip'), ('metadata', 'provider-metadata.json'), ('job', 'provider-job.json')))
    admission = (('restore-intent', a[4]), ('original-resources', a[5]),
                 *((name, data['resources/' + name + '/admission.json']) for name in m.admission.LABELS))
    return a[0], a[1], a[2], source, provider, admission, a[6], a[7], a[8], a[9]


COMPONENT_ORDER = ('inputs', 'helper_resolutions', 'helper_commands', 'restoration', 'resources', 'provider', 'source')


def bool_fields(value):
    return {field.name: getattr(value, field.name) for field in dataclasses.fields(value) if field.type is bool}


def assert_result(result, args, label):
    true_fields = {
        m.Result: {'partial_composition'},
        m.inputs.Result: {'reported_copy_relations_match'},
        m.helper_resolutions.Result: {'reported_relations_match'},
        m.helper_commands.Result: {'reported_relations_match'},
        m.admission.RestorationResult: {'reported_policy_relations_match'},
        m.admission.ResourceResult: {'reported_policy_relations_match'},
        m.provider.Result: {'fixed_provider_data_relations_match', 'fixed_provider_crc_and_hash_streams_checked',
                            'provider_fingerprint_relations_checked', 'reported_Git_source_subset_checked'},
        m.source.Result: {'original_commit_checked', 'original_tree_checked', 'reported_sources_match_original',
                          'reported_bootstrap_sources_match_original', 'generated_index_bytes_checked'},
        sys.modules['reader_dependency_resolution'].Result: {'reported_token_path_relations_match'},
        sys.modules['reader_helper_capture'].Result: {'reported_capture_relations_match'},
    }
    visited = set()
    def visit(value, name):
        if dataclasses.is_dataclass(value):
            if id(value) in visited:
                return
            visited.add(id(value))
            allowed = true_fields.get(type(value), set())
            for field in dataclasses.fields(value):
                actual = getattr(value, field.name)
                if field.type is bool:
                    check('exact recursive flag ' + label + '/' + name + '/' + field.name,
                          type(actual) is bool and actual is (field.name in allowed))
                else:
                    visit(actual, name + '/' + field.name)
        elif type(value) in (tuple, list):
            for number, item in enumerate(value):
                visit(item, name + '/' + str(number))
    visit(result, 'parent')
    check('original source/provider/restoration facts ' + label,
          (result.original_source_records, result.original_tree_rows, result.original_provider_run, result.original_provider_job,
           result.original_provider_artifact, result.original_provider_conclusion, result.original_restored_files,
           result.original_restored_bytes, result.resource_documents, result.resource_refreshes) ==
          (5465, 678632, 47308684183, 144958147517, 15830416017, 'failure', 13, 52644168, 9, 7))
    check('exact seven component order ' + label, tuple(name for name, _ in result.components) == COMPONENT_ORDER)
    check('original tree identity ' + label, result.original_tree_oid == m.source.git_tree.ORIGINAL_TREE)
    check('source transport remains incomplete ' + label, len(result.untransported_source_paths) == 1394 and result.source_content_transport_checked is False)
    check('six actual dependency receipts ' + label, result.helper_resolution_documents == 6)
    check('reported path closure grants no authority ' + label, result.unreferenced_paths == () and result.full_artifact_reference_closure_checked is False)
    check('pending original obligations unchanged ' + label, bool(result.semantic_obligations) and result.semantic_obligations == m.PENDING)
    check('every reference is in identical actual index ' + label, all((ref.path, ref.bytes, ref.sha256) in args[2] for ref in result.references))
    caller = dict(result.components)['helper_commands']
    check('helper caller retains outcome and native gates ' + label, caller.publication_caller_outcome_checked is False and caller.native_execution is False and
          caller.prepared_sha256 == sha(args[0]) and caller.inventory_sha256 == result.inventory_sha256)
    for image in caller.images:
        metadata = json.loads(image.metadata_raw)
        check('image metadata remains descriptive ' + label + '/' + image.helper,
              metadata['full_executable_verification'] is False and metadata['descriptive_raw_report_valid'] is False)
    for name, component in result.components:
        if hasattr(component, 'semantic_obligations'):
            check('component obligations retained ' + label + '/' + name, bool(component.semantic_obligations))


admission_controls()
small_controls()
check('full positives begin with restored adapters', adapters_restored())
for number, packet in enumerate(packets):
    label = ('3.15.2', '3.12.3')[number]
    projected = pure_arguments(packet)
    reference = m.verify(*projected)
    assert_result(reference, projected, label + '/pure')
    with scratch(packet.data, full=True) as (root, spec):
        result = run_composition(root, reference, label, projected=projected)
        assert_result(result, projected, label + '/FD')
        check('exact original facts ' + label, (result.original_source_records, result.original_tree_rows, result.original_provider_run,
              result.original_provider_job, result.original_provider_artifact, result.original_provider_conclusion,
              result.original_restored_files, result.original_restored_bytes, result.resource_documents, result.resource_refreshes) ==
              (5465, 678632, 47308684183, 144958147517, 15830416017, 'failure', 13, 52644168, 9, 7))
        check('current helper counts and references ' + label, (result.inventory_paths, len(result.references), len(result.referenced_paths),
              result.helper_command_documents, result.helper_stream_documents, result.helper_resource_documents, result.helper_image_documents) ==
              (190, 231 + number, 190, 10, 20, 2, 3))
        check('retained producer variant ' + label, result.producer_python_version == label and result.partial_composition is True and not result.native_execution and not result.release_accepted)
        summaries.append(dict(variant=label, budget=spec, inventory_sha256=result.inventory_sha256,
                              references=len(result.references), paths=len(result.referenced_paths),
                              component_order=[name for name, _ in result.components],
                              authority_flags=bool_fields(result), component_flags={name: bool_fields(child) for name, child in result.components},
                              untransported_sources=len(result.untransported_source_paths)))
        if number == 0:
            for error in (RuntimeError('I inject a pre-publication refusal.'), KeyboardInterrupt(), SystemExit(37)):
                caught, phase, failed_owner = run_composition(root, None, label + '/interrupt', interruption=error)
                check('exact pre-publication interrupt identity ' + type(error).__name__, caught is error)
                record_fault(label + '/' + type(error).__name__, caught, phase, 'composition', failed_owner, type(error))
            target = 'fixed-preparation/helpers/query_identity-build/capture/query-identity-build.stdout'
            caught, phase, failed_owner = run_composition(root, None, label + '/late-mutation', after_read=target)
            record_fault(label + '/late-mutation', caught, phase, 'verify', failed_owner, t.TreeRefusal)
            (Path(root) / target).write_bytes(packet.data[target])
        # Before-index changes are indexed as data and must fail actual composition.
        for target in ('fixed-preparation/helpers/query_identity-build/command.json',
                       'fixed-preparation/helpers/query_identity-build/manifest.json',
                       'fixed-preparation/helpers/query_identity-build/capture/query-identity-build.stdout',
                       'fixed-preparation/helpers/query_identity-build/capture/query-identity-build.stderr',
                       'fixed-preparation/helpers/compiler-resource-resolution.json',
                       'fixed-preparation/helpers/query_identity'):
            rewrite(root, target, label + '/before-index/' + target)
            try:
                caught, phase, failed_owner = run_composition(root, None, label + '/before-index')
                record_fault(label + '/before-index/' + target, caught, phase, 'composition', failed_owner, m.CompositionRefusal)
            finally:
                (Path(root) / target).write_bytes(packet.data[target])
        extra = Path(root) / 'fixed-preparation/inputs/unexpected.json'
        fd = os.open(extra, os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_WRONLY | os.O_CLOEXEC, 0o600)
        try:
            need(os.write(fd, b'{}') == 2, 'extra-file short write')
        finally:
            os.close(fd)
        try:
            caught, phase, failed_owner = run_composition(root, None, label + '/extra-input')
            record_fault(label + '/extra-input', caught, phase, 'composition', failed_owner, m.CompositionRefusal)
        finally:
            extra.unlink()
    # Restored scratch is discarded; no synthesized image or source executes.
check('all final adapters unchanged', adapters_restored())
print(json.dumps(dict(kind='current_schema_tree_fd_synthetic_data_controls', count=len(checks), checks=checks,
                     faults=faults, results=summaries, mutation_clocks=mutation_clocks, source_pins_sha256=PIN_SHA,
                     tree_reader_fd_operations_over_synthetic_successor=True,
                     synthetic_successor_materialized_in_devshm=True, actual_producer_returns_checked=False,
                     actual_producer_FD_qualification=False, source_host_or_native_authenticity=False,
                     artifact_code_executed=False, whole_main_approved=False, native_execution=False, release_accepted=False), sort_keys=True))
