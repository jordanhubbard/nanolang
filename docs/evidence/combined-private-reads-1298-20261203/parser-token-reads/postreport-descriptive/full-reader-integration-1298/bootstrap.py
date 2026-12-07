"""I bootstrap a fixed installed reader; I take no artifact-selected code or pins.

My own installation/launcher is the external trust root. CODE freeze replaces the
unfrozen constants. I am not executable qualification until its actual review.
"""
import argparse
import _strptime
import hashlib
import importlib
import json
import os
import resource
import stat
import sys
import types

INSTALL_ROOT = '/usr/lib/nanolang/independent-reader-v1'
MANIFEST_SHA256 = 'c37861236f60451f659bb0da340e7c82e8dbb1c24f8118985deaf29d66e43d97'
REGISTRY_BYTES = 327
REGISTRY_SHA256 = '111db29cfbb1962bf763d163ba963238e885c566b288522a96503f8d0d3f64ee'
PACKAGE_NAME = '_nanolang_independent_reader_v1'
ADDRESS_LIMIT = 8 * 1024 ** 3
MAX_FILE = 16 * 1024 ** 2
MAX_PACKAGE = 128 * 1024 ** 2
CORE_ORDER = ('contracts', 'loader', 'authority', 'tree', 'transaction', 'samplers',
              'reports', 'held', 'preparation', 'product', 'artifact', 'entry')


class BootstrapRefusal(Exception):
    pass


def _need(value):
    if not value:
        raise BootstrapRefusal('I refuse my installed independent reader.')


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _digest(value):
    _need(type(value) is str and len(value) == 64 and
          all(c in '0123456789abcdef' for c in value))


def _parts(relative):
    _need(type(relative) is str and relative and len(relative) <= 4096 and relative.isascii())
    parts = relative.split('/')
    _need(all(p not in ('', '.', '..') and len(p) <= 200 and
              all(c.isalnum() or c in '_.-' for c in p) for p in parts))
    return parts


def _mark(value):
    return tuple(getattr(value, name) for name in ('st_dev', 'st_ino', 'st_mode', 'st_nlink',
                 'st_uid', 'st_gid', 'st_size', 'st_mtime_ns', 'st_ctime_ns'))


def _read(root, relative, limit, expected=None):
    """I read one protected descriptor snapshot and return exactly its bytes."""
    _need(type(root) is str and root.startswith('/') and root != '/')
    parts = _parts(root[1:]) + _parts(relative)
    descriptors = []
    primary = None
    raw = None
    try:
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
        fd = os.open('/', flags)
        descriptors.append(fd)
        for name in (None, *parts[:-1]):
            if name is not None:
                fd = os.open(name, flags, dir_fd=fd)
                descriptors.append(fd)
            status = os.fstat(fd)
            _need(stat.S_ISDIR(status.st_mode) and status.st_uid == 0 and not status.st_mode & 0o022)
        fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=fd)
        descriptors.append(fd)
        before = os.fstat(fd)
        _need(stat.S_ISREG(before.st_mode) and before.st_uid == 0 and before.st_nlink == 1 and
              not before.st_mode & 0o022 and 0 < before.st_size <= limit)
        data = bytearray(before.st_size)
        position = 0
        while position < len(data):
            piece = os.read(fd, min(65536, len(data) - position))
            _need(type(piece) is bytes and piece)
            data[position:position + len(piece)] = piece
            position += len(piece)
        _need(os.read(fd, 1) == b'' and _mark(before) == _mark(os.fstat(fd)))
        raw = bytes(data)
        if expected is not None:
            _need(type(expected) is dict and set(expected) == {'bytes', 'sha256'} and
                  type(expected['bytes']) is int and expected['bytes'] == len(raw))
            _digest(expected['sha256'])
            _need(_sha(raw) == expected['sha256'])
    except BaseException as error:
        primary = error
    finally:
        while descriptors:
            try:
                os.close(descriptors.pop())
            except BaseException as error:
                if primary is None:
                    primary = error
    if primary is not None:
        raise primary
    return raw


def _pairs(items):
    value = {}
    for key, item in items:
        _need(key not in value)
        value[key] = item
    return value


def _json(raw):
    def invalid(value):
        raise BootstrapRefusal('I refuse my installed independent reader.')
    value = json.loads(raw.decode('utf-8'), object_pairs_hook=_pairs,
                       parse_float=invalid, parse_constant=invalid)
    _need(type(value) is dict)
    return value


def _protected_path(absolute):
    current = '/'
    for part in absolute[1:].split('/'):
        current = os.path.join(current, part)
        status = os.lstat(current)
        if status.st_uid != 0 or status.st_mode & 0o022 or stat.S_ISLNK(status.st_mode):
            return False
    return True


def _stdlib_file(absolute, pin):
    """I hash a fixed interpreter dependency, never an artifact-selected path."""
    _need(type(absolute) is str and absolute.startswith('/') and
          os.path.realpath(absolute) == absolute and type(pin) is dict and
          set(pin) == {'bytes', 'sha256'})
    _digest(pin['sha256'])
    _need(type(pin['bytes']) is int and 0 <= pin['bytes'] <= 256 * 1024 ** 2)
    fd = None
    primary = None
    try:
        fd = os.open(absolute, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
        before = os.fstat(fd)
        _need(stat.S_ISREG(before.st_mode) and before.st_size == pin['bytes'])
        checksum = hashlib.sha256()
        remaining = pin['bytes']
        while remaining:
            piece = os.read(fd, min(65536, remaining))
            _need(type(piece) is bytes and 0 < len(piece) <= remaining)
            checksum.update(piece)
            remaining -= len(piece)
        _need(os.read(fd, 1) == b'' and _mark(before) == _mark(os.fstat(fd)) and
              checksum.hexdigest() == pin['sha256'])
    except BaseException as error:
        primary = error
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except BaseException as error:
                if primary is None:
                    primary = error
    if primary is not None:
        raise primary
    return _protected_path(absolute)


def _interpreter(policy):
    _need(type(policy) is dict and set(policy) == {'schema', 'interpreters'})
    _need(type(policy['schema']) is int and policy['schema'] == 1)
    choices = [row for row in policy['interpreters'] if row['version'] == sys.version]
    _need(len(choices) == 1)
    row = choices[0]
    _need(set(row) == {'version', 'executable', 'files', 'trees', 'preload'})
    _need(os.path.realpath(sys.executable) == row['executable'] and
          row['executable'] in row['files'])
    safe_for_production = True
    for absolute, pin in sorted(row['files'].items()):
        safe_for_production = _stdlib_file(absolute, pin) and safe_for_production
    for tree in row['trees']:
        _need(set(tree) == {'root', 'paths', 'symlinks'})
        observed = []
        links = {}
        for current, dirs, files in os.walk(tree['root'], followlinks=False):
            if current == tree['root']:
                dirs[:] = sorted(name for name in dirs if name != 'site-packages')
            else:
                dirs.sort()
            for name in tuple(dirs):
                absolute = os.path.join(current, name)
                if os.path.islink(absolute):
                    links[os.path.relpath(absolute, tree['root'])] = os.path.realpath(absolute)
                    dirs.remove(name)
            for name in sorted(files):
                absolute = os.path.join(current, name)
                relative = os.path.relpath(absolute, tree['root'])
                observed.append(relative)
                if os.path.islink(absolute):
                    links[relative] = os.path.realpath(absolute)
        _need(sorted(observed) == tree['paths'] and links == tree['symlinks'])
    for name in row['preload']:
        _need(type(name) is str and name)
        importlib.import_module(name)
    return row, safe_for_production


def _origins(interpreter, owned):
    permitted = set(interpreter['files'])
    for name, module in tuple(sys.modules.items()):
        if module is None or id(module) in owned or name == '__main__':
            continue
        if name in ('typing.io', 'typing.re') and sys.version_info[:2] == (3, 12):
            # CPython 3.12 registers these two deprecated class objects as
            # modules. They have no ModuleSpec. I admit only the exact objects
            # exported by my already pinned typing module, never a prefix.
            typing = sys.modules.get('typing')
            _need(type(typing) is types.ModuleType)
            parent_origin = getattr(getattr(typing, '__spec__', None), 'origin', None)
            _need(type(parent_origin) is str and os.path.realpath(parent_origin) in permitted)
            _need(module is vars(typing).get(name.split('.')[1]) and
                  type(module) is vars(typing).get('_DeprecatedType'))
            continue
        spec = getattr(module, '__spec__', None)
        origin = getattr(spec, 'origin', None)
        _need(origin in ('built-in', 'frozen') or type(origin) is str and
              os.path.realpath(origin) in permitted)


def initialize():
    """I initialize exactly one fixed package before artifact argument handling."""
    _need(sys.platform.startswith('linux') and sys.flags.isolated == 1 and
          sys.flags.no_site == 1 and sys.dont_write_bytecode is True)
    _digest(MANIFEST_SHA256)
    _digest(REGISTRY_SHA256)
    _need(type(REGISTRY_BYTES) is int and 0 < REGISTRY_BYTES <= 1024 ** 2)
    _need(not any(name == PACKAGE_NAME or name.startswith(PACKAGE_NAME + '.') or
                  name.startswith('_nanoreader_') for name in sys.modules))
    raw = _read(INSTALL_ROOT, 'package-manifest.json', MAX_FILE)
    _need(_sha(raw) == MANIFEST_SHA256)
    manifest = _json(raw)
    _need(set(manifest) == {'schema', 'files', 'namespaces', 'stdlib_policy', 'policy',
                           'observer_manifest_sha256', 'entry_sha256', 'bootstrap_sha256',
                           'collector_package_sha256', 'collector_ids', 'source_data'})
    _need(type(manifest['schema']) is int and manifest['schema'] == 1)
    files = manifest['files']
    _need(type(files) is dict and 0 < len(files) <= 512 and
          sum(pin['bytes'] for pin in files.values()) <= MAX_PACKAGE)
    contents = {name: _read(INSTALL_ROOT, name, MAX_FILE, pin) for name, pin in sorted(files.items())}
    stdlib = _json(contents[manifest['stdlib_policy']])
    interpreter, safe_for_production = _interpreter(stdlib)
    bootstrap_owned = {id(sys.modules[__name__])}
    _origins(interpreter, bootstrap_owned)
    current_soft, current_hard = resource.getrlimit(resource.RLIMIT_AS)
    _need(current_hard == resource.RLIM_INFINITY or current_hard >= ADDRESS_LIMIT)
    _need(current_soft == resource.RLIM_INFINITY or current_soft >= ADDRESS_LIMIT)
    resource.setrlimit(resource.RLIMIT_AS, (ADDRESS_LIMIT, ADDRESS_LIMIT))
    package = types.ModuleType(PACKAGE_NAME)
    package.__package__ = PACKAGE_NAME
    package.__path__ = []
    package.__file__ = INSTALL_ROOT + '/core/__init__.py'
    sys.modules[PACKAGE_NAME] = package
    owned = {id(package), *bootstrap_owned}
    core = {}
    for name in CORE_ORDER:
        relative = 'core/' + name + '.py'
        _need(relative in contents)
        qualified = PACKAGE_NAME + '.' + name
        module = types.ModuleType(qualified)
        module.__package__ = PACKAGE_NAME
        module.__file__ = INSTALL_ROOT + '/' + relative
        sys.modules[qualified] = module
        setattr(package, name, module)
        owned.add(id(module))
        exec(compile(contents[relative], module.__file__, 'exec', dont_inherit=True), module.__dict__)
        core[name] = module
    loader_module = core['loader']
    def pin(relative):
        record = files[relative]
        return loader_module._Pin(relative, record['bytes'], record['sha256'])
    namespaces = {}
    for name in ('prep', 'controls', 'parsers'):
        table = manifest['namespaces'][name]
        _need(set(table) == {'modules', 'aliases', 'data', 'imports', 'exports'})
        standard = {module: sys.modules[module] for module in table['imports']}
        instance = loader_module._PinnedLoader(INSTALL_ROOT, name,
            {key: pin(relative) for key, relative in table['modules'].items()},
            {(alias, relative): target for alias, relative, target in table['aliases']},
            {key: pin(relative) for key, relative in table['data'].items()}, standard,
            {key: tuple(values) for key, values in table['exports'].items()})
        for module in sorted(table['modules']):
            instance._load(module)
        owned.update(id(module) for module in instance._modules.values())
        namespaces[name] = instance
    _origins(interpreter, owned)
    source_data = {name: pin(relative) for name, relative in manifest['source_data'].items()}
    data_loader = loader_module._PinnedLoader(INSTALL_ROOT, 'prep', {}, {}, source_data, {}, {})
    data = loader_module._BundleData(data_loader)
    authority = core['authority']
    pins = authority._BootstrapPins(loader_module._Pin('registry-v1.json', REGISTRY_BYTES, REGISTRY_SHA256),
        MANIFEST_SHA256, _sha(contents[manifest['stdlib_policy']]), manifest['collector_package_sha256'],
        tuple(manifest['collector_ids']), manifest['entry_sha256'], manifest['bootstrap_sha256'])
    store = authority._AuthorityStore(pins) if safe_for_production else None
    runtime = core['entry']._Runtime(namespaces['prep'], namespaces['controls'], namespaces['parsers'],
        data, namespaces['prep'].callable('reader_zip_tree', 'ZipTree'), contents[manifest['policy']],
        _sha(contents[manifest['policy']]), manifest['observer_manifest_sha256'],
        manifest['entry_sha256'], manifest['bootstrap_sha256'], MANIFEST_SHA256, store)
    core['entry']._bind_runtime(runtime)
    contents.clear()
    return core['entry']


def main():
    try:
        entry = initialize()
        parser = argparse.ArgumentParser(description='I independently read one retained diagnostic artifact.')
        parser.add_argument('artifact')
        parser.add_argument('--transport', choices=('directory', 'zip'), default='directory')
        selection = parser.add_mutually_exclusive_group(required=True)
        selection.add_argument('--registration')
        selection.add_argument('--model', action='store_true')
        parser.add_argument('--model-zip-bytes', type=int)
        parser.add_argument('--model-zip-sha256')
        parser.add_argument('--model-inventory-sha256')
        args = parser.parse_args()
        if args.model:
            expectations = entry.ModelExpectations(args.model_zip_bytes, args.model_zip_sha256,
                                                   args.model_inventory_sha256)
            result = entry.read_model(args.artifact, args.transport, expectations)
        else:
            _need(args.model_zip_bytes is None and args.model_zip_sha256 is None and
                  args.model_inventory_sha256 is None)
            result = entry.read_registered(args.registration, args.artifact, args.transport)
        output = dict(kind='independent_artifact_read', model_only=result.model_only,
            registered_origin_authenticated=result.registered_origin_authenticated,
            independent_full_reader_checked=result.independent_full_reader_checked,
            files=result.transaction.indexed_files, bytes=result.transaction.indexed_bytes,
            inventory_sha256=result.transaction.inventory_sha256,
            reported_compiler_returncode=result.graph.product.compiler_returncode,
            original_provider_conclusion=result.graph.preparation.provider_conclusion,
            native_execution=False, product_accepted=False, release_accepted=False)
        print(json.dumps(output, sort_keys=True))
        return 0
    except Exception:
        print('I refuse my independent artifact read.', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
