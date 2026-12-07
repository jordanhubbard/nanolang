"""I load pinned trusted source bytes; I never load code from an artifact."""
import builtins
from dataclasses import dataclass
import hashlib
import os
import stat
import sys
import types

MAX_SOURCE = 16 * 1024 * 1024
MAX_DATA = 16 * 1024 * 1024
CHUNK = 65536
IDENTITY = ('st_dev', 'st_ino', 'st_mode', 'st_nlink', 'st_uid', 'st_gid',
            'st_size', 'st_mtime_ns', 'st_ctime_ns')


class LoaderRefusal(RuntimeError):
    pass


class _Invalid(Exception):
    pass


def _need(value):
    if not value:
        raise _Invalid()


def _refuse():
    try:
        raise LoaderRefusal('I refuse my trusted reader package.')
    except LoaderRefusal as error:
        error.__cause__ = None
        error.__context__ = None
        error.__suppress_context__ = False
        raise


def _mark(value):
    result = tuple(getattr(value, key) for key in IDENTITY)
    _need(all(type(item) is int for item in result))
    return result


def _parts(path):
    _need(type(path) is str and path and len(path) <= 4096)
    _need(path.isascii() and all(32 < ord(char) < 127 for char in path))
    result = tuple(path.split('/'))
    _need(all(part not in ('', '.', '..') and len(part) <= 200 for part in result))
    return result


def _safe_file(root, relative, size, digest, limit):
    """I hash and return one descriptor-held snapshot from the trusted install."""
    _need(type(root) is str and root.startswith('/') and root != '/')
    ancestors = _parts(root[1:])
    names = _parts(relative)
    _need(type(size) is int and 0 < size <= limit)
    _need(type(digest) is str and len(digest) == 64 and
          all(char in '0123456789abcdef' for char in digest))
    descriptors = []
    primary = None
    raw = None
    try:
        directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
        fd = os.open('/', directory_flags)
        descriptors.append(fd)
        for name in (None, *ancestors, *names[:-1]):
            if name is not None:
                fd = os.open(name, directory_flags, dir_fd=fd)
                descriptors.append(fd)
            metadata = os.fstat(fd)
            _need(stat.S_ISDIR(metadata.st_mode) and metadata.st_uid == 0 and
                  metadata.st_mode & 0o022 == 0)
        fd = os.open(names[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK |
                     os.O_CLOEXEC, dir_fd=fd)
        descriptors.append(fd)
        metadata = os.fstat(fd)
        before = _mark(metadata)
        _need(stat.S_ISREG(metadata.st_mode) and metadata.st_uid == 0 and
              metadata.st_nlink == 1 and metadata.st_mode & 0o022 == 0 and
              metadata.st_size == size)
        # A pre-sized buffer avoids a list of chunks plus a joined full copy.
        buffer = bytearray(size)
        position = 0
        while position < size:
            chunk = os.read(fd, min(CHUNK, size - position))
            _need(type(chunk) is bytes and 0 < len(chunk) <= size - position)
            buffer[position:position + len(chunk)] = chunk
            position += len(chunk)
        _need(os.read(fd, 1) == b'' and _mark(os.fstat(fd)) == before)
        _need(hashlib.sha256(buffer).hexdigest() == digest)
        raw = bytes(buffer)
        del buffer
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


@dataclass(frozen=True, slots=True)
class _Pin:
    relative: str
    size: int
    sha256: str


class _BundleData:
    __slots__ = ('_loader',)

    def __init__(self, loader):
        self._loader = loader

    def verified_bytes(self, name):
        return self._loader._data_bytes(name)


class _Spec:
    __slots__ = ('owner', 'relative', 'name', 'loader')

    def __init__(self, owner, relative, name):
        self.owner = owner
        self.relative = relative
        self.name = name
        self.loader = owner


class _Util:
    __slots__ = ('_owner',)

    def __init__(self, owner):
        self._owner = owner

    def spec_from_file_location(self, name, filename):
        return self._owner._spec(name, filename)

    def module_from_spec(self, spec):
        return self._owner._from_spec(spec)


class _PinnedLoader:
    """I serve one private namespace from the bootstrap's frozen installation map.

    I am an internal implementation. Public artifact APIs never accept these maps.
    The trusted bootstrap verifies their compiled manifest and interpreter pins.
    """
    def __init__(self, root, namespace, modules, aliases, data, stdlib, exports):
        _need(sys.platform.startswith('linux'))
        _need(type(namespace) is str and namespace in ('prep', 'controls', 'parsers'))
        _need(type(modules) is dict and type(aliases) is dict and type(data) is dict)
        _need(type(stdlib) is dict and type(exports) is dict)
        self._root = root
        self._prefix = '_nanoreader_' + namespace
        self._pins = dict(modules)
        self._aliases = dict(aliases)
        self._data = dict(data)
        self._stdlib = dict(stdlib)
        self._exports = dict(exports)
        self._modules = {}
        self._states = {}
        self._failed = False
        self._bundle = _BundleData(self)
        self._importlib = types.ModuleType('importlib')
        self._importlib.util = _Util(self)
        for name, pin in self._pins.items():
            _need(type(name) is str and name.isidentifier() and type(pin) is _Pin)
            _parts(pin.relative)
        _need(len({p.relative for p in self._pins.values()}) == len(self._pins))
        self._by_relative = {pin.relative: name for name, pin in self._pins.items()}
        for (alias, relative), target in self._aliases.items():
            _need(type(alias) is str and relative in self._by_relative and
                  target == self._by_relative[relative])
        for name, module in self._stdlib.items():
            _need(type(name) is str and isinstance(module, types.ModuleType) and
                  sys.modules.get(name) is module and name not in self._pins)
        for name, symbols in self._exports.items():
            _need(name in self._pins and type(symbols) is tuple and
                  all(type(symbol) is str and symbol.isidentifier() and
                      symbol not in ('bind_finalized', 'check_owner_manifest')
                      for symbol in symbols))

    def _read(self, pin, limit):
        _need(not self._failed and type(pin) is _Pin)
        return _safe_file(self._root, pin.relative, pin.size, pin.sha256, limit)

    def _data_bytes(self, name):
        try:
            _need(type(name) is str and name in self._data)
            return self._read(self._data[name], MAX_DATA)
        except BaseException as error:
            self._failed = True
            if not isinstance(error, Exception):
                raise
        _refuse()

    def _spec(self, alias, filename):
        _need(not self._failed and type(alias) is str)
        # Path objects are produced by trusted parser code; artifacts never
        # participate in this dynamic-load interface.
        filename = os.fspath(filename)
        _need(type(filename) is str)
        prefix = self._root + '/'
        _need(filename.startswith(prefix))
        relative = filename[len(prefix):]
        _need((alias, relative) in self._aliases)
        return _Spec(self, relative, alias)

    def _from_spec(self, spec):
        _need(type(spec) is _Spec and spec.owner is self and
              (spec.name, spec.relative) in self._aliases)
        name = self._by_relative[spec.relative]
        return self._create(name)

    def exec_module(self, module):
        _need(isinstance(module, types.ModuleType))
        name = module.__dict__.get('_pinned_flat_name')
        _need(name in self._modules and self._modules[name] is module)
        self._load(name)

    def _create(self, name):
        _need(not self._failed and name in self._pins)
        if name not in self._modules:
            qualified = self._prefix + '.' + name
            _need(qualified not in sys.modules)
            module = types.ModuleType(qualified)
            module.__file__ = self._root + '/' + self._pins[name].relative
            module.__package__ = self._prefix
            module._pinned_flat_name = name
            module._bundle_data = self._bundle
            local_builtins = dict(vars(builtins))
            local_builtins['__import__'] = self._import
            module.__dict__['__builtins__'] = local_builtins
            self._modules[name] = module
            self._states[name] = 'created'
            sys.modules[qualified] = module
        return self._modules[name]

    def _import(self, name, globals=None, locals=None, fromlist=(), level=0):
        _need(not self._failed and type(name) is str and level == 0)
        if name in self._pins:
            return self._load(name)
        if name in ('importlib', 'importlib.util'):
            return self._importlib.util if fromlist and name.endswith('.util') else self._importlib
        _need(name in self._stdlib)
        module = self._stdlib[name]
        _need(sys.modules.get(name) is module)
        if not fromlist and '.' in name:
            head = name.split('.')[0]
            _need(head in self._stdlib and sys.modules.get(head) is self._stdlib[head])
            return self._stdlib[head]
        return module

    def _load(self, name):
        _need(not self._failed)
        module = self._create(name)
        if self._states[name] in ('loading', 'ready'):
            return module
        primary = None
        try:
            raw = self._read(self._pins[name], MAX_SOURCE)
            raw.decode('utf-8', errors='strict')
            self._states[name] = 'loading'
            # compile consumes the verified snapshot. No path source loader,
            # bytecode cache or artifact-supplied code is consulted.
            code = compile(raw, module.__file__, 'exec', dont_inherit=True)
            exec(code, module.__dict__)
            _need(sys.modules.get(module.__name__) is module and
                  self._modules[name] is module and
                  module.__file__ == self._root + '/' + self._pins[name].relative)
            self._states[name] = 'ready'
            return module
        except BaseException as error:
            primary = error
            self._failed = True
            for loaded in self._modules.values():
                if sys.modules.get(loaded.__name__) is loaded:
                    del sys.modules[loaded.__name__]
        if not isinstance(primary, Exception):
            raise primary
        _refuse()

    def callable(self, module_name, symbol):
        try:
            _need(module_name in self._exports and symbol in self._exports[module_name])
            value = getattr(self._load(module_name), symbol)
            _need(callable(value))
            return value
        except BaseException as error:
            self._failed = True
            if not isinstance(error, Exception):
                raise
        _refuse()
