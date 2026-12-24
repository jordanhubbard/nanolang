"""I publish the complete fixture producer set inside one shard run."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import tempfile

from scripts.bootstrap_nanoisa import digest, source_inputs


PRODUCER_DIR = 'NANO_SHARD_SOURCE_BORROW_PRODUCERS'
COMPILERS = ('nanoc_c', 'nanoc_stage1', 'nanoc_stage2')
EMITTERS = tuple(f'{compiler}-emit' for compiler in COMPILERS[1:])
SHADOW_TOOLS = tuple(f'{compiler}-shadows' for compiler in COMPILERS)
PRODUCTS = EMITTERS + SHADOW_TOOLS


def fingerprint(root, shadow_fixture):
    """I bind reuse to the checkout, source closure, producer tools and build environment."""
    env = {name: value for name, value in os.environ.items() if name not in (PRODUCER_DIR, '_')}
    tools_root = root / (env.get('NANOLANG_ROOT') or '.')
    tools = {root / 'bin' / name for name in COMPILERS}
    tools.update(tools_root / 'bin' / name for name in (
        'nano_aot_runtime.o', 'nano_as_capture.so', 'nano_vm', 'nanoisa', 'nvm2c'))
    tools.update((tools_root / 'lib').glob('*.a'))
    for name in ('NANO_AS_CAPTURE_HELPER', 'NANO_NVM2C', 'NANO_VM'):
        if env.get(name):
            tools.add(root / env[name])
    # I resolve native compiler wrappers and direct file arguments from the
    # same working directory and search path as the producer commands.
    search_path = os.pathsep.join(str(root / value) for value in os.get_exec_path(env))
    for name in ('CC', 'NANO_CC', 'CFLAGS', 'LDFLAGS', 'NANO_CFLAGS', 'NANO_LDFLAGS'):
        for value in shlex.split(env.get(name, '')):
            path = root / value.removeprefix('@')
            if path.is_file():
                tools.add(path)
            elif name in ('CC', 'NANO_CC'):
                found = shutil.which(value, path=search_path)
                if found:
                    tools.add(Path(found))
    for name in ('cc', 'as', 'ld'):
        found = shutil.which(name, path=search_path)
        if found:
            tools.add(Path(found))
    files = {str(path): digest(path) for path in sorted(tools) if path.is_file()}
    sources = source_inputs(root)
    for directory in module_roots(root):
        if directory != root / 'modules':
            sources.update({str(path): digest(path) for path in directory.rglob('*')
                            if path.is_file() and path.suffix in ('.nano', '.c', '.h', '.inc', '.json')
                            and not any(part.startswith('.') for part in path.relative_to(directory).parts)})
    data = (str(root), env, sources, digest(shadow_fixture), files)
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def module_roots(root):
    configured = os.environ.get('NANO_MODULE_PATH', '').split(os.pathsep)
    return {root / 'modules', Path.home() / '.nanolang/modules',
            *(root / path for path in configured if path)}


def native_inputs(root):
    """I check retained library paths and the bytes at the cache's selected paths."""
    cache = os.environ.get('NANO_BUILD_CACHE')
    stores = {store for directory in module_roots(root) for store in directory.glob('*/.build')}
    if cache:
        stores.update((root / cache).glob('*'))
    patterns = ('*.so', '*.dylib', '*.a')
    selected = {path for store in stores for directory in (store, store / 'current')
                for pattern in patterns for path in directory.glob(pattern) if path.is_file()}
    retained = {path.resolve() for path in selected}
    retained.update(path.resolve() for store in stores for pattern in patterns
                    for path in store.glob(f'.nano-gen-*/{pattern}') if path.is_file())
    return ({str(path): identity(path) for path in retained},
            {str(path): digest(path) for path in selected})


def identity(path):
    stat = path.stat()
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def matches(previous, current):
    return all(current.get(path) == stamp for path, stamp in previous.items())


def producers(root, work, shadow_fixture, build):
    """I keep test outputs private and make completed producer paths available to the next suite."""
    directory = os.environ.get(PRODUCER_DIR)
    if not directory:
        build(work)
        return work

    directory = Path(directory)
    receipt = directory / 'ready.json'
    try:
        key = fingerprint(root, shadow_fixture)
        before, selection = native_inputs(root)
    except (OSError, ValueError):
        receipt.unlink(missing_ok=True)
        build(work)
        return work

    try:
        saved = json.loads(receipt.read_text())
        published = directory / saved['directory']
        if (saved['key'] == key
                and matches(saved['native'], before)
                and matches(saved['selection'], selection)
                and all(identity(published / name) == saved['products'][name] for name in PRODUCTS)):
            print(f'I reuse the shard source-borrow producers at {published}.', flush=True)
            return published
    except (OSError, ValueError, KeyError):
        pass
    receipt.unlink(missing_ok=True)

    # I leave the output directory at its original path. Only the atomic
    # receipt exposes it to another invocation, after all five builds return.
    published = Path(tempfile.mkdtemp(prefix='producers-', dir=directory))
    try:
        build(published)
        products = {name: identity(published / name) for name in PRODUCTS}
        native, selection = native_inputs(root)
        if fingerprint(root, shadow_fixture) == key and matches(before, native):
            pending = published / 'ready.json'
            pending.write_text(json.dumps(dict(key=key, directory=published.name,
                                               native=native, selection=selection, products=products)))
            pending.replace(receipt)
    except BaseException:
        shutil.rmtree(published, ignore_errors=True)
        raise
    return published
