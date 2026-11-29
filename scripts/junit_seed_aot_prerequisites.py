#!/usr/bin/env python3
"""I prepare and observe real bridge prerequisites before original corpus timers."""
import argparse
import base64
import ctypes
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import struct
import subprocess
import sys
import tarfile
import zlib

from junit_seed_aot_compiler import native_format


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def png(data):
    """I require a complete PNG with checked chunk boundaries and CRCs."""
    if not data.startswith(b'\x89PNG\r\n\x1a\n'):
        raise ValueError('I require actual PNG bytes from the prepared backend.')
    offset, chunks, dimensions = 8, [], None
    while offset < len(data):
        if len(data)-offset < 12:
            raise ValueError('I refuse a truncated PNG chunk.')
        size = struct.unpack('>I', data[offset:offset+4])[0]
        end = offset+12+size
        if end > len(data):
            raise ValueError('I refuse a truncated PNG payload.')
        kind, payload = data[offset+4:offset+8], data[offset+8:end-4]
        crc = struct.unpack('>I', data[end-4:end])[0]
        if zlib.crc32(kind+payload) & 0xffffffff != crc:
            raise ValueError('I refuse a changed PNG chunk.')
        if not chunks:
            if kind != b'IHDR' or size != 13:
                raise ValueError('I require the PNG image header first.')
            dimensions = struct.unpack('>II', payload[:8])
            if not all(0 < n <= 4096 for n in dimensions):
                raise ValueError('I require bounded nonempty PNG dimensions.')
        if kind == b'IEND' and (size or end != len(data)):
            raise ValueError('I require the final empty PNG end chunk.')
        chunks.append(kind)
        offset = end
    if not chunks or chunks[-1] != b'IEND' or b'IDAT' not in chunks:
        raise ValueError('I require image data and the PNG end chunk.')
    return {'bytes':len(data), 'sha256':hashlib.sha256(data).hexdigest(),
            'width':dimensions[0], 'height':dimensions[1], 'all_chunk_crcs_valid':True}


def prepare(root, output):
    output.mkdir(parents=True, exist_ok=False)
    record = {'qualification':False, 'prepared':False, 'sessions':[]}
    save = lambda: (output/'result.json').write_text(json.dumps(record, indent=2)+'\n')
    save()
    library = None
    try:
        helper = Path(os.environ.get('NANOLANG_PYBRIDGE_HELPER') or root/'tools/nanolang_pybridge.py').resolve(strict=True)
        python = Path(sys.executable).resolve(strict=True)
        os.environ['NANOLANG_PYBRIDGE_HELPER'] = str(helper)
        os.environ['NANOLANG_PYBRIDGE_PYTHON'] = str(python)
        os.environ.pop('PYBRIDGE_PRIVILEGED', None)
        paths = [root/name for name in ['modules/pybridge/pybridge.c', 'modules/pybridge/pybridge.h',
                                       'src/cJSON.c', 'src/cJSON.h', 'src/nanolang.h']]
        paths += [Path(__file__).resolve(), helper, python]
        compiler = shlex.split(os.environ.get('CC', 'cc'))
        launcher = Path(shutil.which(compiler[0]) or compiler[0]).resolve(strict=True)
        paths.append(launcher)
        record['before'] = {str(p):digest(p) for p in paths}
        library_path = output/('provider.dylib' if sys.platform == 'darwin' else 'provider.so')
        command = [*compiler, '-std=c99', '-D_GNU_SOURCE', '-O1', '-g', '-Wall', '-Wextra', '-Werror',
                   '-I'+str(root/'src'), *(['-dynamiclib'] if sys.platform == 'darwin' else ['-shared','-fPIC']),
                   root/'modules/pybridge/pybridge.c', root/'src/cJSON.c', '-lm', '-o', library_path]
        record['build_argv'] = list(map(str,command));save()
        built = subprocess.run(record['build_argv'], cwd=root, capture_output=True, timeout=120)
        (output/'provider-build.stdout').write_bytes(built.stdout)
        (output/'provider-build.stderr').write_bytes(built.stderr)
        record['build_exit_code'] = built.returncode;save()
        if built.returncode:
            raise RuntimeError('I could not build my source-pinned bridge prerequisite provider.')
        record['provider'] = {'sha256':digest(library_path), 'image':native_format(library_path)}
        library = ctypes.CDLL(str(library_path))
        library.nl_pybridge_init.argtypes = [ctypes.c_char_p, ctypes.c_int64]
        library.nl_pybridge_init.restype = ctypes.c_int64
        library.nl_pybridge_request.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        library.nl_pybridge_request.restype = ctypes.c_void_p
        library.nl_pybridge_request__nano_string_release_v1.argtypes = [ctypes.c_void_p]
        library.nl_pybridge_request__nano_string_release_v1.restype = None
        library.nl_pybridge_shutdown.argtypes = []
        library.nl_pybridge_shutdown.restype = None
        environments = []
        for requirements in ['[]', '["matplotlib"]']:
            session = {'requirements_json':requirements, 'privileged':False, 'responses':[]}
            record['sessions'].append(session);save()
            if library.nl_pybridge_init(requirements.encode(), 0) != 1:
                raise RuntimeError('I require successful unprivileged bridge initialization: '+requirements)
            try:
                def request(operation, params=None, *, error=False):
                    pointer = library.nl_pybridge_request(operation.encode(), json.dumps(params or {}).encode())
                    if not pointer:
                        raise ValueError('I require an allocated bridge response.')
                    try:
                        raw = ctypes.string_at(pointer)
                    finally:
                        library.nl_pybridge_request__nano_string_release_v1(pointer)
                    response = json.loads(raw)
                    session['responses'].append({'operation':operation, 'response':response});save()
                    if not isinstance(response,dict) or response.get('v') != 1:
                        raise ValueError('I require a protocol1 bridge response.')
                    if error:
                        denied = response.get('error')
                        if (not isinstance(denied, dict) or denied.get('code') != -32602 or
                                denied.get('message') != 'Eval requires privileged mode'):
                            raise ValueError('I refuse preparation that admits or misreports privileged evaluation.')
                    elif 'error' in response or 'result' not in response:
                        raise ValueError('I refuse a backend error as successful preparation: '+operation)
                    return response.get('result')
                request('ping')
                info = request('sysinfo')
                executable = Path(info['executable'])
                environment = executable.parent.parent
                expected = Path.home()/'.nanolang/python/venvs'
                if not environment.resolve().is_relative_to(expected.resolve()) or not executable.is_file():
                    raise ValueError('I require the actual requirements-keyed Python environment.')
                identity = digest(executable)
                retained = output/'python-executables'/identity
                retained.parent.mkdir(exist_ok=True)
                if not retained.exists(): shutil.copy2(executable, retained)
                session['python'] = {'executable':str(executable), 'sha256':identity,
                                     'retained':str(retained.relative_to(output))}
                request('deps')
                request('eval', {'expr':'1+1'}, error=True)
                if requirements != '[]':
                    rendered = request('mpl_render_png', {'spec':{'x':[0,1,2], 'y':[0,1,4]}, 'inline':True})
                    image = base64.b64decode(rendered['png']['__pybridge_binary__'], validate=True)
                    session['png'] = png(image)
                    (output/'actual-plot.png').write_bytes(image)
                environments.append(environment)
                session['prepared'] = True;save()
            finally:
                library.nl_pybridge_shutdown()
        # I retain installed inputs without removing the environments used by the corpus.
        archive = output/'python-environments.tar.gz'
        with tarfile.open(archive, 'w:gz', dereference=False) as stream:
            for environment in environments:
                stream.add(environment, arcname=environment.name)
        record['environments_archive'] = {'sha256':digest(archive), 'bytes':archive.stat().st_size}
        record['after'] = {str(p):digest(p) for p in paths}
        if record['before'] != record['after']:
            raise ValueError('I refuse changed prerequisite source or tool inputs.')
        record['prepared'] = True;save()
        print('I prepare both configured unprivileged Python environments and validate an actual PNG before corpus deadlines begin.')
    except BaseException as error:
        record['error'] = type(error).__name__+': '+str(error);save()
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    prepare(Path(__file__).resolve().parents[1], args.output.resolve())
