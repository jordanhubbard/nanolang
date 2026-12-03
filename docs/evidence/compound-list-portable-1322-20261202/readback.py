"""I inspect portable compound-list evidence without executing product images."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import zipfile

PRODUCT = '506137534212b789bb2a6a3048e590ddc5ca91b2'
EXTRA = '94d1989839ad5b4538cdb83b31dcfdcb661792ed'
OBSERVER = 'c1e1831cfe3694a827eeacf9662aac38d78f0bf8'
PRODUCT_SENTINEL = b'I retain my previous compound-list product.\n'
MODULE_SENTINEL = b'I retain my previous compound-list module.\n'
PROFILES = [
 ('linux-gcc',15673373650,47007716183,143917212096,5078466,'c80ec459459cf0b01081ea40390b81c14f24a9c1166fab2c5e07d1898a18aa16',926,PRODUCT),
 ('linux-clang',15673287136,47007716183,143917212593,21735606,'0874a30a70cf1ebe4532751613488001e06494a38a3619baa3a6cee3d0f3c340',926,PRODUCT),
 ('darwin-clang',15672953080,47008017386,143918235840,60990869,'d99a527757d30a3f2a1281ded8ac5ef727f118477a3e17a3d69ac103cd6165ea',972,PRODUCT),
 ('linux-clang-extra',15674740791,47009947642,143924894978,23015749,'2dff743458d4bbb178f8ecff9965863af11d7cc5d2a38a8fe4167d203fdd4bd0',970,EXTRA),
 ('linux-gcc-extra',15674177137,47009947642,143924895354,5200418,'9414e103fe60c976d55996ea1b3a21ea04572a1b0faf0cdaa0301ef09329905b',970,EXTRA),
]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def git(repo, *args):
    return subprocess.check_output(['git', *args], cwd=repo,
        env={**os.environ, 'GIT_NO_REPLACE_OBJECTS': '1'})


def image(data, darwin):
    if darwin:
        assert data[:4] == bytes.fromhex('cffaedfe')
        assert struct.unpack_from('<I', data, 4)[0] == 0x0100000c
        # I read LC_SYMTAB names instead of accepting sanitizer strings in debug data.
        ncmds = struct.unpack_from('<I', data, 16)[0]
        pos, tables = 32, []
        for _ in range(ncmds):
            kind, size = struct.unpack_from('<II', data, pos)
            assert size >= 8 and pos + size <= len(data)
            if kind == 2:
                tables.append(struct.unpack_from('<IIII', data, pos + 8))
            pos += size
        symbols = []
        for symoff, count, stroff, strsize in tables:
            assert symoff + count * 16 <= len(data) and stroff + strsize <= len(data)
            strings = data[stroff:stroff + strsize]
            for i in range(count):
                offset = struct.unpack_from('<I', data, symoff + i * 16)[0]
                if offset:
                    symbols.append(strings[offset:strings.index(b'\0', offset)])
    else:
        assert data[:6] == b'\x7fELF\x02\x01'
        assert struct.unpack_from('<H', data, 18)[0] == 62
        shoff = struct.unpack_from('<Q', data, 40)[0]
        width, count = struct.unpack_from('<HH', data, 58)
        assert width >= 64 and shoff + width * count <= len(data)
        sections = [struct.unpack_from('<IIQQQQIIQQ', data, shoff + i * width)
                    for i in range(count)]
        symbols = []
        for section in sections:
            if section[1] not in (2, 11):
                continue
            offset, size, link, entry = section[4], section[5], section[6], section[9]
            strings_row = sections[link]
            strings = data[strings_row[4]:strings_row[4] + strings_row[5]]
            assert entry >= 24 and size % entry == 0 and offset + size <= len(data)
            for pos in range(offset, offset + size, entry):
                index = struct.unpack_from('<I', data, pos)[0]
                if index:
                    symbols.append(strings[index:strings.index(b'\0', index)])
    asan = any(name.lstrip(b'_').startswith(b'asan_') for name in symbols)
    ubsan = any(name.lstrip(b'_').startswith(b'ubsan_handle_') for name in symbols)
    return asan and ubsan


def common(files, profile, args):
    extra = profile['product'] == EXTRA
    methods = 13 if extra else 12
    assert ('Ran %d tests' % methods).encode() in files['methods.log']
    assert b'\nOK\n' in files['methods.log']
    reports = {name: json.loads(data) for name, data in files.items() if name.endswith('/shadows.json')}
    positive = {name: row for name, row in reports.items() if row.get('success') is True}
    failed = {name: row for name, row in reports.items() if row.get('success') is False}
    assert len(reports) == 29 and len(positive) == 28 and len(failed) == 1
    assert all(row.get('completed') is True and row['test_count'] > 0 for row in positive.values())
    assert sum(row['test_count'] for row in positive.values()) == 44
    for name, row in failed.items():
        assert name.startswith('test_failing_declared_shadow_preserves_output-')
        assert row['completed'] is True and row['test_count'] == 2 and row['failures']
        assert files[str(Path(name).parent / 'program')] == PRODUCT_SENTINEL
    original = subprocess.check_output(['git', 'show', profile['product'] + ':tests/nl_types_bool_list.nano'],
                                       cwd=args.repo, env={**os.environ, 'GIT_NO_REPLACE_OBJECTS': '1'})
    original_reports = [name for name in positive if name.startswith('test_original_boolean_list_fixture-')]
    assert len(original_reports) == 1
    assert positive[original_reports[0]]['test_count'] == 6
    assert files[str(Path(original_reports[0]).parent / 'main.nano')] == original
    commands = {name: json.loads(data) for name, data in files.items()
                if name.endswith('.json') and '/command-' in name}
    assert len(commands) == (199 if extra else 187)
    refusals = {name: row for name, row in commands.items() if row['exit_code'] != 0}
    assert len(refusals) == 7
    for name, row in refusals.items():
        assert name.startswith('test_compounds_refuse_wrong_arity_and_types-vm-')
        assert name.endswith('/command-0.json') and row['exit_code'] == 1
        assert files[str(Path(name).parent / 'program.nvm')] == MODULE_SENTINEL
    modules = [name for name, data in files.items()
               if name.endswith('/program.nvm') and data.startswith(bytes.fromhex('4e564d02'))]
    assert len(modules) == (32 if extra else 30)
    for name in modules:
        parent = Path(name).parent
        rows = [commands[str(parent / f'command-{i}.json')] for i in range(6)]
        assert all(row['exit_code'] == 0 for row in rows)
        assert '--verify-only' in rows[1]['argv']
        flags = rows[4]['argv']
        assert all(flag in flags for flag in ['-std=c11', '-Wall', '-Wextra', '-Werror',
            '-pedantic-errors', '-fsanitize=address,undefined', '-fno-sanitize-recover=all'])
    sentinels = [name for name, data in files.items() if data in (PRODUCT_SENTINEL, MODULE_SENTINEL)]
    assert len(sentinels) == 15
    images, sanitized = [], []
    darwin = profile['role'].startswith('darwin')
    for name, data in files.items():
        if not data.startswith((b'\x7fELF', bytes.fromhex('cffaedfe'))):
            continue
        has_sanitizers = image(data, darwin)
        if name.endswith('/native-program'):
            assert has_sanitizers
            sanitized.append(name)
        images.append(dict(path=name, size=len(data), sha256=sha(data)))
    assert len(sanitized) == (32 if extra else 30)
    # Darwin normal tools and contract units are counted separately.
    assert len(images) == ((60 if extra else 58) if darwin else (61 if extra else 59))
    return dict(focused_methods=methods, positive_modules=len(modules),
        completed_cseed_reports=len(positive), completed_cseed_shadows=44,
        expected_failed_shadow_reports=len(failed), recorded_commands=len(commands),
        expected_frontend_refusals=len(refusals), preserved_sentinels=len(sentinels),
        sanitized_native_products=len(sanitized), images=images)


def darwin_custody(files, args):
    result = json.loads(files['result.json'])
    assert result['product'] == PRODUCT and result['observer'] == OBSERVER
    assert result['terminal'] and result['targeted_component_passed']
    assert not result['original_release_gate_passed'] and not result['full_sdk_or_host_library_closure']
    assert result['ordinary_shadow_seconds'] == 10 and result['fixture_compile_seconds'] == 300
    assert len(result['commands']) == 4
    assert all(row['terminal'] and not row['timeout'] and row['exit_code'] == 0
               for row in result['commands'])
    index = json.loads(files['artifacts.json'])
    assert len(index) == 970 and set(index) == set(files) - {'artifacts.json','result.json'}
    for name, row in index.items():
        assert len(files[name]) == row['size'] and sha(files[name]) == row['sha256']
    for kind in ('sources','tools','images'):
        assert result[kind + '_match']
        assert files[kind + '-before.json'] == files[kind + '-after.json']
    sources = json.loads(files['sources-before.json'])
    assert len(sources) == 5441
    tree = git(args.repo, 'ls-tree','-r','-z',PRODUCT).split(b'\0')
    expected = {}
    for row in tree:
        if not row:
            continue
        info, path = row.split(b'\t',1)
        mode, kind, oid = info.split()
        path = path.decode()
        if kind == b'blob' and not path.startswith('docs/evidence/'):
            expected[path] = oid.decode()
    assert set(expected) == set(sources)
    # A batch avoids one process per source and recomputes the raw Git blob bytes.
    proc = subprocess.Popen(['git','cat-file','--batch'],cwd=args.repo,
        stdin=subprocess.PIPE,stdout=subprocess.PIPE,env={**os.environ,'GIT_NO_REPLACE_OBJECTS':'1'})
    for path, oid in expected.items():
        proc.stdin.write((oid+'\n').encode()); proc.stdin.flush()
        header = proc.stdout.readline().split(); size = int(header[2])
        data = proc.stdout.read(size); assert proc.stdout.read(1) == b'\n'
        row = sources[path]
        assert row == dict(git_blob=oid,sha256=sha(data),size=size)
        assert hashlib.sha1(b'blob '+str(size).encode()+b'\0'+data).hexdigest() == oid
    proc.stdin.close(); assert proc.wait() == 0
    tools = json.loads(files['tools-before.json'])
    copies = json.loads(files['selected-tool-copies.json'])
    assert set(tools) == set(copies)
    for path, digest in tools.items():
        row = copies[path]
        assert row['sha256'] == digest == sha(files[row['path']])
    capture = json.loads(files['capture-toolchain.json'])
    assert capture['sdk_version'] == '27.2'
    sdk = capture['sdk_resolved'] + '/SDKSettings.json'
    assert tools[sdk] == capture['sdk_settings_sha256']
    for row in capture['tools'].values():
        assert tools[row['path']] == row['sha256']
    assert capture['wrappers']['cc']['sha256'] == tools[capture['wrappers']['cc']['path']]
    assert b'Apple clang version' in files['compiler-version.stdout']
    images = json.loads(files['images-before.json'])
    assert len(images) == 5
    for path, digest in images.items():
        data = files['images/' + Path(path).name]
        assert sha(data) == digest
        image(data,True)
    for name in ('test_list_intrinsics','test_heap_allocation_sanitized'):
        assert image(files['images/'+name],True)
    observer = git(args.repo,'show',OBSERVER+':scripts/ci_compound_list_darwin.py')
    assert files['observer.py'] == observer
    assert b'I preserve list reservation, aliases, failure state, exact contracts and owner-heap isolation.' in files['contracts-and-neighbors.stdout']
    assert b'I passed checked heap allocation failure and recovery checks.' in files['contracts-and-neighbors.stdout']
    return dict(git_sources=len(sources), declared_artifacts=len(index),
        copied_tools=len(tools), stable_normal_images=5, sanitized_contract_images=2,
        commands=result['commands'],full_sdk_or_host_library_closure=False)


def read(args):
    role, aid, run, jobid, size, digest, count, product = next(p for p in PROFILES if p[0] == args.profile)
    profile = dict(role=role,artifact_id=aid,run_id=run,job_id=jobid,product=product)
    metadata = json.loads(args.metadata.read_text())
    job = json.loads(args.job.read_text())
    head = OBSERVER if role.startswith('darwin') else product
    assert metadata['id'] == aid and not metadata['expired']
    assert metadata['workflow_run']['id'] == run and metadata['workflow_run']['head_sha'] == head
    assert metadata['size_in_bytes'] == size and metadata['digest'] == 'sha256:'+digest
    assert job['id'] == jobid and job['run_id'] == run and job['head_sha'] == head
    assert job['status'] == 'completed' and job['conclusion'] == 'success'
    assert job['steps'] and all(row['conclusion'] == 'success' for row in job['steps'])
    raw = args.archive.read_bytes(); assert len(raw) == size and sha(raw) == digest
    with zipfile.ZipFile(args.archive) as archive:
        names = archive.namelist()
        assert len(names) == len(set(names)) == count
        assert not any(Path(n).is_absolute() or '..' in Path(n).parts for n in names)
        assert archive.testzip() is None
        files = {n:archive.read(n) for n in names}
    if role.startswith('darwin'):
        custody = darwin_custody(files,args)
        focused = {n[len('focused/'):]:data for n,data in files.items() if n.startswith('focused/')}
        focused['methods.log'] = files['focused.stderr']
    else:
        custody = dict(source_byte_manifest_available=False,compiler_images_retained=False)
        focused = files
    result = common(focused,profile,args)
    compiler = {json.loads(data)['argv'][0] for n,data in focused.items() if n.endswith('/command-4.json')}
    assert len(compiler) == 1
    if not role.startswith('darwin'):
        assert compiler == {'clang' if 'clang' in role else 'gcc'}
    return dict(**profile,**result,custody=custody,size=size,sha256=digest,members=count,
        compiler=sorted(compiler),release_gate_passed=False,
        scope='I accept this C-backed component only; complete producer, platform, integration and release gates remain open.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile',required=True,choices=[p[0] for p in PROFILES])
    for name in ('metadata','archive','job','repo','out'):
        parser.add_argument('--'+name,required=True,type=Path)
    args = parser.parse_args()
    result = read(args)
    args.out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({key:result[key] for key in ('role','focused_methods','positive_modules','completed_cseed_shadows','preserved_sentinels')}))


if __name__ == '__main__':
    main()
