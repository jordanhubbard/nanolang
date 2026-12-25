#!/usr/bin/env python3
"""I execute the unchanged237 source corpus through C-produced native AOT."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from junit_route_audit import read_report
from junit_seed_aot_compiler import prepare_driver, digest, save, native_format
from install_host_artifacts import declared_artifacts

CENSUS = 'docs/evidence/source-retirement-selection-20261129'


def repository_bytes(root, name):
    path = root/name
    if path.is_file():
        return path.read_bytes()
    return subprocess.check_output(['git', 'show', 'HEAD:'+name], cwd=root)


def original_contracts(observer):
    """I reuse the pinned census; a sparse checkout may read its Git blobs."""
    raw = repository_bytes(observer, CENSUS+'/manifest.json')
    if hashlib.sha256(raw).hexdigest() != 'b888a6999e3b1298ce0bd6b8ca06096b29cfa98ea33aed203016fc947521f5b9':
        raise ValueError('I require the checked original source census.')
    manifest = json.loads(raw)

    def retained(name):
        row, = [r for r in manifest['files'] if r['path'] == name]
        packed = repository_bytes(observer, CENSUS+'/'+row['artifact'])
        if hashlib.sha256(packed).hexdigest() != row['compressed_sha256']:
            raise ValueError('I refuse a changed source-census object.')
        data = gzip.decompress(packed)
        if len(data) != row['bytes'] or hashlib.sha256(data).hexdigest() != row['sha256']:
            raise ValueError('I refuse changed source-census bytes.')
        return data

    inventory = json.loads(retained('preparation/inventory.json'))
    originals = json.loads(retained('preparation/junit-original-source-identity.json'))
    cases = inventory['junit_selection']
    if len(cases) != 237 or len({r['id'] for r in cases}) != 237:
        raise ValueError('I require every original source exactly once.')
    if {r['source']: r['sha256'] for r in cases} != {r['source']: r['sha256'] for r in originals['files']}:
        raise ValueError('I require the original source bytes, not a replacement selection.')
    return cases, inventory['runtime_sidecars']


def expected_keys(cases):
    return {('nanolang.'+r['category']+'.'+Path(r['source']).stem, Path(r['source']).stem) for r in cases}


def require_complete(report, cases):
    keys = [(r['class'], r['name']) for r in report['cases']]
    if len(keys) != 237 or len(set(keys)) != 237 or set(keys) != expected_keys(cases):
        raise ValueError('I require the complete original237 source selection.')


def retained_cases(output, cases, root):
    rows = []
    for path in sorted((output/'products').glob('*/result.json')):
        row = json.loads(path.read_text())
        row['receipt'] = str(path.relative_to(output))
        rows.append(row)
    expected = {str((root/r['source']).resolve()) for r in cases}
    if len(rows) != 237 or {r['source'] for r in rows} != expected:
        raise ValueError('I require one terminal compiler receipt for each original source.')
    if not all(r['terminal'] and r['budget_seconds'] == 120 for r in rows):
        raise ValueError('I require terminal original-budget compiler observations.')
    return rows


def retain_inputs(before, output):
    """I copy the exact guarded source, tool and publisher bytes before execution."""
    retained = output/'selected-inputs'
    retained.mkdir()
    records = {}
    for index, (name, expected) in enumerate(before.items()):
        source = Path(name)
        destination = retained/(str(index).zfill(4)+'-'+source.name)
        shutil.copy2(source, destination)
        if digest(destination) != expected or digest(source) != expected:
            raise ValueError('I refuse changed guarded input bytes while retaining them: '+name)
        records[name] = {'sha256':expected, 'retained':str(destination.relative_to(output))}
    save(output/'selected-inputs.json', records)


def retain_hosts(output):
    """I read bounded native declarations, never guessed library names or strings."""
    records, programs = {}, []
    for receipt in sorted((output/'products').glob('*/result.json')):
        row = json.loads(receipt.read_text())
        if not row.get('published'):
            continue
        archive = receipt.parent/'products.tar.gz'
        if digest(archive) != row['archive_sha256']:
            raise ValueError('I refuse a changed native product archive.')
        with tarfile.open(archive, 'r:gz') as stream:
            members = [entry for entry in stream if entry.name == 'program']
            if len(members) != 1 or not members[0].isfile():
                raise ValueError('I require exactly one retained native program.')
            image = stream.extractfile(members[0]).read()
        if hashlib.sha256(image).hexdigest() != row['program_sha256']:
            raise ValueError('I refuse changed native program bytes.')
        declarations = declared_artifacts(image)
        programs.append({'source':row['source'], 'program_sha256':row['program_sha256'],
                         'artifact_hashes':sorted(declarations)})
        for expected, paths in declarations.items():
            for name in sorted(paths):
                source = Path(name)
                if not source.is_file() or digest(source) != expected:
                    raise ValueError('I require the exact declared native host bytes: '+name)
                destination = output/'selected-hosts'/expected
                destination.parent.mkdir(exist_ok=True)
                if not destination.exists(): shutil.copy2(source, destination)
                if digest(destination) != expected:
                    raise ValueError('I refuse changed retained host bytes.')
                records[name] = {'sha256':expected, 'bytes':source.stat().st_size,
                                 'image':native_format(source), 'retained':str(destination.relative_to(output))}
    save(output/'selected-hosts.json', {'artifacts':records, 'programs':programs})
    return {'native_programs':len(programs), 'artifact_paths':len(records)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=HERE.parent)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    output = (args.output or root/'.test_output/junit-seed-aot').resolve()
    output.mkdir(parents=True, exist_ok=False)
    cases, sidecars = original_contracts(HERE.parent)
    guarded = [root/r['source'] for r in cases]+[root/r['contract'] for r in sidecars]
    guarded += [root/'tests/run_all_tests.sh', root/'scripts/test_run_contract.py',
                root/'bin/nano_virt', root/'bin/nano_vm', root/'bin/nvm2c', root/'bin/nano_aot_runtime.o',
                HERE/'junit_seed_aot_compiler.py', HERE/'junit_seed_aot_audit.py',
                HERE.parent/'tests/junit_seed_aot_driver.nano', HERE/'install_host_artifacts.py']
    before = {str(p): digest(p) for p in guarded}
    for row in cases+sidecars:
        name = row.get('source') if 'category' in row else row['contract']
        if digest(root/name) != row['sha256']:
            raise ValueError('I refuse changed original source or runtime contracts: '+name)
    for name in ('NANOLANG_TEST_COMPILE_TIMEOUT', 'NANOLANG_TEST_RUN_TIMEOUT', 'NANO_SHADOW_TIMEOUT_SECONDS'):
        if name in os.environ:
            raise ValueError('I require the original deadline defaults; inherited override: '+name)
    save(output/'admission.json', {'qualification': False, 'before': before, 'case_count': 237,
         'compile_timeout_seconds': 120, 'run_timeout_seconds': 60,
         'source_revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip(),
         'observer_revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=HERE.parent, text=True).strip(),
         'declared_product_revision': os.environ.get('NANOLANG_AOT_PRODUCT_SHA')})
    module = output/'publisher.nvm'
    prepare_driver(root, module, output/'preparation')
    before[str(module)] = digest(module)
    retain_inputs(before, output)
    prior = output/'prior-runner-files'
    prior.mkdir()
    for path in (root/'.test_output').iterdir():
        if path.is_file() and path.name.startswith(('nl_', 'app_', 'unit_')) and path.name.endswith(
                ('.compile.log', '.run.log', '.out', '.out.nvm')):
            shutil.move(str(path), prior/path.name)
    env = {**os.environ, 'NANOLANG_COMPILER': str(HERE/'junit_seed_aot_compiler.py'),
           'NANOLANG_BACKEND': 'c', 'NANOLANG_AOT_PRODUCT_ROOT': str(root),
           'NANOLANG_AOT_DRIVER': str(module), 'NANOLANG_AOT_OBSERVATIONS': str(output/'products')}
    command = ['bash', 'tests/run_all_tests.sh', '--format=junit', '--output='+str(output/'results.xml')]
    with (output/'runner.log').open('wb') as log:
        process = subprocess.run(command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
    after = {name: digest(name) for name in before}
    result = {'qualification': False, 'whole_release': False, 'argv': command,
              'exit_code': process.returncode, 'before': before, 'after': after,
              'declared_product_revision': os.environ.get('NANOLANG_AOT_PRODUCT_SHA'),
              'guards_match': before == after, 'all_original_sources_passed': False}
    try:
        report = read_report(output/'results.xml')
        require_complete(report, cases)
        result['report'] = report
        result['compiler_receipts'] = retained_cases(output, cases, root)
        result['all_original_sources_passed'] = (process.returncode == 0 and before == after and
            report['passed'] == 237 and all(r['published'] and r['exit_code'] == 0
                                          for r in result['compiler_receipts']))
    except (OSError, ValueError, KeyError) as error:
        result['receipt_error'] = repr(error)
    try:
        result['retention'] = retain_hosts(output)
        result['retention_complete'] = True
    except (OSError, ValueError, KeyError, TypeError, tarfile.TarError) as error:
        result['retention_complete'] = False
        result['retention_error'] = repr(error)
    save(output/'result.json', result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('before','after','report','compiler_receipts')}))
    return 0 if result['all_original_sources_passed'] and result['retention_complete'] else 1

if __name__ == '__main__':
    sys.exit(main())
