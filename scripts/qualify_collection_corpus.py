#!/usr/bin/env python3
"""I replay the four original source 869 routes in their recorded case order."""
import argparse
from contextlib import ExitStack
import gzip
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = 'dbc82d6b814ad6200ab07d2da6778766633ad05d'
SOURCE = '869f11634fea9a618416a3173e92d36e3a59aad2'
EVIDENCE = 'docs/evidence/fresh-source-contracts-20261109/869-routes'
ROUTES = {
    'seed-native': ('nanoc_c', 'c'),
    'seed-vm': ('nano_virt', 'vm'),
    'stage1': ('nanoc_stage1', 'c'),
    'stage2': ('nanoc_stage2', 'c'),
}
RESOURCE_INPUTS = (
    'tests/test_resource_effect_checker.cases.json',
    'tests/fixtures/resource-checker/valid.nano', 'tests/fixtures/resource-checker/unconsumed.nano',
)


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def selection(xml):
    rows = list(ET.fromstring(xml).iter('testcase'))
    identities = [(row.attrib['classname'], row.attrib['name']) for row in rows]
    return identities, sum(not any(row.find(tag) is not None
                                   for tag in ('failure', 'error', 'skipped')) for row in rows)


def prepare(output):
    audit = json.loads(git('show', f'{ARCHIVE}:{EVIDENCE}/selection-and-async-audit.json'))
    pin = audit['source_pin']
    if pin != SOURCE or [row['route'] for row in audit['routes']] != list(ROUTES):
        raise ValueError('I require the archived source pin and all four original routes.')

    texts = json.loads(gzip.decompress(git('show', f'{ARCHIVE}:{EVIDENCE}/texts.json.gz')))
    receipts = [json.loads(value) for name, value in texts.items()
                if name.startswith('obj/bootstrap-nanoisa/') and name.endswith('/manifest.json')]
    receipt, = receipts
    deadlines = {name: receipt[name] for name in ('stage_timeout_seconds', 'shadow_timeout_seconds')}
    if deadlines != {'stage_timeout_seconds': 5400, 'shadow_timeout_seconds': 120}:
        raise ValueError('I require the recorded bootstrap deadlines.')
    (output / 'original-bootstrap-deadlines.json').write_text(json.dumps(deadlines, indent=2) + '\n')

    original = None
    for row, expected_passes in zip(audit['routes'], (237, 237, 215, 215)):
        xml = gzip.decompress(git('show', f'{ARCHIVE}:{row["new_saved_xml"]}'))
        if sha256(xml) != row['new_xml_sha256']:
            raise ValueError('I require the original XML bytes.')
        (output / f'original-{row["route"]}.xml').write_bytes(xml)
        identities, passed = selection(xml)
        if (len(identities) != 237 or passed != expected_passes
                or (original is not None and identities != original)):
            raise ValueError('I require the original identities and pass counts in each route.')
        if row['route'].startswith('stage'):
            refusal = ET.fromstring(xml).find(".//testcase[@name='test_hashmap_set_advanced']/failure")
            if refusal is None or 'unsupported local type HashMap' not in ET.tostring(refusal, encoding='unicode'):
                raise ValueError('I require the original advanced collection refusal.')
        original = identities
    paths = git('ls-tree', '-r', '--name-only', pin, '--', 'tests').decode().splitlines()
    commands = []
    inputs = {}
    for classname, name in original:
        category = classname.split('.')[1]
        matches = [path for path in paths if Path(path).name == f'{name}.nano'
                   and (path.startswith('tests/unit/') if category == 'unit'
                        else Path(path).parent.as_posix() in ('tests', 'tests/user_guide'))]
        if len(matches) != 1:
            raise ValueError(f'I require one original source for {classname} {name}.')
        source, = matches
        inputs[source] = git('show', f'{pin}:{source}')
        commands.append(shlex.join(['run_test', str(source), category]))
    sidecars = {str(Path(source).with_suffix('.cases.json')) for source in inputs}
    if sidecars.intersection(paths) != {RESOURCE_INPUTS[0]}:
        raise ValueError('I require the archived execution contracts.')
    for name in sidecars - {RESOURCE_INPUTS[0]}:
        if (ROOT / name).exists() or (ROOT / name).is_symlink():
            raise ValueError(f'I refuse an added execution contract at {name}.')
    inputs.update({name: git('show', f'{pin}:{name}') for name in RESOURCE_INPUTS})
    (output / 'original-inputs.sha256').write_text(
        ''.join(f'{sha256(data)}  {name}\n' for name, data in inputs.items()))
    runner = git('show', f'{pin}:tests/run_all_tests.sh').decode()
    start = runner.index('# CATEGORY 1: Core Language Tests')
    end = runner.rindex('\n# ============================================================================\n# Summary')
    runner = runner[:start] + '\n'.join(commands) + '\n' + runner[end:]
    contract = output / 'test_run_contract.py'
    contract.write_bytes(git('show', f'{pin}:scripts/test_run_contract.py'))
    runner = runner.replace('python3 scripts/test_run_contract.py ',
                            'python3 ' + shlex.quote(str(contract)) + ' ', 1)
    runner = runner.replace('PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"',
                            'PROJECT_ROOT=' + shlex.quote(str(ROOT)), 1)
    runner = runner.replace('mkdir -p .test_output', 'mkdir -p "$NANO_COLLECTION_ROUTE_OUTPUT"')
    runner = runner.replace('".test_output/', '"$NANO_COLLECTION_ROUTE_OUTPUT/')
    replay = output / 'run_all_tests.sh'
    replay.write_text(runner)
    return original, replay, inputs, deadlines


def install_originals(inputs, restore):
    """I temporarily restore drifted fixtures without changing their import paths."""
    changed = {}
    for name, expected in inputs.items():
        path = ROOT / name
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise ValueError(f'I require a regular fixture at {name}.')
        current = path.read_bytes() if path.exists() else None
        if current != expected:
            changed[name] = current
    if changed and git('status', '--porcelain', '--untracked-files=all', '--', *changed):
        raise ValueError('I require clean fixture paths before restoring archived bytes.')
    for name, current in changed.items():
        path = ROOT / name
        if current is None:
            if not path.parent.exists():
                path.parent.mkdir()
                restore.callback(path.parent.rmdir)
            restore.callback(path.unlink, missing_ok=True)
        else:
            restore.callback(path.write_bytes, current)
        path.write_bytes(inputs[name])
    return list(changed)


def verify_originals(inputs):
    for name, expected in inputs.items():
        if (ROOT / name).read_bytes() != expected:
            raise ValueError(f'I found changed fixture bytes at {name}.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--route', choices=ROUTES,
                      help='I run one selected route for diagnosis. By default I run all four.')
    mode.add_argument('--audit-only', action='store_true',
                      help='I verify historical inputs and reports without executing a compile.')
    args = parser.parse_args()
    output = ROOT / '.test_output/collection-original-corpus'
    if args.audit_only:
        output /= 'audit'
    elif args.route:
        output /= f'diagnostic-{args.route}'
    routes = [args.route] if args.route else ROUTES
    if not args.audit_only and any((output / route).exists() for route in routes):
        raise ValueError('I require a fresh output directory for each route.')
    output.mkdir(parents=True, exist_ok=True)
    original, runner, inputs, deadlines = prepare(output)
    if args.audit_only:
        print(f'I verified four historical reports, {len(original)} case identities and {len(inputs)} inputs.')
        return 0

    if args.route is None:
        receipt = json.loads((ROOT / 'bin/nanoc_bootstrap.json').read_text())
        if (not receipt.get('raw_stage1_stage2_equal')
                or any(receipt.get(name) != value for name, value in deadlines.items())):
            raise ValueError('I require a byte-identical fresh bootstrap at the archived deadlines.')

    with ExitStack() as restore:
        restored = install_originals(inputs, restore)
        (output / 'restored-fixtures.json').write_text(json.dumps(restored, indent=2) + '\n')
        results = run_routes(output, original, runner, inputs, routes)
    return int(not all(row['status'] == 0 and row['exact_selection'] and row['passed'] == 237
                       for row in results))


def run_routes(output, original, runner, inputs, routes):
    results = []
    for route in routes:
        compiler, backend = ROUTES[route]
        directory = output / route
        directory.mkdir()
        report = directory / 'results.xml'
        env = dict(os.environ, NANOLANG_COMPILER=str(ROOT / 'bin' / compiler),
                   NANOLANG_BACKEND=backend, NANOLANG_TEST_COMPILE_TIMEOUT='120',
                   NANOLANG_TEST_RUN_TIMEOUT='60', NANO_SHADOW_TIMEOUT_SECONDS='120',
                   NANO_SHADOW_TRACE='1',
                   NANOLANG_NATIVE_PHASE_TRACE='1',
                   NANO_COLLECTION_ROUTE_OUTPUT=str(directory))
        verify_originals(inputs)
        with (directory / 'runner.log').open('w') as log:
            process = subprocess.run(['bash', runner, '--format=junit', f'--output={report}'],
                                     cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        row = dict(route=route, status=process.returncode, passed=0, exact_selection=False)
        if report.exists():
            xml = report.read_bytes()
            row['report_sha256'] = sha256(xml)
            identities, row['passed'] = selection(xml)
            row['exact_selection'] = identities == original
        verify_originals(inputs)
        results.append(row)
        (output / 'summary.json').write_text(json.dumps(results, indent=2) + '\n')
        print(json.dumps(row), flush=True)
    return results


if __name__ == '__main__':
    sys.exit(main())
