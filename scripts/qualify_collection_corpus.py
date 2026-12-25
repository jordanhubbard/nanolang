#!/usr/bin/env python3
"""I replay the four original source 869 routes in their recorded case order."""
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
EVIDENCE = 'docs/evidence/fresh-source-contracts-20261109/869-routes'
ROUTES = {
    'seed-native': ('nanoc_c', 'c'),
    'seed-vm': ('nano_virt', 'vm'),
    'stage1': ('nanoc_stage1', 'c'),
    'stage2': ('nanoc_stage2', 'c'),
}
RESOURCE = 'tests/test_resource_effect_checker.nano'
RESOURCE_INPUTS = (
    RESOURCE, 'tests/test_resource_effect_checker.cases.json',
    'tests/fixtures/resource-checker/valid.nano', 'tests/fixtures/resource-checker/unconsumed.nano',
)


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT)


def selection(xml):
    rows = list(ET.fromstring(xml).iter('testcase'))
    identities = [(row.attrib['classname'], row.attrib['name']) for row in rows]
    return identities, sum(not any(row.find(tag) is not None
                                   for tag in ('failure', 'error', 'skipped')) for row in rows)


def prepare(output):
    audit = json.loads(git('show', f'{ARCHIVE}:{EVIDENCE}/selection-and-async-audit.json'))
    original = None
    for row in audit['routes']:
        xml = gzip.decompress(git('show', f'{ARCHIVE}:{row["new_saved_xml"]}'))
        if hashlib.sha256(xml).hexdigest() != row['new_xml_sha256']:
            raise ValueError('I require the original XML bytes.')
        (output / f'original-{row["route"]}.xml').write_bytes(xml)
        identities, _ = selection(xml)
        if len(identities) != 237 or (original is not None and identities != original):
            raise ValueError('I require the same 237 original identities in each route.')
        original = identities
    pin = audit['source_pin']
    paths = git('ls-tree', '-r', '--name-only', pin, '--', 'tests').decode().splitlines()
    commands = []
    for classname, name in original:
        category = classname.split('.')[1]
        matches = [path for path in paths if Path(path).name == f'{name}.nano'
                   and (path.startswith('tests/unit/') if category == 'unit'
                        else Path(path).parent.as_posix() in ('tests', 'tests/user_guide'))]
        if len(matches) != 1:
            raise ValueError(f'I require one original source for {classname} {name}.')
        source, = matches
        if source == RESOURCE:
            source = output / source
        elif not (ROOT / source).is_file():
            raise ValueError(f'I require the original selected source at {source}.')
        commands.append(shlex.join(['run_test', str(source), category]))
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
    return pin, original, replay


def main():
    output = ROOT / '.test_output/collection-original-corpus'
    output.mkdir(parents=True)
    pin, original, runner = prepare(output)
    for name in RESOURCE_INPUTS:
        destination = output / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(git('show', f'{pin}:{name}'))
    results = []
    for route, (compiler, backend) in ROUTES.items():
        directory = output / route
        directory.mkdir()
        report = directory / 'results.xml'
        env = dict(os.environ, NANOLANG_COMPILER=str(ROOT / 'bin' / compiler),
                   NANOLANG_BACKEND=backend, NANOLANG_TEST_COMPILE_TIMEOUT='120',
                   NANOLANG_TEST_RUN_TIMEOUT='60', NANO_SHADOW_TIMEOUT_SECONDS='120',
                   NANO_COLLECTION_ROUTE_OUTPUT=str(directory))
        with (directory / 'runner.log').open('w') as log:
            process = subprocess.run(['bash', runner, '--format=junit', f'--output={report}'],
                                     cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        row = dict(route=route, status=process.returncode, passed=0, exact_selection=False)
        if report.exists():
            identities, row['passed'] = selection(report.read_bytes())
            row['exact_selection'] = identities == original
        results.append(row)
        (output / 'summary.json').write_text(json.dumps(results, indent=2) + '\n')
        print(json.dumps(row), flush=True)
    return int(not all(row['status'] == 0 and row['exact_selection'] and row['passed'] == 237
                       for row in results))


if __name__ == '__main__':
    sys.exit(main())
