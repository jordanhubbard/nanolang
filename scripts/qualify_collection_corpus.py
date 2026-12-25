#!/usr/bin/env python3
"""I replay the four original source 869 routes in their recorded case order."""
import argparse
from collections import Counter
from contextlib import ExitStack
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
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
C_SEED_ROUTES = ('seed-native', 'seed-vm')
ADVANCED_SOURCE = 'tests/test_hashmap_set_advanced.nano'
ADVANCED_CASE = ('nanolang.app.test_hashmap_set_advanced', 'test_hashmap_set_advanced')
# I pin the reviewed #1803 counterparts and the diagnostics for their archived bytes.
EXTERN_CONTEXT = {
    'nl_functions_audio_examples_default_args': (
        'b4aba0b16268f20cf72cf845700ff0f592e5f4035bce78614b944d145761c7ea',
        {'nl_fs_list_files_ci': 4, 'nl_fs_is_directory': 1, 'nl_fs_file_exists': 1},
    ),
    'nl_functions_module_metadata': (
        '85e28d60862843f1969ecc11d8996e4f39e643ae2f33017829e3991da00c44b8',
        {f'___module_{name}_metadata_probe': count for name, count in (
            ('name', 1), ('path', 1), ('function_name', 4), ('struct_name', 3),
            ('function_count', 1), ('struct_count', 1), ('is_unsafe', 1), ('has_ffi', 1),
        )},
    ),
    'nl_functions_nanoamp_default_args': (
        'ae44fbcfde1b19d75f2e9eb734239e8bb19cfa9520c5af4cf99e1e91bb2cc688',
        {'nl_fs_list_files_ci': 4},
    ),
}
RESOURCE_INPUTS = (
    'tests/test_resource_effect_checker.cases.json',
    'tests/fixtures/resource-checker/valid.nano', 'tests/fixtures/resource-checker/unconsumed.nano',
)


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def selection(rows):
    identities = [(row.attrib['classname'], row.attrib['name']) for row in rows]
    return identities, sum(not any(row.find(tag) is not None
                                   for tag in ('failure', 'error', 'skipped')) for row in rows)


def prepare(output, extern_only=False):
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
        identities, passed = selection(list(ET.fromstring(xml).iter('testcase')))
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
    extern_commands = []
    extern_selection = []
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
        command = shlex.join(['run_test', source, category])
        commands.append(command)
        if name in EXTERN_CONTEXT:
            if category != 'nl' or source != f'tests/{name}.nano':
                raise ValueError(f'I require the original extern fixture identity for {name}.')
            extern_commands.append(command)
            extern_selection.append((classname, name))
    if len(extern_selection) != len(EXTERN_CONTEXT):
        raise ValueError('I require all three original extern fixtures.')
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
    contract = output / 'test_run_contract.py'
    contract.write_bytes(git('show', f'{pin}:scripts/test_run_contract.py'))
    runner = runner.replace('python3 scripts/test_run_contract.py ',
                            'python3 ' + shlex.quote(str(contract)) + ' ', 1)
    runner = runner.replace('PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"',
                            'PROJECT_ROOT=' + shlex.quote(str(ROOT)), 1)
    runner = runner.replace('mkdir -p .test_output', 'mkdir -p "$NANO_COLLECTION_ROUTE_OUTPUT"')
    runner = runner.replace('".test_output/', '"$NANO_COLLECTION_ROUTE_OUTPUT/')
    compile_exit = '    local _compile_exit=$?\n'
    if runner.count(compile_exit) != 1:
        raise ValueError('I require the archived compiler exit checkpoint.')
    runner = runner.replace(compile_exit, compile_exit +
                            '    printf "%s\\t%s\\t%s\\n" "$category" "$test_name" "$_compile_exit"'
                            ' >> "$NANO_COLLECTION_ROUTE_OUTPUT/compile-status.tsv"\n')
    cleanup = '            rm -f "$log_file" "$out_file" "${out_file}.nvm"\n'
    if runner.count(cleanup) != 1:
        raise ValueError('I require the archived successful compile cleanup.')
    runner = runner.replace(cleanup,
                            '            rm -f "$log_file"\n'
                            f'            if [ "$test_file" != {shlex.quote(ADVANCED_SOURCE)} ]; then\n'
                            '                rm -f "$out_file" "${out_file}.nvm"\n'
                            '            fi\n')
    start = runner.index('# CATEGORY 1: Core Language Tests')
    end = runner.rindex('\n# ============================================================================\n# Summary')
    replay = output / 'run_all_tests.sh'
    selected_commands = extern_commands if extern_only else commands
    replay.write_text(runner[:start] + '\n'.join(selected_commands) + '\n' + runner[end:])
    counterparts = output / 'run_extern_counterparts.sh'
    counterparts.write_text(runner[:start] + '\n'.join(extern_commands) + '\n' + runner[end:])
    return (extern_selection if extern_only else original, replay, inputs, deadlines,
            extern_selection, counterparts)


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


def verify_inputs(inputs):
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
    mode.add_argument('--extern-context-only', action='store_true',
                      help='I check the three archived extern refusals and their current counterparts.')
    args = parser.parse_args()
    output = ROOT / '.test_output/collection-original-corpus'
    routes = tuple(ROUTES)
    if args.audit_only:
        output /= 'audit'
    elif args.extern_context_only:
        output /= 'extern-context'
        routes = C_SEED_ROUTES
    elif args.route:
        output /= f'diagnostic-{args.route}'
        routes = (args.route,)
    if not args.audit_only and any((output / name).exists() for name in (*routes, 'current-extern')):
        raise ValueError('I require a fresh output directory for each route.')
    output.mkdir(parents=True, exist_ok=True)
    original, runner, inputs, deadlines, extern_selection, counterparts = prepare(
        output, args.extern_context_only)
    if args.audit_only:
        print(f'I verified four historical reports, {len(original)} case identities and {len(inputs)} inputs.')
        return 0

    if args.route is None and not args.extern_context_only:
        receipt = json.loads((ROOT / 'bin/nanoc_bootstrap.json').read_text())
        if (not receipt.get('raw_stage1_stage2_equal')
                or any(receipt.get(name) != value for name, value in deadlines.items())):
            raise ValueError('I require a byte-identical fresh bootstrap at the archived deadlines.')

    with ExitStack() as restore:
        restored = install_originals(inputs, restore)
        (output / 'restored-fixtures.json').write_text(json.dumps(restored, indent=2) + '\n')
        results = run_routes(output, original, runner, inputs, routes, archived=True)
    seed_routes = [route for route in routes if route in C_SEED_ROUTES]
    if seed_routes:
        current_dir = output / 'current-extern'
        current_dir.mkdir()
        current = {}
        for name, (digest, _) in EXTERN_CONTEXT.items():
            path = f'tests/{name}.nano'
            contents = (ROOT / path).read_bytes()
            if sha256(contents) != digest:
                raise ValueError(f'I require the reviewed #1803 counterpart at {path}.')
            current[path] = contents
        (current_dir / 'inputs.sha256').write_text(
            ''.join(f'{sha256(data)}  {path}\n' for path, data in current.items()))
        results += run_routes(current_dir, extern_selection, counterparts, current, seed_routes)
    return int(not all(row['matches_contract'] for row in results))


def verified_extern_refusal(case, directory, compile_status):
    name = case.attrib['name']
    failure = case.find('failure')
    stem = directory / f'nl_{name}.nano'
    if (failure is None or not failure.get('message', '').startswith('compilation failed:')
            or f'nl\t{name}.nano\t1' not in compile_status
            or any(os.path.lexists(f'{stem}{suffix}') for suffix in ('.out', '.out.nvm', '.run.log'))):
        return False
    log = Path(f'{stem}.compile.log').read_text(errors='replace')
    headings = re.findall(r'^-- .+$', log, re.MULTILINE)
    callees = re.findall(
        r"^I require an unsafe block or unsafe module for the call to extern function '(\w+)'\.$",
        log, re.MULTILINE)
    expected = EXTERN_CONTEXT[name][1]
    heading = f'-- E037 UNSAFE EXTERN CALL --- tests/{name}.nano'
    return headings == [heading] * sum(expected.values()) and Counter(callees) == expected


def advanced_product(directory, backend, source):
    suffix = '.out.nvm' if backend == 'vm' else '.out'
    path = directory / f'app_{Path(ADVANCED_SOURCE).name}{suffix}'
    if path.is_symlink() or not path.is_file() or not path.stat().st_size:
        return None
    return dict(path=path.name, sha256=sha256(path.read_bytes()), source_sha256=sha256(source))


def run_routes(output, original, runner, inputs, routes, *, archived=False):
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
        verify_inputs(inputs)
        with (directory / 'runner.log').open('w') as log:
            process = subprocess.run(['bash', runner, '--format=junit', f'--output={report}'],
                                     cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        row = dict(route=route, status=process.returncode, passed=0, exact_selection=False,
                   verified_extern_refusals=[], matches_contract=False)
        if report.exists():
            xml = report.read_bytes()
            row['report_sha256'] = sha256(xml)
            cases = list(ET.fromstring(xml).iter('testcase'))
            identities, row['passed'] = selection(cases)
            row['exact_selection'] = identities == original
            requires_advanced = ADVANCED_CASE in original
            if requires_advanced:
                row['advanced_product'] = advanced_product(directory, backend, inputs[ADVANCED_SOURCE])
            expected_refusals = set(EXTERN_CONTEXT) if archived and route in C_SEED_ROUTES else set()
            if expected_refusals:
                status_file = directory / 'compile-status.tsv'
                compile_status = status_file.read_text().splitlines() if status_file.exists() else []
                row['verified_extern_refusals'] = [
                    case.attrib['name'] for case in cases
                    if case.attrib['name'] in expected_refusals
                    and verified_extern_refusal(case, directory, compile_status)
                ]
            row['matches_contract'] = (
                row['exact_selection']
                and (not requires_advanced or row['advanced_product'] is not None)
                and row['status'] == int(bool(expected_refusals))
                and set(row['verified_extern_refusals']) == expected_refusals
                and row['passed'] == len(original) - len(expected_refusals)
            )
        verify_inputs(inputs)
        results.append(row)
        (output / 'summary.json').write_text(json.dumps(results, indent=2) + '\n')
        print(json.dumps(row), flush=True)
    return results


if __name__ == '__main__':
    sys.exit(main())
