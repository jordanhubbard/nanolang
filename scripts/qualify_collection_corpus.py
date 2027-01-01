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
sys.path.insert(0, str(ROOT))
from scripts.bootstrap_nanoisa import Bootstrap, source_inputs


EBA_ARCHIVE = 'c55499084fb7b7867b1380f30cdf804d8720ba76'
EBA_REPORTS = 'docs/evidence/junit-route-checkpoints-20261107/eba/test_output/junit-route-audit/routes'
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
STAGE_ROUTES = ('stage1', 'stage2')
BOOTSTRAP_PRODUCTS = ('nanoc_seed.nvm', 'nanoc_stage1', 'nanoc_stage2',
                      'nanoc_stage1.nvm', 'nanoc_stage2.nvm')
FINAL_BOOTSTRAP_VERIFICATIONS = ('seed-final-verify', 'stage1-final-verify', 'stage2-final-verify')
ADVANCED_SOURCE = 'tests/test_hashmap_set_advanced.nano'
ADVANCED_CASE = ('nanolang.app.test_hashmap_set_advanced', 'test_hashmap_set_advanced')
# I pin the #1803 and #1821 counterparts and the diagnostics for their archived bytes.
MODULE_PROBES = ('function_count', 'has_ffi', 'is_unsafe', 'struct_count')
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
    'test_module_introspection': (
        'd2bde27ec767ff09419ed383eb8695444501417895acb861f15ad4009cac3768',
        {f'___module_{probe}_test_math': 1 for probe in MODULE_PROBES},
    ),
    'test_module_introspection_import': (
        '946b4c2f54164c7c2d543c8de2a9650be954b7384340851bd92c4aea1f0f14b8',
        {f'___module_{probe}_simple_math': 1 for probe in MODULE_PROBES},
    ),
    'test_simple_math_introspection': (
        'a42df8be1b856d0911f0978df26a21a4e487834d358a2fb5c92108e10a3b3bc7',
        {f'___module_{probe}_simple_math': 1 for probe in MODULE_PROBES},
    ),
    'test_repl_history': (
        '1a0089f20ea2304c30a56fec0d1eb1ad50a699596d9c225a0d35612bf7b257ef',
        {'file_read': 1, 'file_write': 1, 'nl_os_getenv': 1},
    ),
    'test_std_math_extended': (
        '8b52e1131f0ffde29208edcd5574e67361491ddb8d43425bc5b8ed79c78ae41b',
        dict.fromkeys(('cbrt', 'copysign', 'exp2', 'expm1', 'hypot', 'log1p', 'log2'), 1),
    ),
    'test_std_math_extended_full': (
        'a4cf2382487ebfa8c10cea784b98f4a0607a393a70c2da55aef0394eb726308b',
        {**dict.fromkeys(('acos', 'asin', 'asinh', 'atan', 'atanh', 'copysign', 'exp',
                          'fabs', 'fmax', 'fmin', 'fmod', 'log', 'log10', 'nearbyint',
                          'remainder', 'sinh', 'tanh'), 1),
         **dict.fromkeys(('acosh', 'cosh', 'rint', 'trunc'), 2)},
    ),
    'test_std_modules_env_process_fs_binary': (
        '5ae66a09a47859adb1ab045ed0b6a4ea06d92ffdbc74b20c362d8be937896997',
        {'file_write': 2, 'path_join': 2},
    ),
}
PRIVATE_RECORD = 'test_module_struct_qualification'
PRIVATE_RECORD_DIAGNOSTIC = "E009 PRIVATE ACCESS: I cannot name private record 'Vec.Vector2D'."
PUBLIC_RECORD_PROVIDER = 'tests/fixtures/qualified_record_provider.nano'
COUNTERPART_DIGESTS = {
    **{f'tests/{name}.nano': digest for name, (digest, _) in EXTERN_CONTEXT.items()},
    f'tests/{PRIVATE_RECORD}.nano': '97683ff9f08387207b095ffda9a8e99c8541b110c2c02aef6e1e53ec1038955f',
    PUBLIC_RECORD_PROVIDER: '7d22d264623568d9344afca1cf3654246fcd5e1cd1ae85eb2b44535b6e82cd9d',
}
RESOURCE_NAME = 'test_resource_effect_checker'
RESOURCE_CASE = (f'nanolang.app.{RESOURCE_NAME}', RESOURCE_NAME)
RESOURCE_INPUTS = (
    'tests/test_resource_effect_checker.cases.json',
    'tests/fixtures/resource-checker/valid.nano', 'tests/fixtures/resource-checker/unconsumed.nano',
)


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def verify_bootstrap(bin_dir, deadlines):
    receipt = json.loads((bin_dir / 'nanoc_bootstrap.json').read_text())
    if (receipt.get('phase') != 'stage2' or receipt.get('raw_stage1_stage2_equal') is not True
            or any(receipt.get(name) != value for name, value in deadlines.items())):
        raise ValueError('I require a byte-identical fresh bootstrap at the archived deadlines.')

    final_checks = receipt.get('steps', [])[-len(FINAL_BOOTSTRAP_VERIFICATIONS):]
    if [(step.get('label'), step.get('exit_code')) for step in final_checks] != [
            (label, 0) for label in FINAL_BOOTSTRAP_VERIFICATIONS]:
        raise ValueError('I require successful final NanoVM verification of the seed and both stages.')

    if receipt.get('sources') != source_inputs(bin_dir.parent):
        raise ValueError('I require the recorded bootstrap source inputs for this replay.')

    bootstrap = Bootstrap(bin_dir.parent, deadlines['stage_timeout_seconds'],
                          deadlines['shadow_timeout_seconds'])
    if receipt.get('tools') != bootstrap.tool_inputs():
        raise ValueError('I require the recorded bootstrap tools for this replay.')

    recorded = receipt['artifacts']
    for name in BOOTSTRAP_PRODUCTS:
        path = bin_dir / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f'I require the recorded bootstrap product at {path}.')
        data = path.read_bytes()
        if not data or sha256(data) != recorded.get(name):
            raise ValueError(f'I require the recorded bootstrap digest for {path}.')

    if recorded['nanoc_stage1.nvm'] != recorded['nanoc_stage2.nvm']:
        raise ValueError('I require the raw Stage 1 and Stage 2 products to match.')


def selection(rows):
    identities = [(row.attrib['classname'], row.attrib['name']) for row in rows]
    return identities, sum(not any(row.find(tag) is not None
                                   for tag in ('failure', 'error', 'skipped')) for row in rows)


def valid_report_counts(root, rows):
    expected = {
        'tests': str(len(rows)),
        'failures': str(sum(row.find('failure') is not None for row in rows)),
        'skipped': str(sum(row.find('skipped') is not None for row in rows)),
    }
    suites = root.findall('testsuite')
    return (len(suites) == 1 and not root.findall('testcase')
            and suites[0].findall('testcase') == rows
            and all(node.get(key) == value for node in (root, suites[0])
                    for key, value in expected.items())
            and not any(row.find('error') is not None for row in rows))


def report_exceptions(cases, verified_refusals):
    unexpected_failures = []
    skipped_cases = []
    for case in cases:
        identity = dict(classname=case.attrib['classname'], name=case.attrib['name'])
        if case.find('error') is not None or (
                case.find('failure') is not None and case.attrib['name'] not in verified_refusals):
            unexpected_failures.append(identity)
        if case.find('skipped') is not None:
            skipped_cases.append(identity)
    return dict(unexpected_failures=unexpected_failures, skipped_cases=skipped_cases)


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
        identities, passed = selection(list(ET.fromstring(xml).iter('testcase')))
        if (len(identities) != 237 or passed != expected_passes
                or (original is not None and identities != original)):
            raise ValueError('I require the original identities and pass counts in each route.')
        if row['route'].startswith('stage'):
            refusal = ET.fromstring(xml).find(".//testcase[@name='test_hashmap_set_advanced']/failure")
            if refusal is None or 'unsupported local type HashMap' not in ET.tostring(refusal, encoding='unicode'):
                raise ValueError('I require the original advanced collection refusal.')
        original = identities

    for route, expected_passes in zip(ROUTES, (236, 234, 174, 174)):
        xml = git('show', f'{EBA_ARCHIVE}:{EBA_REPORTS}/{route}/results.xml')
        (output / f'eba-{route}.xml').write_bytes(xml)
        root = ET.fromstring(xml)
        rows = list(root.iter('testcase'))
        identities, passed = selection(rows)
        if (identities != original or passed != expected_passes
                or not valid_report_counts(root, rows) or root.get('skipped') != '0'):
            raise ValueError('I require the original eba identities and report totals.')
        if route == 'seed-native':
            failure = root.find(f".//testcase[@name='{RESOURCE_NAME}']/failure")
            if failure is None or failure.get('message') != 'runtime failure: ':
                raise ValueError('I require the original seed-native CLI failure.')
    paths = git('ls-tree', '-r', '--name-only', pin, '--', 'tests').decode().splitlines()
    commands = {}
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
        commands[classname, name] = shlex.join(['run_test', source, category])
        if name in boundary_refusals('seed-native') and source != f'tests/{name}.nano':
            raise ValueError(f'I require the original boundary fixture path for {name}.')
    boundary_identities = {
        (f'nanolang.{"nl" if name.startswith("nl_") else "app"}.{name}', name)
        for name in boundary_refusals('seed-native')
    }
    if not boundary_identities <= commands.keys() or len(commands) != len(original):
        raise ValueError('I require the original boundary fixture identities.')
    sidecars = {str(Path(source).with_suffix('.cases.json')) for source in inputs}
    if sidecars.intersection(paths) != {RESOURCE_INPUTS[0]}:
        raise ValueError('I require the archived execution contracts.')
    for name in sidecars - {RESOURCE_INPUTS[0]}:
        if (ROOT / name).exists() or (ROOT / name).is_symlink():
            raise ValueError(f'I refuse an added execution contract at {name}.')
    inputs.update({name: git('show', f'{pin}:{name}') for name in RESOURCE_INPUTS})
    (output / 'original-inputs.sha256').write_text(
        ''.join(f'{sha256(data)}  {name}\n' for name, data in inputs.items()))
    runner = (ROOT / 'tests/run_all_tests.sh').read_text()
    root_assignment = 'PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"'
    if runner.count(root_assignment) != 1:
        raise ValueError('I require the runner project root assignment.')
    runner = runner.replace(root_assignment, 'PROJECT_ROOT=' + shlex.quote(str(ROOT)), 1)
    start = runner.index('# CATEGORY 1: Core Language Tests')
    end = runner.rindex('\n# ============================================================================\n# Summary')
    return runner[:start], runner[end:], commands, inputs, deadlines


def boundary_refusals(route):
    return {PRIVATE_RECORD, *EXTERN_CONTEXT} if route in C_SEED_ROUTES else {PRIVATE_RECORD}


def write_plan(path, preamble, ending, commands, names=None):
    selected = [identity for identity in commands if names is None or identity[1] in names]
    path.write_text(preamble + '\n'.join(commands[identity] for identity in selected) + '\n' + ending)
    return selected, path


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
    parser.add_argument('--route', choices=ROUTES,
                        help='I run one selected route for diagnosis. By default I run all four.')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--audit-only', action='store_true',
                      help='I verify historical inputs and reports without executing a compile.')
    mode.add_argument('--resource-cli-only', action='store_true',
                      help='I measure the original checker in isolation with its 1800-second build budget.')
    mode.add_argument('--boundary-only', action='store_true',
                      help='I check the archived boundary refusals and their current counterparts.')
    mode.add_argument('--extern-context-only', action='store_true',
                      help='I check the original three #1813 refusals and their counterparts.')
    args = parser.parse_args()
    if args.route and (args.audit_only or args.extern_context_only):
        parser.error('I can combine --route with the full, boundary, or resource CLI replay.')

    output = ROOT / '.test_output/collection-original-corpus'
    focused = args.boundary_only or args.extern_context_only
    routes = C_SEED_ROUTES if focused else tuple(ROUTES)
    if args.route:
        routes = (args.route,)
    if args.audit_only:
        output /= 'audit'
    elif args.resource_cli_only:
        output /= f'resource-cli-{args.route}' if args.route else 'resource-cli'
    elif args.extern_context_only:
        output /= 'extern-context'
    elif args.boundary_only:
        output /= f'boundary-{args.route}' if args.route else 'boundary'
    elif args.route:
        output /= f'diagnostic-{args.route}'
    current_dir = output / 'current-boundary'
    if not args.audit_only and any(os.path.lexists(output / name) for name in (*routes, current_dir.name)):
        raise ValueError('I require a fresh output directory for each route.')
    output.mkdir(parents=True, exist_ok=True)
    preamble, ending, commands, inputs, deadlines = prepare(output)
    if args.audit_only:
        print(f'I verified both sets of four historical reports, {len(commands)} case identities and {len(inputs)} inputs.')
        return 0

    if args.route is None and not focused:
        verify_bootstrap(ROOT / 'bin', deadlines)

    if args.resource_cli_only:
        plan = write_plan(output / 'run_resource_cli.sh', preamble, ending, commands, {RESOURCE_NAME})
        resource_inputs = {name: inputs[name] for name in (*RESOURCE_INPUTS, f'tests/{RESOURCE_NAME}.nano')}
        with ExitStack() as restore:
            install_originals(resource_inputs, restore)
            results = run_routes(output, dict.fromkeys(routes, plan), resource_inputs,
                                 archived=True, compile_timeout=1800)
        return int(not all(row['matches_contract'] for row in results))

    current_dir.mkdir()
    full = None if focused else write_plan(output / 'run_all_tests.sh', preamble, ending, commands)
    plans = {}
    current_plans = {}
    for group in (C_SEED_ROUTES, STAGE_ROUTES):
        selected_routes = [route for route in group if route in routes]
        if not selected_routes:
            continue
        names = boundary_refusals(group[0])
        if args.extern_context_only:
            names = {name for name in names if name.startswith('nl_')}
        script = f'run_{group[0]}_boundaries.sh'
        counterpart = write_plan(current_dir / script, preamble, ending, commands, names)
        archived = full or write_plan(output / script, preamble, ending, commands, names)
        plans.update(dict.fromkeys(selected_routes, archived))
        current_plans.update(dict.fromkeys(selected_routes, counterpart))

    with ExitStack() as restore:
        restored = install_originals(inputs, restore)
        (output / 'restored-fixtures.json').write_text(json.dumps(restored, indent=2) + '\n')
        results = run_routes(output, plans, inputs, archived=True)
    names = {name for cases, _ in current_plans.values() for _, name in cases}
    paths = [f'tests/{name}.nano' for name in sorted(names)]
    if PRIVATE_RECORD in names:
        paths.append(PUBLIC_RECORD_PROVIDER)
    current = {}
    for path in paths:
        contents = (ROOT / path).read_bytes()
        if sha256(contents) != COUNTERPART_DIGESTS[path]:
            raise ValueError(f'I require the reviewed boundary counterpart input at {path}.')
        current[path] = contents
    (current_dir / 'inputs.sha256').write_text(
        ''.join(f'{sha256(data)}  {path}\n' for path, data in current.items()))
    results += run_routes(current_dir, current_plans, current)
    return int(not all(row['matches_contract'] for row in results))


def verified_boundary_refusal(case, directory, compile_status):
    name = case.attrib['name']
    category = case.attrib['classname'].split('.')[1]
    failure = case.find('failure')
    stem = directory / f'{category}_{name}.nano'
    status_prefix = f'{category}\t{name}.nano\t'
    if (failure is None or not failure.get('message', '').startswith('compilation failed:')
            or case.find('error') is not None or case.find('skipped') is not None
            or [row for row in compile_status if row.startswith(status_prefix)] != [status_prefix + '1']
            or any(os.path.lexists(f'{stem}{suffix}') for suffix in ('.out', '.out.nvm', '.run.log'))):
        return False
    compile_log = Path(f'{stem}.compile.log')
    if compile_log.is_symlink() or not compile_log.is_file():
        return False
    log = compile_log.read_text(errors='replace')
    diagnostics = re.findall(r'^(?:-- |E\d+ ).+$', log, re.MULTILINE)
    if name == PRIVATE_RECORD:
        return diagnostics == [PRIVATE_RECORD_DIAGNOSTIC]
    callees = re.findall(
        r"^I require an unsafe block or unsafe module for the call to extern function '(\w+)'\.$",
        log, re.MULTILINE)
    expected = EXTERN_CONTEXT[name][1]
    heading = f'-- E037 UNSAFE EXTERN CALL --- tests/{name}.nano'
    return diagnostics == [heading] * sum(expected.values()) and Counter(callees) == expected


def advanced_product(directory, backend, source):
    suffix = '.out.nvm' if backend == 'vm' else '.out'
    path = directory / f'app_{Path(ADVANCED_SOURCE).name}{suffix}'
    if path.is_symlink() or not path.is_file() or not path.stat().st_size:
        return None
    return dict(path=path.name, sha256=sha256(path.read_bytes()), source_sha256=sha256(source))


def verified_resource_cli(log):
    if not log.is_file():
        return False
    expected = (
        ('invalid_arity', 2, ''),
        ('accepted_source', 0, ''),
        ('ownership_refusal', 1, 'I cannot verify ownership: resource remains live at scope exit: owned'),
        ('extra_argument', 2, ''),
    )
    with log.open(encoding='utf-8', errors='replace') as stream:
        for name, status, diagnostic in expected:
            try:
                command = json.loads(stream.readline())
                output = (stream.readline(), stream.readline()) if diagnostic else ('', stream.readline())
                outcome = json.loads(stream.readline())
            except ValueError:
                return False
            if (not isinstance(command, dict) or command.get('case') != name
                    or not command.get('argv') or output != (diagnostic + '\n' if diagnostic else '', '\n')
                    or outcome != dict(case=name, returncode=status, expected=status,
                                       timed_out=False, accepted=True)):
                return False
        return stream.read(1) == ''


def run_routes(output, plans, inputs, *, archived=False, compile_timeout=120):
    results = []
    for route, (original, runner) in plans.items():
        compiler, backend = ROUTES[route]
        directory = output / route
        directory.mkdir()
        report = directory / 'results.xml'
        providers = [ROOT / 'bin' / compiler]
        if backend == 'vm':
            providers.append(ROOT / 'bin/nano_vm')
        provider_digests = {path.name: sha256(path.read_bytes()) for path in providers}
        env = dict(os.environ, NANOLANG_COMPILER=str(ROOT / 'bin' / compiler),
                   NANOLANG_BACKEND=backend, NANOLANG_TEST_COMPILE_TIMEOUT=str(compile_timeout),
                   NANOLANG_TEST_RUN_TIMEOUT='60', NANO_SHADOW_TIMEOUT_SECONDS='120',
                   NANO_SHADOW_TRACE='1',
                   NANOLANG_NATIVE_PHASE_TRACE='1',
                   NANOLANG_TEST_OUTPUT_ROOT=str(directory),
                   NANOLANG_TEST_RETAIN_PRODUCT=Path(ADVANCED_SOURCE).name)
        verify_inputs(inputs)
        with (directory / 'runner.log').open('w') as log:
            process = subprocess.run(['bash', runner, '--format=junit', f'--output={report}'],
                                     cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        outputs = list(directory.glob('run-*'))
        if len(outputs) != 1 or not outputs[0].is_dir():
            raise ValueError('I require one fresh suite output per route.')
        work, = outputs
        if provider_digests != {path.name: sha256(path.read_bytes()) for path in providers}:
            raise ValueError(f'I require unchanged providers for {route}.')
        row = dict(route=route, status=process.returncode, provider_sha256=provider_digests,
                   compile_timeout_seconds=compile_timeout, run_timeout_seconds=60, passed=0, exact_selection=False,
                   verified_extern_refusals=[], verified_private_record_refusals=[], matches_contract=False)
        if report.exists():
            xml = report.read_bytes()
            row['report_sha256'] = sha256(xml)
            root = ET.fromstring(xml)
            cases = list(root.iter('testcase'))
            identities, row['passed'] = selection(cases)
            row['exact_selection'] = identities == original
            row['valid_report_counts'] = valid_report_counts(root, cases)
            requires_resource = RESOURCE_CASE in original
            if requires_resource:
                cli_log = work / f'app_{RESOURCE_NAME}.nano.run.log'
                row['resource_cli'] = verified_resource_cli(cli_log)
            requires_advanced = ADVANCED_CASE in original
            if requires_advanced:
                row['advanced_product'] = advanced_product(work, backend, inputs[ADVANCED_SOURCE])
            expected_refusals = set()
            if archived:
                expected_refusals = boundary_refusals(route) & {name for _, name in original}
            verified = []
            if expected_refusals:
                status_file = work / 'compile-status.tsv'
                compile_status = status_file.read_text().splitlines() if status_file.exists() else []
                verified = [
                    case.attrib['name'] for case in cases
                    if case.attrib['name'] in expected_refusals
                    and verified_boundary_refusal(case, work, compile_status)
                ]
            row['verified_extern_refusals'] = [name for name in verified if name in EXTERN_CONTEXT]
            row['verified_private_record_refusals'] = [name for name in verified if name == PRIVATE_RECORD]
            row.update(report_exceptions(cases, verified))
            row['matches_contract'] = (
                row['exact_selection']
                and row['valid_report_counts']
                and (not requires_resource or row['resource_cli'])
                and (not requires_advanced or row['advanced_product'] is not None)
                and row['status'] == int(bool(expected_refusals))
                and set(verified) == expected_refusals
                and row['passed'] == len(original) - len(expected_refusals)
            )
        verify_inputs(inputs)
        results.append(row)
        (output / 'summary.json').write_text(json.dumps(results, indent=2) + '\n')
        print(json.dumps(row), flush=True)
    return results


if __name__ == '__main__':
    sys.exit(main())
