"""I read complete hosted component packets without executing native products."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shlex
import struct
import stat
import subprocess
import zipfile

PRODUCT = '675bce594d77ca485ab47c5f7c30b751bb4c919b'
RUN = 47252907053
WORKFLOW = '.github/workflows/record-map-heap-controls.yml'
WORKFLOW_SHA = '1cac762ff199159cffd81293d893a2bb2fe20ff8bf4a3b4b5c72105756b650f6'
ROLES = {'gcc': ('ubuntu-latest', 144772879239),
         'clang': ('ubuntu-latest', 144772879701),
         'cc': ('xcode-27', 144772879545)}
TARGETS = ['test-env-symbol-index', 'test-eval',
           'test-eval-record-fields-sanitizers', 'test-eval-bstring-sanitizers',
           'test-nanovm', 'test-record-map-heap', 'test-record-map-string-heap',
           'test-record-map-ordinary-heap']
PREFIXES = ['nano-record-map-heap-', 'nano-record-map-string-heap-',
            'nano-record-map-ordinary-heap-']
PROVIDERS = ['src/nanovm/heap.c', 'src/nanovm/heap_cycles.c',
             'src/nanovm/value.c', 'src/nanoisa/isa.c']


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def check(value, reason):
    if not value:
        raise AssertionError(reason)


def image(raw, darwin, executable):
    check(len(raw) >= 32, 'I require a complete native header.')
    if darwin:
        check(raw[:4] == b'\xcf\xfa\xed\xfe', 'I require Mach-O64.')
        cpu, _, kind = struct.unpack_from('<III', raw, 4)
        check(cpu == 0x100000c and kind == (2 if executable else 1),
              'I require arm64 and the expected native file type.')
    else:
        check(raw[:6] == b'\x7fELF\x02\x01', 'I require little-endian ELF64.')
        kind, cpu = struct.unpack_from('<HH', raw, 16)
        check(cpu == 62 and kind in ({2, 3} if executable else {1}),
              'I require x86-64 and the expected native file type.')


def read(args):
    check(not args.out.exists(), 'I refuse an existing report.')
    os_name, job_id = ROLES[args.role]
    darwin = args.role == 'cc'
    meta = json.loads(args.metadata.read_text())
    job = json.loads(args.job.read_text())
    check(meta['workflow_run']['id'] == job['run_id'] == RUN,
          'I require my exact run.')
    check(meta['workflow_run']['head_sha'] == job['head_sha'] == PRODUCT,
          'I require my exact product head.')
    check(meta['name'] == f'record-map-heap-controls-{os_name}-{args.role}-{PRODUCT}',
          'I require my exact artifact role.')
    check(job['id'] == job_id and job['run_attempt'] == 1 and
          job['status'] == 'completed' and job['conclusion'] == 'success' and
          job['name'] == f'My original VM and fixture controls ({os_name}, {args.role})',
          'I require my successful original job and attempt.')
    check(not meta['expired'] and args.archive.stat().st_size == meta['size_in_bytes']
          and 'sha256:' + digest(args.archive.read_bytes()) == meta['digest'],
          'I require my complete API-bound archive.')
    required = ['Require my hosted worker', 'Bind my exact original source and compiler',
                'Execute the three unchanged original heap tests',
                'Observe my original default and selected feature macros',
                'Preserve my original temporary compiler evidence and source guards',
                'Retain my complete fixture controls and any refusal']
    required += ['Execute my original ' + target for target in TARGETS]
    required += (['Install my original Darwin prerequisites',
                  'Select my original Darwin compiler and SDK'] if darwin else
                 ['Install my original Linux prerequisites',
                  'Select my original verified capture assembler'])
    for name in required:
        rows = [row for row in job['steps'] if row['name'] == name]
        check(len(rows) == 1 and rows[0]['status'] == 'completed' and
              rows[0]['conclusion'] == 'success', 'I require successful step: ' + name)
    excluded = (['Install my original Linux prerequisites', 'Select my original verified capture assembler'] if darwin else ['Install my original Darwin prerequisites', 'Select my original Darwin compiler and SDK'])
    for name in excluded:
        rows = [row for row in job['steps'] if row['name'] == name]
        check(len(rows) == 1 and rows[0]['status'] == 'completed' and rows[0]['conclusion'] == 'skipped', 'I require the opposite platform step skipped.')
    check(len({row['name'] for row in job['steps']}) == len(job['steps']) and all(row['status'] == 'completed' and row['conclusion'] == ('skipped' if row['name'] in excluded else 'success') for row in job['steps']), 'I require every step successful except exactly the opposite-platform pair.')
    with zipfile.ZipFile(args.archive) as z:
        names = z.namelist()
        check(len(names) == len(set(names)) and z.testzip() is None,
              'I require unique members and valid CRCs.')
        check(all(not PurePosixPath(n).is_absolute() and '..' not in PurePosixPath(n).parts
                  and not n.endswith('/') and '\\' not in n and not stat.S_ISLNK(z.getinfo(n).external_attr >> 16)
                  for n in names), 'I refuse unsafe archive paths.')
        members = {n: {'bytes': z.getinfo(n).file_size, 'sha256': digest(z.read(n))}
                   for n in names}
        get = z.read
        load = lambda name: json.loads(get(name))
        before, after = load('before.json'), load('after.json')
        check(before['source'] == before['observer_commit'] == PRODUCT and
              before['observer_sha256'] == WORKFLOW_SHA == digest(get('executed-workflow.yml')),
              'I require my executed reviewed workflow and product.')
        check(subprocess.check_output(['git', 'show', PRODUCT + ':' + WORKFLOW],
                                      cwd=args.repo) == get('executed-workflow.yml'),
              'I require my committed workflow bytes.')
        check(before['tree'] == subprocess.check_output(['git', 'rev-parse', PRODUCT + '^{tree}'], cwd=args.repo).decode().strip(), 'I require the exact product tree.')
        source_args = ['src', 'tests', 'scripts', 'schema', 'Makefile.gnu',
                       '.github/actions/setup-capture-assembler']
        expected = subprocess.check_output(['git', 'ls-tree', '-r', '-z', '--name-only',
                                           PRODUCT, '--', *source_args], cwd=args.repo).decode().rstrip('\0').split('\0')
        check(not subprocess.check_output(['git', 'diff', PRODUCT, '--', *source_args],
                                          cwd=args.repo), 'I require unchanged local source inputs.')
        actual = {n: digest((args.repo / n).read_bytes()) for n in expected}
        check(before['sources'] == after['sources_after'] == actual and
              after['source_match'] is True, 'I require all Git-bound source hashes.')
        check(before['tools'] and after['tools_match'] is True and
              after['tools_after'] == {n: r['sha256'] for n, r in before['tools'].items()},
              'I require every recorded tool guard.')
        for name, row in before['tools'].items():
            retained = 'sdk-settings.json' if name == 'sdk-settings' else name
            check(digest(get('selected-tools/' + retained)) == row['sha256'],
                  'I require retained selected tool bytes: ' + name)
        check(before['compiler_argv'] == [args.role] and before['compiler_version'] and
              before['environment']['CC'] == before['environment']['RECORD_ARRAY_VM_CC'] == args.role,
              'I require my genuine selected compiler role.')
        version = before['compiler_version'].lower()
        check(('gcc' in version and 'clang' not in version) if args.role == 'gcc' else ('apple clang' in version if darwin else 'clang' in version), 'I require the recorded compiler family for my role.')
        check(before['environment']['RECORD_ARRAY_VM_CFLAGS'] is None, 'I require unset direct-mode flag overrides.')
        check(before['provisioned_objects_moved'] is True and
              before['prefixes'] == PREFIXES, 'I require my fresh object and temporary-root guards.')
        provisioned = load('provisioned-objects.json')
        for name, row in provisioned.items():
            raw = get('provisioned-obj/' + name)
            check(len(raw) == row['bytes'] and digest(raw) == row['sha256'],
                  'I require retained provisioned object identity.')
            if name.endswith('.o'):
                image(raw, darwin, False)
        if darwin:
            check('sdk-settings' in before['tools'] and 'darwin-toolchain' in before['configurations'], 'I require Darwin tool/SDK bindings.')
            check('linux-capture.json' not in names and 'linux-capture-identity.json' not in names, 'I require only Darwin capture configuration.')
            config = load('darwin-toolchain.json')
            check(config == before['configurations']['darwin-toolchain'] and config['tools']
                  and config['sdk_settings_sha256'] == before['tools']['sdk-settings']['sha256'],
                  'I require my selected Darwin tool and SDK configuration.')
        else:
            check('darwin-toolchain.json' not in names and 'darwin-toolchain' not in before['configurations'] and 'sdk-settings' not in before['tools'] and not any(k.startswith('configured-') for k in before['tools']), 'I refuse Darwin bindings in a Linux role.')
            identity = load('linux-capture-identity.json')
            check(identity == before['configurations'].get('linux-capture-identity') and
                  load('linux-capture.json') == before['configurations'].get('linux-capture') and
                  identity['event_sha'] == PRODUCT and identity['artifact_name'] ==
                  before['capture_artifact_name'] and before['libc_version'],
                  'I require my Linux capture linkage and libc report.')
            capture = load('linux-capture.json')
            original_selection = 'I preserve my already-supported original assembler.'
            fixed_selection = 'I select the separately identified source-fixed GNU profile.'
            check('error' not in capture and capture.get('settings_unchanged') is True and capture.get('selection') in [original_selection, fixed_selection] and capture.get('environment_changed') is (capture.get('selection') == fixed_selection), 'I require a successful settings-preserving capture selection.')
            if capture['selection'] == fixed_selection:
                check(re.fullmatch(r'[0-9a-f]{64}', capture.get('selected_assembler', {}).get('sha256', '')) is not None, 'I require the selected assembler identity.')
            check(capture['compiler_after']['configured'] == args.role and capture['compiler_after']['path'] == before['tools']['cc']['path'] and capture['compiler_after']['sha256'] == before['tools']['cc']['sha256'], 'I require the same selected compiler after capture provisioning.')
        probes = load('feature-probes.json')
        check([r['label'] for r in probes] == ['default', 'selected', 'header-before', 'header-after']
              and all(r['returncode'] == 0 for r in probes), 'I require all original macro probes.')
        summary = load('feature-probe-summary.json')
        check(probes[0]['posix'] == '200809L' and probes[1]['posix'] == '202405L' and
              probes[3]['posix'] == (probes[2]['posix'] or '200809L') and
              summary['header_before'] == probes[2]['posix'] and
              summary['expected_after'] == probes[3]['posix'] and
              summary['probes_are_preprocessing_only'] is True and
              summary['libc_version'] == before['libc_version'], 'I require correct macro observations.')
        for row in probes:
            check(row['argv'][0] == args.role and '-E' in row['argv'] and '-dM' in row['argv'], 'I require compiler preprocessing provenance.')
        exercised = before['libc_version'] is not None and probes[2]['posix'] == '202405L'
        check(summary['linux_202405_header_path_exercised'] == exercised,
              'I require an honest forced-header reproduction flag.')
        check(not before['qualification'] and not before['release_accepted'] and
              not after['qualification'] and not after['release_accepted'] and
              not after['complete_tool_or_sdk_closure'], 'I require the original bounded claims.')
        check(after['missing_prefixes'] == [] and len(after['roots']) == 6 and
              len(set(after['roots'])) == 6, 'I require six distinct original heap invocations.')
        roots = {n.split('/')[1] for n in names if n.startswith('heap-roots/')}
        check(roots == {Path(n).name for n in after['roots']}, 'I require exact retained roots.')
        known_top = {'before.json', 'after.json', 'executed-workflow.yml', 'feature-probe-summary.json', 'feature-probes.json', 'original-fixtures.log', 'provisioned-objects.json', 'tests.log'} | {t + '.log' for t in TARGETS} | {p + '.' + suffix for p in ['default', 'selected', 'header-before', 'header-after'] for suffix in ['stdout', 'stderr']} | ({'darwin-toolchain.json'} if darwin else {'linux-capture.json', 'linux-capture-identity.json'})
        check(all(n in known_top or any(n.startswith(p + '/') for p in ['heap-roots', 'selected-tools', 'provisioned-obj', 'images']) for n in names), 'I refuse unknown top-level packet members.')
        commands = 0
        heap_assertions = {}
        debug_companions = {}
        wrappers = set()
        direct_log = get('tests.log').decode()
        direct_roots = re.findall(r'I retain heap artifacts at (\S+)', direct_log)
        check(len(direct_roots) == 3 and len(set(direct_roots)) == 3 and re.search(r'^Ran 3 tests in [^\n]+\n\nOK$', direct_log, re.M), 'I require all three direct unittest cases.')
        for index, prefix in enumerate(PREFIXES):
            selected = after['roots_by_prefix'][prefix]
            check(len(selected) == 2 and all(Path(n).parent == Path(before['temporary_root'])
                  and Path(n).name.startswith(prefix) for n in selected), 'I require both original modes.')
            base = ['-std=c11', '-D_DEFAULT_SOURCE', '-O1', '-g', '-Wall', '-Wextra', '-Werror']
            if index != 0:
                base += ['-DNANO_RECORD_MAP_PRIVATE_RUNTIME']
            base += ['-DNANO_RECORD_ARRAY_PRIVATE_RUNTIME', '-DNANO_RECORD_MAP_PRIVATE_HEAP', '-Isrc']
            target = ['test-record-map-heap', 'test-record-map-string-heap',
                      'test-record-map-ordinary-heap'][index]
            log = get(target + '.log').decode()
            make_line = next(l for l in log.splitlines() if l.startswith('RECORD_ARRAY_VM_CC='))
            make_roots = re.findall(r'I retain heap artifacts at (\S+)', log)
            check(len(make_roots) == 1 and re.search(r'^Ran 1 test in [^\n]+\n\nOK$', log, re.M), 'I require the original Make unittest completion.')
            assignments = dict(s.split('=', 1) for s in shlex.split(make_line)[:2])
            check(assignments['RECORD_ARRAY_VM_CC'] == args.role,
                  'I require my Make-selected compiler.')
            make_flags = shlex.split(assignments['RECORD_ARRAY_VM_CFLAGS'])
            check(make_flags and '-DNDEBUG' not in make_flags and '-Werror' in make_flags and '-Isrc' in make_flags, 'I require original Make assertions.')
            modes = []
            for absolute in selected:
                root = 'heap-roots/' + Path(absolute).name + '/'
                stages = ['heap-build', 'heap_cycles-build', 'value-build', 'isa-build', 'harness-build', 'heap-run']
                expected_files = {'selection.json', 'heap-whitebox.c', 'heap', 'heap.o', 'heap_cycles.o', 'value.o', 'isa.o'} | {stage + '-' + suffix for stage in stages for suffix in ['command.txt', 'stdout.log', 'stderr.log', 'status.json']}
                found_files = {n.removeprefix(root) for n in names if n.startswith(root)}
                extras = found_files - expected_files
                allowed_debug = {'heap.dSYM/Contents/Info.plist', 'heap.dSYM/Contents/Resources/DWARF/heap', 'heap.dSYM/Contents/Resources/Relocations/aarch64/heap.yml'} if darwin else set()
                check(expected_files.issubset(found_files) and extras == allowed_debug, 'I require exact original root files and identified Darwin debug companions.')
                debug_companions[absolute] = sorted(extras)
                selection = load(root + 'selection.json')
                check(selection['cc'] == [args.role] and selection['providers'] == PROVIDERS,
                      'I require the original compiler and providers.')
                flags = selection['flags']
                check(flags in [base, make_flags + base], 'I require exact direct or Make flags.')
                mode = 'direct' if flags == base else 'make'
                modes.append(mode)
                check(absolute in (direct_roots if mode == 'direct' else make_roots), 'I require each root bound to its actual invocation log.')
                products = [absolute + '/' + Path(p).stem + '.o' for p in PROVIDERS]
                for source, product in zip(PROVIDERS, products):
                    stem = Path(source).stem
                    compiled = absolute + '/heap-whitebox.c' if stem == 'heap' else source
                    expected_argv = [args.role, *flags, '-DRA_ALLOC_WRAP', '-include',
                                     'tests/nanoisa/record_array_alloc.h', '-c', compiled, '-o', product]
                    check(shlex.split(get(root + stem + '-build-command.txt').decode()) == expected_argv,
                          'I require exact original provider argv.')
                    image(get(root + stem + '.o'), darwin, False)
                fixture = ['test_record_map_heap.c', 'test_record_map_string_heap.c',
                           'test_record_map_ordinary_heap.c'][index]
                expected_argv = [args.role, *flags, 'tests/nanovm/' + fixture,
                                 'tests/nanoisa/record_array_alloc.c', *products, '-lm', '-o', absolute + '/heap']
                check(shlex.split(get(root + 'harness-build-command.txt').decode()) == expected_argv and
                      shlex.split(get(root + 'heap-run-command.txt').decode()) == [absolute + '/heap'],
                      'I require exact original harness and runtime argv.')
                image(get(root + 'heap'), darwin, True)
                check(b'no VM dispatch or admission' in get(root + 'heap-run-stdout.log'),
                      'I require the original completed heap assertion marker.')
                marker = ['private heap assertions', 'STRING-value heap assertions', 'ordinary heap assertions'][index]
                heap_out = get(root + 'heap-run-stdout.log').decode()
                assertion_rows = re.findall(r'^I checked ([1-9]\d*) ' + re.escape(marker) + r'; no VM dispatch or admission\.', heap_out, re.M)
                check(len(assertion_rows) == 1, 'I require my exact positive fixture assertion count.')
                heap_assertions[absolute] = int(assertion_rows[0])
                wrapper = get(root + 'heap-whitebox.c').decode()
                first, rest = wrapper.split('\n', 1)
                check(first.startswith('#include ') and json.loads(first[9:]).endswith('/src/nanovm/heap.c')
                      and rest == 'bool test_shared_slot(const VmHashMap *m,NanoValue k,uint32_t *s,bool *f)'
                      '{return hm_find_slot(m,k,s,f);}\n', 'I require my original whitebox wrapper.')
                wrappers.add(json.loads(first[9:]))
                for stage in ['heap-build', 'heap_cycles-build', 'value-build', 'isa-build',
                              'harness-build', 'heap-run']:
                    status = load(root + stage + '-status.json')
                    check(status['launched'] is True and status['timeout'] is False and
                          status['returncode'] == 0 and status['leader_reaped'] is True and
                          status['group_disappeared'] is True and status['bound_seconds'] == 240 and
                          status['errors'] == [] and status['cleanup_signals'] == [], 'I require original successful supervised commands.')
                    get(root + stage + '-stdout.log'); get(root + stage + '-stderr.log')
                    commands += 1
            check(sorted(modes) == ['direct', 'make'], 'I require each original direct and Make mode once.')
        workspace = '/Users/runner/work/nanolang/nanolang' if darwin else '/home/runner/work/nanolang/nanolang'
        check(wrappers == {workspace + '/src/nanovm/heap.c'}, 'I require every wrapper to include the exact checked workspace source.')
        check(set(direct_roots).issubset(set(after['roots'])), 'I require the exact retained direct roots.')
        check(isinstance(after.get('images'), dict), 'I require my persistent image guards.')
        for name, row in after['images'].items():
            raw = get('images/' + Path(row['retained']).name)
            check(digest(raw) == row['sha256'] and row['nm_returncode'] == 0,
                  'I require retained fixture images and successful nm.')
            get('images/' + Path(row['retained']).name + '.nm')
            image(raw, darwin, not name.endswith('.o'))
        check(set(after['images']) == {'obj/test_env_symbol_index', 'obj/test_eval_record_fields',
                                      'obj/test_eval_bstring', 'obj/nanovm/value.o'},
              'I require all persistent original products.')
        checks = {'test-env-symbol-index': 'I preserve indexed symbol scope',
                  'test-eval': 'All eval tests passed!',
                  'test-eval-record-fields-sanitizers': '2000 actual record lookups',
                  'test-eval-bstring-sanitizers': 'I preserve interpreted binary payloads',
                  'test-nanovm': '=== Results:'}
        for target, marker in checks.items():
            check(marker in get(target + '.log').decode(), 'I require original fixture completion: ' + target)
        vm = re.findall(r'^=== Results: (\d+) passed, 0 failed, (\d+) total ===$', get('test-nanovm.log').decode(), re.M)
        check(len(vm) == 1 and int(vm[0][0]) > 0 and vm[0][0] == vm[0][1], 'I require the actual VM zero-failure summary.')
        check('src/eval/carrier_runtime.c' in get('test-eval-record-fields-sanitizers.log').decode() and re.search(rb'^[0-9a-fA-F]+ [Tt] _?env_carrier_enabled$', get('images/test_eval_record_fields.nm'), re.M) is not None, 'I require the production carrier predicate source and retained symbol.')
        expected_eval = re.findall(r'^\s+TEST\((\w+)\);', subprocess.check_output(['git', 'show', PRODUCT + ':tests/test_eval.c'], cwd=args.repo).decode(), re.M)
        actual_eval = re.findall(r'Testing (\w+)\.\.\.', get('test-eval.log').decode())
        check(len(expected_eval) == 134 and actual_eval == expected_eval, 'I require all original evaluator cases in order.')
        for target in ['test-eval-record-fields-sanitizers', 'test-eval-bstring-sanitizers']:
            log = get(target + '.log').decode()
            check('-UNDEBUG' in log and '-fsanitize=address,undefined' in log and
                  '-fno-sanitize-recover=all' in log and
                  ('ASAN_OPTIONS=detect_leaks=' + ('0' if darwin else '1')) in log,
                  'I require the original sanitizer and leak policy.')
        return {'accepted_component': True, 'accepted_release': False,
                'accepted_full_platform': False, 'source': PRODUCT, 'run': RUN,
                'role': args.role, 'job': job_id, 'artifact': meta['id'],
                'run_attempt': job['run_attempt'],
                'step_statuses': [{k: row[k] for k in ['name', 'status', 'conclusion']} for row in job['steps']],
                'vm_passed_and_total': int(vm[0][0]),
                'heap_assertions': heap_assertions, 'debug_companions': debug_companions,
                'debug_companions_identity_only': True,
                'required_hosted_workspace_assumption': workspace,
                'zip_bytes': meta['size_in_bytes'], 'zip_members': len(names),
                'zip_sha256': meta['digest'], 'member_manifest': members,
                'source_hashes_compared': len(actual), 'heap_modes': 6,
                'supervised_commands': commands,
                'linux_202405_header_path_exercised': exercised,
                'darwin_standalone_leak_check_enabled': False if darwin else None,
                'complete_tool_or_sdk_closure': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--role', choices=ROLES, required=True)
    for name in ['archive', 'metadata', 'job', 'repo', 'out']:
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    result = read(args)
    with args.out.open('x') as output:
        output.write(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'member_manifest'}))
