"""I independently bind recorded Tree data operations without executing artifacts."""
import hashlib
import json
from pathlib import Path
import subprocess

B = Path(__file__).resolve().parent
R = B.parents[4]
checks = []


def check(name, ok):
    if not ok:
        raise RuntimeError('I fail current Tree readback: ' + name)
    checks.append(dict(name=name, passed=True))


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def get(name):
    return json.loads((B / name).read_bytes())


def git_bytes(commit, path):
    return subprocess.run(['git', 'show', commit + ':' + str(path.relative_to(R))], cwd=R,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True).stdout


pins = get('current-tree-fd-source-pins.json')
base = pins['base_commit']
check('exact predecessor', base == 'ef22e3f963cf90274e31c5c2d5ec8cbde55e9b92')
check('29 pinned unchanged trusted inputs', len(pins['files']) == 29)
for name, row in pins['files'].items():
    raw = (B / name).read_bytes()
    check('current exact Git bytes ' + name, raw == git_bytes(base, B / name) and len(raw) == row['bytes'] and sha(raw) == row['sha256'])
for name in ('native_controller.py', 'controller_io.py', 'publication.py', 'observer_file.py',
             'check_reader_preparation.py', 'check_command_composition.py'):
    check('original producer/runtime/control unchanged ' + name, (B / name).read_bytes() == git_bytes(base, B / name))
check('Puck source unchanged', sha((R / 'src/module_builder.c').read_bytes()) == 'bb1485f6d941ee5357b8cb76c249e4bd6cbfca4545d6934048915c703c3325cc')
unchanged = subprocess.run(['git', 'diff', '--name-only', base, '--', 'src', 'src_nano', 'tests', 'Makefile.gnu'],
                           cwd=R, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True).stdout
check('production and original tests unchanged', unchanged == b'')
prior_raw = (B / 'command-composition-315.stdout.json').read_bytes()
check('prior pure result is original Git data', prior_raw == git_bytes(base, B / 'command-composition-315.stdout.json'))
prior = json.loads(prior_raw)['results']

review_kinds = ('current-tree-fd-design-1298', 'current-tree-fd-design-revised-1298',
                'current-tree-fd-implementation-1298', 'current-tree-fd-implementation-revised-1298')
for number, kind in enumerate(review_kinds):
    invocation = get(kind + '-invocation.json')
    review = get(kind + '-review.json')['structured_output']
    check('actual review verdict ' + kind, review['verdict'] == ('reject' if number in (0, 2) else 'approve'))
    if number in (1, 3):
        check('no remaining review blocker ' + kind, all(f['severity'] not in ('blocker', 'blocking') for f in review['findings']))
    check('restricted successful review ' + kind, invocation['exit_code'] == 0 and invocation['timed_out'] is False and
          invocation['restricted'] is True and invocation['tools'] == ['Read', 'Glob', 'Grep'] and invocation['mcp_servers'] == [] and
          invocation['nested_agents_allowed'] is False and invocation['source_edits_allowed'] is False)
    check('frozen review inputs ' + kind, invocation['sources_unchanged'] is True and invocation['source_before_sha256'] == invocation['source_after_sha256'])
    for path, digest in invocation['source_after_sha256'].items():
        actual = R / path
        if number == 0 and path == str((B / 'current-tree-fd-plan.md').relative_to(R)):
            actual = B / 'current-tree-fd-plan-v1-rejected.md'
        if path == 'docs/ROADMAP.md':
            actual = B / ('current-tree-fd-final-reviewed-roadmap.md' if number == 3 else 'current-tree-fd-reviewed-roadmap.md')
        if number == 2 and path == str((B / 'check_current_tree_fd.py').relative_to(R)):
            actual = B / 'current-tree-fd-before-review-corrections.py.txt'
        check('reviewed byte pin ' + kind + '/' + path, sha(actual.read_bytes()) == digest)
    check('review prompt pin ' + kind, sha((B / (kind + '-prompt.txt')).read_bytes()) == invocation['prompt_sha256'])

correction = get('current-tree-fd-review-corrections-delta.json')
raw = (B / 'check_current_tree_fd.py').read_bytes()
check('corrected harness pin', sha(raw) == correction['after_sha256'])
lines = raw.decode().splitlines(keepends=True)
for row in reversed(correction['operations']):
    check('exact correction inverse slice', lines[row['after_start']:row['after_end']] == row['after_lines'])
    lines[row['after_start']:row['after_end']] = row['before_lines']
check('complete rejected harness inverse', ''.join(lines).encode() == (B / correction['archive']).read_bytes() and sha(''.join(lines).encode()) == correction['before_sha256'])

delta = get('current-tree-fd-roadmap-delta.json')
roadmap = (R / 'docs/ROADMAP.md').read_bytes()
check('final roadmap pin', sha(roadmap) == delta['after_sha256'])
inverse = roadmap.decode()
for row in reversed(delta['replacements']):
    check('unique roadmap completion delta', inverse.count(row['after']) == 1)
    inverse = inverse.replace(row['after'], row['before'])
check('exact reviewed roadmap inverse', inverse.encode() == (B / 'current-tree-fd-final-reviewed-roadmap.md').read_bytes() and sha(inverse.encode()) == delta['before_sha256'])

replay = get('current-tree-fd-replay.json')
check('four complete modes', [row['label'] for row in replay['runs']] == ['315', '312', '315-opt', '312-opt'])
check('replay sources unchanged', replay['sources_unchanged'] is True and replay['source_before_sha256'] == replay['source_after_sha256'])
for name, digest in replay['source_after_sha256'].items():
    check('current replay pin ' + name, sha((B / name).read_bytes()) == digest)
normalized = []
for run in replay['runs']:
    label = run['label']
    raw = (B / run['stdout']).read_bytes()
    result = json.loads(raw)
    check('successful run ' + label, run['exit_code'] == 0 and not (B / run['stderr']).read_bytes() and sha(raw) == run['stdout_sha256'])
    check('isolated actual mode ' + label, all(flag in run['argv'] for flag in ('-I', '-S', '-B')) and ('-O' in run['argv']) == label.endswith('-opt'))
    check('actual interpreter and harness binding ' + label, run['interpreter']['optimize'] == int(label.endswith('-opt')) and
          run['interpreter']['version'].startswith(('3.15.' if label.startswith('315') else '3.12.')) and
          run['harness_sha256'] == sha((B / 'check_current_tree_fd.py').read_bytes()) and
          run['fixture_preflight']['volume_is_mountpoint'] is True and run['fixture_preflight']['require_nlink'] == 1)
    check('passing observed checks ' + label, result['count'] == run['count'] == len(result['checks']) and all(c['passed'] is True for c in result['checks']))
    check('frozen input manifest ' + label, result['source_pins_sha256'] == sha((B / 'current-tree-fd-source-pins.json').read_bytes()))
    true_names = ('tree_reader_fd_operations_over_synthetic_successor', 'synthetic_successor_materialized_in_devshm')
    for key in (*true_names, 'actual_producer_returns_checked', 'actual_producer_FD_qualification', 'source_host_or_native_authenticity',
                'artifact_code_executed', 'whole_main_approved', 'native_execution', 'release_accepted'):
        check('exact scope ' + label + '/' + key, result[key] is (key in true_names))
    check('two original variants ' + label, [v['variant'] for v in result['results']] == ['3.15.2', '3.12.3'])
    for number, summary in enumerate(result['results']):
        old = prior[number]
        records = {ref['path']: (ref['bytes'], ref['sha256']) for ref in old['references']}
        index = tuple((path, size, digest) for path, (size, digest) in sorted(records.items()))
        inventory_sha = sha(json.dumps(index, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False).encode())
        check('same prior pure inventory ' + label + '/' + str(number), summary['inventory_sha256'] == old['inventory_sha256'] == inventory_sha)
        spec = summary['budget']
        directories = {''}
        for path in records:
            directories.update('/'.join(path.split('/')[:i]) for i in range(1, len(path.split('/'))))
        unit = spec['unit']
        allocated = sum(((size + unit - 1) // unit) * unit for size, _ in records.values())
        check('independent projected budget ' + label + '/' + str(number), type(unit) is int and 0 < unit <= 1024**2 and
              spec['files'] == len(records) == 190 and spec['directories'] == len(directories) == 40 and
              spec['raw_bytes'] == sum(size for size, _ in records.values()) <= 320 * 1024**2 and
              spec['file_allocation_bytes'] == allocated and spec['required_bytes'] == allocated + 40 * unit + 8192 and
              spec['required_inodes'] == 190 + 40 + 1001)
        check('same descriptive facts ' + label + '/' + str(number), summary['references'] == len(old['references']) == 231 + number and
              summary['paths'] == len(old['referenced_paths']) == 190 and summary['untransported_sources'] == 1394 and
              summary['component_order'] == ['inputs', 'helper_resolutions', 'helper_commands', 'restoration', 'resources', 'provider', 'source'])
        check('all parent authority fields preserved ' + label + '/' + str(number),
              summary['authority_flags'] == {name: value for name, value in old.items() if type(value) is bool} and
              all(value is (name == 'partial_composition') for name, value in summary['authority_flags'].items()))
        check('all component authority fields preserved ' + label + '/' + str(number),
              summary['component_flags'] == {name: {key: value for key, value in component.items() if type(value) is bool} for name, component in old['components']})
    for fault in result['faults']:
        check('closed fault ' + label + '/' + fault['case'], fault['closed'] is True and fault['root_fd_present'] is False and
              fault['owned_fds'] == fault['iterators'] == 0)
        check('exact passed baseline ' + label + '/' + fault['case'], any(c['name'] == fault['positive_baseline'] and c['passed'] is True for c in result['checks']))
        names = [c['name'] for c in result['checks']]
        check('baseline precedes attributed fault ' + label + '/' + fault['case'],
              names.index(fault['positive_baseline']) < names.index('fault type/phase ' + fault['case']))
    expected_faults = {
        'small/after-index': ('read:packet', 'TreeRefusal', True),
        'small/after-read': ('verify', 'TreeRefusal', True),
        'small/short-limit': ('read:packet', 'TreeRefusal', True),
        'small/close-error': ('close', 'TreeRefusal', True),
        **{'small/' + mode: ('index', 'TreeRefusal', True) for mode in ('symlink', 'hardlink', 'fifo')},
        **{'3.15.2/' + name: ('composition', name, False) for name in ('RuntimeError', 'KeyboardInterrupt', 'SystemExit')},
        '3.15.2/late-mutation': ('verify', 'TreeRefusal', True),
    }
    targets = ('fixed-preparation/helpers/query_identity-build/command.json',
               'fixed-preparation/helpers/query_identity-build/manifest.json',
               'fixed-preparation/helpers/query_identity-build/capture/query-identity-build.stdout',
               'fixed-preparation/helpers/query_identity-build/capture/query-identity-build.stderr',
               'fixed-preparation/helpers/compiler-resource-resolution.json', 'fixed-preparation/helpers/query_identity')
    for variant in ('3.15.2', '3.12.3'):
        expected_faults[variant + '/extra-input'] = ('composition', 'CompositionRefusal', False)
        for target in targets:
            expected_faults[variant + '/before-index/' + target] = ('composition', 'CompositionRefusal', False)
    check('exact actual fault coverage ' + label,
          len(result['faults']) == len(expected_faults) == 25 and
          {f['case']: (f['phase'], f['error_type'], f['failed']) for f in result['faults']} == expected_faults)
    check('exact actual mutation count ' + label, len(result['mutation_clocks']) == 15)
    for clock in result['mutation_clocks']:
        check('actual mutation clock advanced ' + label + '/' + clock['case'], type(clock['before_ctime_ns']) is int and
              type(clock['after_ctime_ns']) is int and clock['after_ctime_ns'] > clock['before_ctime_ns'])
        del clock['before_ctime_ns'], clock['after_ctime_ns']
        clock['advanced'] = True
    normalized.append(json.dumps(result, sort_keys=True, separators=(',', ':')))
check('all semantic outputs identical except checked mutation timestamps', len(set(normalized)) == 1)
check('aggregate observations', replay['total_checks'] == sum(row['count'] for row in replay['runs']))
print(json.dumps(dict(kind='current_tree_fd_independent_source_data_readback', count=len(checks), checks=checks,
                     actual_producer_returns_checked=False, actual_producer_FD_qualification=False,
                     native_execution=False, whole_main_approved=False, release_accepted=False), sort_keys=True))
