"""I bind reported primitive correspondence without qualifying a native caller."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess

B = Path(__file__).resolve().parent
R = B.parents[4]
checks = []


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def get(name):
    return json.loads((B / name).read_bytes())


def check(name, ok):
    if not ok:
        raise RuntimeError('I fail capture bounds readback: ' + name)
    checks.append(dict(name=name, passed=True))


def git_bytes(base, path):
    return subprocess.run(['git', 'show', base + ':' + str(path.relative_to(R))], cwd=R,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True).stdout


delta = get('capture-bounds-delta.json')
raw = (B / 'native_controller.py').read_bytes()
old = (B / delta['archive']).read_bytes()
check('old source matches preceding Git', old == git_bytes(delta['base_commit'], B / 'native_controller.py') and sha(old) == delta['before_sha256'])
check('current source pin', sha(raw) == delta['after_sha256'])
inverse = raw.decode()
for row in reversed(delta['replacements']):
    check('unique source inverse row', inverse.count(row['after']) == 1)
    inverse = inverse.replace(row['after'], row['before'])
check('complete controller byte inverse', inverse.encode() == old)
before = {n.name: n for n in ast.parse(old).body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
after = {n.name: n for n in ast.parse(raw).body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
check('only the reference predicate changes', set(before) == set(after) and
      {name for name in before if ast.dump(before[name], include_attributes=False) != ast.dump(after[name], include_attributes=False)} == {'completed_capture_reference'})
pins = get('capture-bounds-source-pins.json')
check('exact forty-one sealed inputs', len(pins['files']) == 41)
for name, row in pins['files'].items():
    content = (B / name).read_bytes()
    check('trusted input byte pin ' + name, len(content) == row['bytes'] and sha(content) == row['sha256'])
    if name not in (delta['archive'], 'capture-bounds-original-countermodels.json'):
        check('preceding Git input preserved ' + name, content == git_bytes(delta['base_commit'], B / name))
counter = get('capture-bounds-original-countermodels.json')
check('original primitive mismatches preserved', counter['producer_sha256'] == sha(old) and len(counter['cases']) == 9 and
      all(row['producer_accepts'] is True and row['reader_accepts'] is (row['case'] == 'nominal') for row in counter['cases']) and
      counter['actual_published_file_failure'] is False and counter['actual_FD_qualification'] is False)
for name, digest in counter['reader_sha256'].items():
    check('original countermodel reader source ' + name, sha((B / (name + '.py')).read_bytes()) == digest)
for kind in ('capture-bounds-design-1298', 'capture-bounds-implementation-1298', 'capture-bounds-implementation-revised-1298'):
    invocation = get(kind + '-invocation.json')
    review = get(kind + '-review.json')['structured_output']
    rejected = kind == 'capture-bounds-implementation-1298'
    check('actual restricted review ' + kind, review['verdict'] == ('reject' if rejected else 'approve') and (rejected or all(f['severity'] not in ('blocker', 'blocking') for f in review['findings'])) and
          invocation['exit_code'] == 0 and invocation['timed_out'] is False and invocation['restricted'] is True and invocation['tools'] == ['Read', 'Glob', 'Grep'] and
          invocation['mcp_servers'] == [] and invocation['nested_agents_allowed'] is False and invocation['source_edits_allowed'] is False)
    check('review source unchanged ' + kind, invocation['sources_unchanged'] is True and invocation['source_before_sha256'] == invocation['source_after_sha256'])
    for path, digest in invocation['source_after_sha256'].items():
        selected = R / path
        if kind == 'capture-bounds-design-1298' and path == str((B / 'native_controller.py').relative_to(R)):
            selected = B / delta['archive']
        if path == 'docs/ROADMAP.md':
            selected = B / 'capture-bounds-reviewed-roadmap.md'
        if rejected and path == str((B / 'check_capture_bounds.py').relative_to(R)):
            selected = B / 'capture-bounds-before-review-fix.py.txt'
        if rejected and path == str((B / 'capture-bounds-source-pins.json').relative_to(R)):
            selected = B / 'capture-bounds-before-counter-pins.json'
        check('reviewed bytes ' + kind + '/' + path, sha(selected.read_bytes()) == digest)
    check('review prompt pin ' + kind, sha((B / (kind + '-prompt.txt')).read_bytes()) == invocation['prompt_sha256'])
fix = get('capture-bounds-control-fix-delta.json')
control_raw = (B / 'check_capture_bounds.py').read_bytes()
check('corrected focused control pin', sha(control_raw) == fix['after_sha256'])
lines = control_raw.decode().splitlines(keepends=True)
for row in reversed(fix['operations']):
    check('exact focused-control inverse slice', lines[row['start']:row['end']] == row['after'])
    lines[row['start']:row['end']] = row['before']
check('whole rejected focused-control inverse', ''.join(lines).encode() == (B / fix['archive']).read_bytes() and sha(''.join(lines).encode()) == fix['before_sha256'])
old_pins = get('capture-bounds-before-counter-pins.json')
check('old forty-pin epoch preserved', len(old_pins['files']) == 40 and
      {k: v for k, v in pins['files'].items() if k != 'capture-bounds-original-countermodels.json'} == old_pins['files'])
roadmap_delta = get('capture-bounds-roadmap-delta.json')
roadmap = (R / 'docs/ROADMAP.md').read_bytes()
check('roadmap current pin', sha(roadmap) == roadmap_delta['after_sha256'])
inverse = roadmap.decode()
for row in reversed(roadmap_delta['replacements']):
    check('unique roadmap inverse row', inverse.count(row['after']) == 1)
    inverse = inverse.replace(row['after'], row['before'])
check('exact reviewed roadmap inverse', inverse.encode() == (B / 'capture-bounds-reviewed-roadmap.md').read_bytes() and sha(inverse.encode()) == roadmap_delta['before_sha256'])
replay = get('capture-bounds-replay.json')
check('four isolated modes', [row['label'] for row in replay['runs']] == ['315', '312', '315-opt', '312-opt'])
check('frozen replay sources', replay['sources_unchanged'] is True and replay['source_before_sha256'] == replay['source_after_sha256'])
for name, digest in replay['source_after_sha256'].items():
    check('current replay input ' + name, sha((B / name).read_bytes()) == digest)
outputs = []
for run in replay['runs']:
    label = run['label']
    out = (B / run['stdout']).read_bytes()
    value = json.loads(out)
    outputs.append(sha(out))
    check('successful exact mode ' + label, run['exit_code'] == 0 and not (B / run['stderr']).read_bytes() and sha(out) == run['stdout_sha256'] and
          all(flag in run['argv'] for flag in ('-I', '-S', '-B')) and ('-O' in run['argv']) == label.endswith('-opt'))
    check('all focused checks pass ' + label, value['count'] == run['count'] == len(value['checks']) and all(row['passed'] is True for row in value['checks']))
    check('source/delta/pin bindings ' + label, value['source_sha256'] == sha(raw) and value['delta_sha256'] == sha((B / 'capture-bounds-delta.json').read_bytes()) and
          value['source_pins_sha256'] == sha((B / 'capture-bounds-source-pins.json').read_bytes()))
    check('exact historical parent epoch ' + label, value['historical_parent_checks'] == 1638 and value['historical_nested_checks'] == 2714 and
          value['historical_parent_stdout_sha256'] == sha((B / 'parent-custody-315.stdout.json').read_bytes()))
    check('normal references and current model assertions ' + label, value['normal_reference_count'] == 22 and value['current_model_callback_checks'] == len(value['current_model_callback_results']) and
          all(row['passed'] is True for row in value['current_model_callback_results']))
    names = {row['case'] for row in value['cases']}
    required = {'nominal', 'root-level path', 'path and temporary exact4096', 'path/one-over4096', 'temporary_path/one-over4096',
                'temporary suffix/0', 'temporary suffix/1', 'temporary suffix/200', 'temporary suffix/201', 'wrong temporary parent',
                'wrong temporary prefix', 'printable canonical path remains accepted', 'reader expected destination remains independent',
                'path equals temporary parity only'}
    for field in ('path', 'temporary_path'):
        required.update(field + '/' + item for item in ('relative', 'root-only', 'empty', 'trailing', 'double-slash', 'dot', 'dotdot', 'NUL', 'LF', 'DEL', 'C1', 'nonASCII', 'bytes', 'None', 'bool', 'subclass'))
    for field in ('device', 'inode'):
        required.update(field + '/' + item for item in ('zero', 'one', 'maximum', 'overflow', 'negative', 'bool', 'float', 'str', 'subclass'))
    for role in ('owner', 'command', 'resource'):
        required.update(role + ' bytes/' + item for item in ('one', 'maximum', 'one-over', 'zero', 'negative', 'bool', 'float', 'subclass'))
    required.update('limit/' + item for item in ('one', 'maximum', 'one-over', 'zero', 'negative', 'bool', 'float', 'str', 'subclass'))
    required.update('existing check precedence/' + item for item in ('keys', 'status', 'numbers', 'text'))
    for field in ('path', 'temporary_path'):
        required.update((field + '/legacy-maximum8192', field + '/legacy-one-over8193'))
    check('complete primitive boundary coverage ' + label, len(value['cases']) == len(names) == 144 and required <= names)
    for row in value['cases']:
        check('explicit primitive expectation ' + label + '/' + row['case'], row['producer'] is row['expected_producer'] and row['reader'] is row['expected_reader'])
        check('no old-domain expansion ' + label + '/' + row['case'], not row['producer'] or row['old_producer'])
        if not row['old_producer']:
            check('legacy diagnostics unchanged ' + label + '/' + row['case'], (row['producer_error'], row['producer_message']) == (row['old_error'], row['old_message']))
    tightened = set()
    for field in ('path', 'temporary_path'):
        tightened.update(field + '/' + item for item in ('relative', 'root-only', 'trailing', 'double-slash', 'dot', 'dotdot', 'NUL', 'LF', 'DEL', 'C1', 'nonASCII', 'one-over4096', 'legacy-maximum8192'))
    tightened.update(('temporary suffix/0', 'temporary suffix/201', 'temporary grammar/bad$', 'temporary grammar/bad.',
                      'temporary grammar/bad space', 'temporary grammar/é', 'wrong temporary parent', 'wrong temporary prefix', 'limit/one-over'))
    check('exact intended old-domain narrowing ' + label, {row['case'] for row in value['cases'] if row['old_producer'] and not row['producer']} == tightened)
    mismatch = [row for row in value['cases'] if row['producer'] != row['reader']]
    check('only declared caller mismatch remains ' + label, len(mismatch) == 1 and mismatch[0]['case'] == 'reader expected destination remains independent' and
          mismatch[0]['producer'] is True and mismatch[0]['reader'] is False)
    check('all eighteen fatal routes checked ' + label, len(value['routes']) == 18 and
          {(row['role'], row['corruption'], row['route']) for row in value['routes']} == {(role, corruption, route) for role in ('owner', 'command', 'resource') for corruption in ('canonical', 'temporary') for route in ('public', 'readback', 'prepare')} and
          all(row['error_type'] == ('DependencyRefusal' if row['corruption'] == 'canonical' else 'Refusal') and row['returned'] is False and row['later_work'] is False for row in value['routes']))
    check('original countermodels reexecuted ' + label, len(value['counter_replays']) == 9 and
          {r['case'] for r in value['counter_replays']} == {r['case'] for r in counter['cases']} and
          all(r['old_producer'] is True and r['current_producer'] is (r['case'] == 'nominal') and r['reader'] is (r['case'] == 'nominal') for r in value['counter_replays']))
    check('actual predicate correspondence only ' + label, value['conditional_primitive_correspondence_checked'] is True and value['actual_current_predicate_AST'] is True)
    for key in ('actual_destination_binding_checked', 'full_JSON_or_Tree_namespace_checked', 'actual_producer_returns_checked', 'actual_FD_qualification', 'native_execution', 'whole_main_approved', 'release_accepted'):
        check('authority remains unqualified ' + label + '/' + key, value[key] is False)
check('all four outputs byte-identical', len(set(outputs)) == 1)
check('focused count total', replay['total_checks'] == sum(run['count'] for run in replay['runs']))
check('Puck source unchanged', sha((R / 'src/module_builder.c').read_bytes()) == 'bb1485f6d941ee5357b8cb76c249e4bd6cbfca4545d6934048915c703c3325cc')
print(json.dumps(dict(kind='capture_reference_bounds_independent_readback', count=len(checks), checks=checks,
                     actual_destination_binding_checked=False, actual_FD_qualification=False,
                     native_execution=False, whole_main_approved=False, release_accepted=False), sort_keys=True))
