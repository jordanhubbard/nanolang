"""I bind parent-custody source, historical assertions, current cases and reviews."""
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
        raise RuntimeError('I fail parent custody readback: ' + name)
    checks.append(dict(name=name, passed=True))


delta = get('parent-custody-delta.json')
raw = (B / 'native_controller.py').read_bytes()
old = (B / delta['archive']).read_bytes()
original = subprocess.run(['git', 'show', delta['base_commit'] + ':' + str((B / 'native_controller.py').relative_to(R))],
                          cwd=R, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True).stdout
check('exact preceding Git source', old == original and sha(old) == delta['before_sha256'])
check('exact current source', sha(raw) == delta['after_sha256'])
inverse = raw.decode()
for row in reversed(delta['replacements']):
    check('unique inverse row', inverse.count(row['after']) == 1)
    inverse = inverse.replace(row['after'], row['before'])
check('whole byte inverse', inverse.encode() == old)
pins = get('parent-custody-source-pins.json')
for name, row in pins['files'].items():
    content = (B / name).read_bytes()
    if name != delta['archive']:
        git = subprocess.run(['git', 'show', delta['base_commit'] + ':' + str((B / name).relative_to(R))],
                             cwd=R, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True).stdout
        check('original trusted source/control bytes ' + name, content == git)
    check('sealed byte pin ' + name, len(content) == row['bytes'] and sha(content) == row['sha256'])
old_defs = {n.name: n for n in ast.parse(old).body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
new_defs = {n.name: n for n in ast.parse(raw).body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
check('only prepare definition changed', set(old_defs) == set(new_defs) and
      {name for name in old_defs if ast.dump(old_defs[name], include_attributes=False) != ast.dump(new_defs[name], include_attributes=False)} == {'prepare'})
old_try = next(n for n in old_defs['prepare'].body if isinstance(n, ast.Try))
new_try = next(n for n in new_defs['prepare'].body if isinstance(n, ast.Try))
check('successful try body unchanged', ast.dump(ast.Module(body=old_try.body, type_ignores=[]), include_attributes=False) ==
      ast.dump(ast.Module(body=new_try.body, type_ignores=[]), include_attributes=False))
normal = new_try.handlers[0].body[0].body[0]
check('detailed failure schema unchanged', ast.dump(normal, include_attributes=False) == ast.dump(old_try.handlers[0].body[0], include_attributes=False))
counter = get('parent-custody-original-countermodels.json')
check('retained original failures are not acceptance', counter['source_sha256'] == sha(old) and len(counter['cases']) == 2 and
      all(row['reporting_error_replaced_primary'] is True and row['original_primary_preserved'] is False for row in counter['cases']))
order_roadmap = get('parent-custody-order-roadmap-delta.json')
reviewed_roadmap = (B / 'parent-custody-reviewed-roadmap.md').read_bytes()
check('original reviewed roadmap pin', sha(reviewed_roadmap) == order_roadmap['before_sha256'])
check('unique order follow-up roadmap insertion', reviewed_roadmap.decode().count(order_roadmap['before']) == 1)
ordered_roadmap = reviewed_roadmap.decode().replace(order_roadmap['before'], order_roadmap['after']).encode()
check('ordered review roadmap pin', sha(ordered_roadmap) == order_roadmap['after_sha256'])
for kind in ('parent-custody-design-1298', 'parent-custody-implementation-1298', 'parent-custody-implementation-revised-1298', 'parent-custody-report-order-1298'):
    invocation = get(kind + '-invocation.json')
    review = get(kind + '-review.json')['structured_output']
    rejected = kind == 'parent-custody-implementation-1298'
    check('actual restricted review ' + kind, review['verdict'] == ('reject' if rejected else 'approve') and (rejected or all(f['severity'] not in ('blocker', 'blocking') for f in review['findings'])) and
          invocation['exit_code'] == 0 and invocation['timed_out'] is False and invocation['restricted'] is True and invocation['tools'] == ['Read', 'Glob', 'Grep'] and
          invocation['mcp_servers'] == [] and invocation['nested_agents_allowed'] is False and invocation['source_edits_allowed'] is False)
    check('review sources frozen ' + kind, invocation['sources_unchanged'] is True and invocation['source_before_sha256'] == invocation['source_after_sha256'])
    for path, digest in invocation['source_after_sha256'].items():
        selected = R / path
        if kind == 'parent-custody-design-1298' and path == str((B / 'native_controller.py').relative_to(R)):
            selected = B / delta['archive']
        if path == 'docs/ROADMAP.md':
            selected = B / 'parent-custody-reviewed-roadmap.md'
        if rejected and path == str((B / 'check_parent_custody.py').relative_to(R)):
            selected = B / 'parent-custody-before-map-fix.py.txt'
        if kind == 'parent-custody-implementation-revised-1298' and path == str((B / 'check_parent_custody.py').relative_to(R)):
            selected = B / 'parent-custody-before-order-fix.py.txt'
        content = ordered_roadmap if kind == 'parent-custody-report-order-1298' and path == 'docs/ROADMAP.md' else selected.read_bytes()
        check('review byte pin ' + kind + '/' + path, sha(content) == digest)
    check('review prompt pin ' + kind, sha((B / (kind + '-prompt.txt')).read_bytes()) == invocation['prompt_sha256'])
fix = get('parent-custody-control-fix-delta.json')
control = (B / 'check_parent_custody.py').read_bytes()
order = get('parent-custody-order-delta.json')
check('current deterministic control pin', sha(control) == order['after_sha256'] and control.decode().count(order['after']) == 1)
control = control.decode().replace(order['after'], order['before']).encode()
check('exact pre-ordering control inverse', control == (B / order['archive']).read_bytes() and sha(control) == order['before_sha256'] == fix['after_sha256'])
lines = control.decode().splitlines(keepends=True)
for row in reversed(fix['operations']):
    check('control fix inverse slice', lines[row['start']:row['end']] == row['after'])
    lines[row['start']:row['end']] = row['before']
check('whole rejected control inverse', ''.join(lines).encode() == (B / fix['archive']).read_bytes() and sha(''.join(lines).encode()) == fix['before_sha256'])
audit = get('parent-custody-historical-mode-audit.json')
check('historical four-mode invariance audit', audit['all_outputs_identical'] is True and len(audit['rows']) == 4)
for row in audit['rows']:
    check('retained original stdout ' + row['label'], sha((B / row['stdout']).read_bytes()) == row['sha256'] == sha((B / 'producer-hardening-315.stdout.json').read_bytes()) and row['checks'] == 2714)
roadmap_delta = get('parent-custody-roadmap-delta.json')
roadmap = (R / 'docs/ROADMAP.md').read_bytes()
check('current roadmap pin', sha(roadmap) == roadmap_delta['after_sha256'])
inverse = roadmap.decode()
for row in reversed(roadmap_delta['replacements']):
    check('unique roadmap inverse row', inverse.count(row['after']) == 1)
    inverse = inverse.replace(row['after'], row['before'])
check('reviewed roadmap inverse', inverse.encode() == ordered_roadmap and sha(inverse.encode()) == roadmap_delta['before_sha256'])
initial_root = B / 'parent-custody-initial-run'
initial = json.loads((initial_root / 'parent-custody-replay.json').read_bytes())
check('initial passing source epoch retained', initial['sources_unchanged'] is True and initial['source_before_sha256'] == initial['source_after_sha256'] and
      initial['source_after_sha256']['check_parent_custody.py'] == order['before_sha256'])
initial_normalized = []
for run in initial['runs']:
    content = (initial_root / run['stdout']).read_bytes()
    result = json.loads(content)
    check('initial passing output retained ' + run['label'], run['exit_code'] == 0 and sha(content) == run['stdout_sha256'] and
          not (initial_root / run['stderr']).read_bytes() and result['count'] == 1638 and all(c['passed'] is True for c in result['checks']))
    result['checks'] = sorted(result['checks'], key=lambda row: row['name'])
    initial_normalized.append(json.dumps(result, sort_keys=True))
check('initial difference is assertion order only', len(initial['runs']) == 4 and len(set(initial_normalized)) == 1)
replay = get('parent-custody-replay.json')
check('four isolated modes', [row['label'] for row in replay['runs']] == ['315', '312', '315-opt', '312-opt'])
check('replay sources frozen', replay['sources_unchanged'] is True and replay['source_before_sha256'] == replay['source_after_sha256'])
for name, digest in replay['source_after_sha256'].items():
    check('current replay byte pin ' + name, sha((B / name).read_bytes()) == digest)
outputs = []
for run in replay['runs']:
    label = run['label']
    out = (B / run['stdout']).read_bytes()
    result = json.loads(out)
    outputs.append(sha(out))
    check('successful exact run ' + label, run['exit_code'] == 0 and run['stdout_sha256'] == sha(out) and not (B / run['stderr']).read_bytes())
    check('isolated optimization mode ' + label, all(flag in run['argv'] for flag in ('-I', '-S', '-B')) and ('-O' in run['argv']) == label.endswith('-opt'))
    check('passing focused assertions ' + label, result['count'] == run['count'] == len(result['checks']) and all(row['passed'] is True for row in result['checks']))
    check('historical prefix is separate and exact ' + label, result['historical_prefix_checks'] == 2714 and result['historical_prefix_stdout_sha256'] == sha((B / 'producer-hardening-315.stdout.json').read_bytes()))
    check('actual current AST and frozen sources ' + label, result['actual_current_prepare_AST'] is True and result['actual_exception_class_AST_with_modeled_owner'] is True and
          result['source_sha256'] == sha(raw) and result['source_pins_sha256'] == sha((B / 'parent-custody-source-pins.json').read_bytes()))
    check('delta and protected C input binding ' + label, result['delta_sha256'] == sha((B / 'parent-custody-delta.json').read_bytes()) and
          result['puck_sha256'] == 'bb1485f6d941ee5357b8cb76c249e4bd6cbfca4545d6934048915c703c3325cc')
    check('all current callback assertions pass ' + label, result['current_model_callback_checks'] == len(result['current_model_callback_results']) and
          all(row['passed'] is True for row in result['current_model_callback_results']))
    expected = {(p, s, e) for p in ('RuntimeError', 'KeyboardInterrupt', 'SystemExit', 'MemoryError', 'ControllerInterrupted', 'UnclosedOwnership')
                for s in ('output', 'restored', 'nested', 'deepcopy', 'first-scan', 'published-scan', 'slot-get', 'command-call', 'attachment', 'fallback-denied', 'stale-denied')
                for e in ('RuntimeError', 'KeyboardInterrupt', 'SystemExit', 'MemoryError')}
    check('complete 264-case reporting matrix ' + label, len(result['cases']) == len(expected) == 264 and
          {(row['primary'], row['site'], row['secondary']) for row in result['cases']} == expected and
          all(row['primary_identity'] is True and row['origin_preserved'] is True and row['later_launch'] is False for row in result['cases']))
    for key in ('actual_owner_or_Popen', 'actual_FD_qualification', 'native_execution', 'whole_main_approved', 'release_accepted'):
        check('no advanced execution authority ' + label + '/' + key, result[key] is False)
    matching = dict(result)
    matching['checks'] = sorted(result['checks'], key=lambda row: row['name'])
    check('initial values and assertion rows preserved exactly ' + label, json.dumps(matching, sort_keys=True) == initial_normalized[0])
check('all four outputs identical', len(set(outputs)) == 1)
check('focused observations summed correctly', replay['total_checks'] == sum(row['count'] for row in replay['runs']))
check('Puck source unchanged', sha((R / 'src/module_builder.c').read_bytes()) == 'bb1485f6d941ee5357b8cb76c249e4bd6cbfca4545d6934048915c703c3325cc')
print(json.dumps(dict(kind='parent_custody_independent_source_model_readback', count=len(checks), checks=checks,
                     actual_FD_qualification=False, actual_producer_returns_checked=False, native_execution=False,
                     whole_main_approved=False, release_accepted=False), sort_keys=True))
