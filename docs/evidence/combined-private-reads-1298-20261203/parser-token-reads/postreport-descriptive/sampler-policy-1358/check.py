"""I run only reviewed pure sampler-policy controls, never the native candidate."""

import ast
import copy
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import types

D = Path(__file__).resolve().parent
B = D.parent
R = Path.cwd()
K = 'sampler1358-complete'
ROWS = []


def need(value, message):
    if not value:
        raise RuntimeError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def pins(before):
    for name, digest in before.items():
        h = hashlib.sha256()
        with (R / name).open('rb') as stream:
            while block := stream.read(65536):
                h.update(block)
        need(h.hexdigest() == digest, 'I require every exact approved focused input.')


def admission():
    raw = (B / (K + '-invocation.json')).read_bytes()
    inv = json.loads(raw)
    review_raw = (B / (K + '-review.json')).read_bytes()
    review = json.loads(review_raw)['structured_output']
    prompt = (B / (K + '-prompt.txt')).read_bytes()
    need(inv['kind'] == K and inv['exit_code'] == 0 and not inv['timed_out'] and
         inv['seconds'] < 900 and inv['sources_unchanged'] is True and
         inv['source_before_sha256'] == inv['source_after_sha256'] and
         inv['tools'] == ['Read', 'Glob', 'Grep'] and inv['restricted'] is True and
         inv['mcp_servers'] == [] and inv['nested_agents_allowed'] is False and
         inv['source_edits_allowed'] is False, 'I require actual focused COMPLETE custody.')
    need(sha(review_raw) == inv['review_sha256'] and sha(prompt) == inv['prompt_sha256'] and
         review['verdict'] == 'approve' and
         review['scope'] == 'sampler row policy focused controls' and
         all(f['severity'].lower() in ('low', 'info', 'advisory')
             for f in review['findings']), 'I require actual focused execution approval.')
    before = inv['source_before_sha256']
    pins(before)
    config = json.loads((D / 'focused-inputs.json').read_bytes())
    need(len(sys.argv) == 2, 'I require one fixed mode.')
    mode = next(m for m in config['modes'] if m['name'] == sys.argv[1])
    interpreter = config['interpreters'][mode['version']]
    need(sys.executable == mode['executable'] == interpreter['executable'] and
         sys.version == interpreter['sys_version'] and
         sha(Path(sys.executable).read_bytes()) == interpreter['executable_sha256'],
         'I require the exact approved interpreter.')
    need(sys.flags.isolated == sys.flags.no_site == sys.flags.no_user_site ==
         sys.flags.ignore_environment == sys.flags.dont_write_bytecode ==
         sys.flags.safe_path == 1 and sys.flags.optimize == int(mode['optimized']),
         'I require the original isolated normal or optimized mode.')
    return before, mode, sha(raw)


def load(name, path):
    need(name not in sys.modules, 'I require a fresh private pure module.')
    raw = path.read_bytes()
    module = types.ModuleType(name)
    module.__file__ = str(path)
    sys.modules[name] = module
    exec(compile(raw, str(path), 'exec', dont_inherit=True,
                 optimize=sys.flags.optimize), vars(module))
    return module


def error(action):
    try:
        action()
    except BaseException as caught:
        return caught
    raise RuntimeError('I require the named focused refusal.')


def check(name, value, **observations):
    need(value, 'I fail my focused control: ' + name)
    ROWS.append(dict(name=name, passed=True, **observations))


def fixture(control):
    forced = control == 'forced'
    action = dict(reason='I exercise owned sampler timeout cleanup.', group=True,
                  monotonic_ns=50, call_completed=True)
    private = dict(label='sample', pid=11, owned_session=True,
                   cleanup_decided=forced, reap_after_finalizers=True)
    row = dict(label='sample', pid=11, returncode=-9 if forced else 0,
               forced_actions=[action] if forced else [],
               exit_observation=dict(forced_cleanup=forced, exit_refusals=[]))
    status = dict(kind={'live': 'owned_sampler_status_v1',
                        'alarm': 'death_control_sampler_v1',
                        'forced': 'forced_control_sampler_v1'}[control],
                  clock='CLOCK_MONOTONIC', label='sample', sampler_pid=11,
                  target_pid=12, returncode=row['returncode'], forced_cleanup=forced)
    if forced:
        status['forced_actions'] = copy.deepcopy(row['forced_actions'])
    else:
        status['normal_exit'] = True
    return private, row, status


def refusal(name, module, action, reason):
    caught = error(action)
    check(name, type(caught) is module.PolicyRefusal and caught.reason == reason and
          caught.args == (('I refuse my retained sampler row policy.' if
                           module.__name__.endswith('producer') else
                           'I refuse my reported sampler policy relation.'),),
          exact_reason=reason)


def variant(module, function, before, after):
    raw = Path(module.__file__).read_text()
    node = next(n for n in ast.parse(raw).body
                if isinstance(n, ast.FunctionDef) and n.name == function)
    source = ast.get_source_segment(raw, node)
    need(source.count(before) == 1, 'I require one attributed guard edit.')
    changed = source.replace(before, after)
    need(changed.replace(after, before, 1) == source, 'I require an exact guard inverse.')
    code = compile(changed, module.__file__, 'exec', dont_inherit=True,
                   optimize=sys.flags.optimize)
    body = next(c for c in code.co_consts if type(c) is types.CodeType and
                c.co_name == function)
    original = getattr(module, function)
    need(body.co_freevars == original.__code__.co_freevars == (),
         'I retain the exact closure shape.')
    return types.FunctionType(body, vars(module), function, original.__defaults__), dict(
        function=function, before=before, after=after, inverse_checked=True,
        original_source_sha256=sha(source.encode()),
        variant_source_sha256=sha(changed.encode()))


def controls(producer, reader):
    fields = ('schema', 'label', 'pid', 'owned_session', 'cleanup_decided',
              'reap_after_finalizers')
    for control in ('live', 'alarm', 'forced'):
        private, row, status = fixture(control)
        capsule = producer.capture(private)
        result = reader.verify(control, capsule, row, status)
        check(control + ' reported relation', set(capsule) == set(fields) and
              result.reported_sampler_policy_consistent is True and
              result.pid == 11 and result.control == control and
              all(getattr(result, k) is False for k in (
                  'owner_stream_schema_verified', 'full_status_schema_verified',
                  'source_host_authenticated', 'clock_authenticated', 'native_execution',
                  'independent_full_reader_checked', 'whole_main_approved', 'release_accepted')),
              partial_fixture_only=True, native_policy_authenticated=False)
        check(control + ' unchanged cached copy',
              producer.verify_unchanged(capsule, private) is None)
        caught = error(lambda: setattr(result, 'pid', 22))
        check(control + ' immutable result', type(caught) is dataclasses.FrozenInstanceError)
        private['cleanup_decided'] = not private['cleanup_decided']
        check(control + ' fresh primitive snapshot',
              capsule['cleanup_decided'] is (control == 'forced'))
        refusal(control + ' cached mutation', producer,
                lambda: producer.verify_unchanged(capsule, private), 'changed_cached_policy')

    private, row, status = fixture('live')
    for value in (None, []):
        refusal('producer row type ' + repr(value), producer,
                lambda: producer.capture(value), 'row_type')
        refusal('reader capsule type ' + repr(value), reader,
                lambda: reader.verify('live', value, row, status), 'capsule_schema')
        refusal('reader row type ' + repr(value), reader,
                lambda: reader.verify('live', producer.capture(private), value, status),
                'row_schema')
        refusal('reader status type ' + repr(value), reader,
                lambda: reader.verify('live', producer.capture(private), row, value),
                'status_schema')
    for key in ('label', 'pid', 'owned_session', 'cleanup_decided', 'reap_after_finalizers'):
        bad = dict(private)
        del bad[key]
        refusal('producer missing ' + key, producer, lambda: producer.capture(bad), 'row_fields')
    for key in fields:
        bad = producer.capture(private)
        del bad[key]
        refusal('reader missing ' + key, reader,
                lambda: reader.verify('live', bad, row, status), 'capsule_schema')
        refusal('producer snapshot missing ' + key, producer,
                lambda: producer.verify_unchanged(bad, private), 'capsule_schema')
    for source, keys, reason in (
        ('row', ('label', 'pid', 'returncode', 'forced_actions', 'exit_observation'),
         'row_schema'),
        ('status', ('kind', 'clock', 'label', 'sampler_pid', 'target_pid',
                    'returncode', 'forced_cleanup'), 'status_schema')):
        for key in keys:
            bad_row, bad_status = copy.deepcopy(row), copy.deepcopy(status)
            del (bad_row if source == 'row' else bad_status)[key]
            refusal(source + ' missing ' + key, reader, lambda: reader.verify(
                'live', producer.capture(private), bad_row, bad_status), reason)
    bad = dict(producer.capture(private), foreign=True)
    refusal('reader extra key', reader, lambda: reader.verify('live', bad, row, status),
            'capsule_schema')
    for value in (True, False, 0, 2, None, '1'):
        bad = dict(producer.capture(private), schema=value)
        refusal('reader schema ' + repr(value), reader,
                lambda: reader.verify('live', bad, row, status), 'schema_version')
    for value in (0, -1, True, 2**31, 1.0, '11', None):
        bad = dict(private, pid=value)
        refusal('producer pid ' + repr(value), producer,
                lambda: producer.capture(bad), 'pid')
        bad = dict(producer.capture(private), pid=value)
        refusal('reader pid ' + repr(value), reader,
                lambda: reader.verify('live', bad, row, status), 'capsule_pid')
    for key in ('owned_session', 'cleanup_decided', 'reap_after_finalizers'):
        for value in (0, 1, None):
            bad = dict(private, **{key: value})
            refusal('producer flag ' + key + repr(value), producer,
                    lambda: producer.capture(bad), 'flag_types')
            bad = dict(producer.capture(private), **{key: value})
            refusal('reader flag ' + key + repr(value), reader,
                    lambda: reader.verify('live', bad, row, status), 'flag_types')
    for value in ('foreign', '', 1, None):
        bad = dict(private, label=value)
        refusal('producer label ' + repr(value), producer,
                lambda: producer.capture(bad), 'label')
        bad = dict(producer.capture(private), label=value)
        refusal('reader label ' + repr(value), reader,
                lambda: reader.verify('live', bad, row, status), 'label')
    for control in ('wrong-parent', 'nonfatal', 'held-writer', '', None):
        refusal('non sampler ' + repr(control), reader,
                lambda: reader.verify(control, producer.capture(private), row, status), 'control')
    for control in ('live', 'alarm', 'forced'):
        pr, rw, st = fixture(control)
        for key, reason in (('owned_session', 'owned_session'),
                            ('reap_after_finalizers', 'finalizer_policy'),
                            ('cleanup_decided', 'cleanup_policy')):
            bad = producer.capture(pr)
            bad[key] = not bad[key]
            refusal(control + ' wrong policy ' + key, reader,
                    lambda: reader.verify(control, bad, rw, st), reason)
    for source, field, reason in (('row', 'pid', 'row_pid'),
                                  ('status', 'sampler_pid', 'status_pid'),
                                  ('status', 'target_pid', 'target_pid')):
        for value in (True, 0, '11'):
            bad_row, bad_status = copy.deepcopy(row), copy.deepcopy(status)
            (bad_row if source == 'row' else bad_status)[field] = value
            refusal(source + ' typed ' + field + repr(value), reader,
                    lambda: reader.verify('live', producer.capture(private),
                                          bad_row, bad_status), reason)
    for label, mutate, reason in (
        ('identity', lambda r, s: r.update(pid=22), 'identity'),
        ('target collision', lambda r, s: s.update(target_pid=11), 'target_collision'),
        ('wrong kind', lambda r, s: s.update(kind='foreign'), 'status_identity'),
        ('wrong clock', lambda r, s: s.update(clock='foreign'), 'status_identity'),
        ('exit bool-as-int', lambda r, s: r['exit_observation'].update(forced_cleanup=0),
         'forced_cleanup'),
        ('exit refusal', lambda r, s: r['exit_observation'].update(exit_refusals=['fault']),
         'exit_refusals'),
        ('returncode bool-as-int', lambda r, s: s.update(returncode=False),
         'returncode_binding'),
        ('normal flag bool-as-int', lambda r, s: s.update(normal_exit=1), 'natural_exit'),
        ('natural nonzero', lambda r, s: (r.update(returncode=1), s.update(returncode=1)),
         'natural_returncode'),
        ('row label', lambda r, s: r.update(label='foreign'), 'row_status_label'),
        ('status label', lambda r, s: s.update(label=1), 'row_status_label'),
        ('exit schema', lambda r, s: r.update(exit_observation=None), 'exit_schema'),
        ('missing exit flag', lambda r, s: r['exit_observation'].pop('forced_cleanup'),
         'exit_schema'),
        ('missing exit refusals', lambda r, s: r['exit_observation'].pop('exit_refusals'),
         'exit_schema'),
        ('untyped action list', lambda r, s: r.update(forced_actions=None), 'action_list'),
        ('unexpected natural action', lambda r, s: r.update(forced_actions=[{}]),
         'natural_actions')):
        _, bad_row, bad_status = fixture('live')
        mutate(bad_row, bad_status)
        refusal(label, reader, lambda: reader.verify(
            'live', producer.capture(private), bad_row, bad_status), reason)
    for label, mutate, reason in (
        ('missing action', lambda r, s: r.update(forced_actions=[]), 'forced_action_count'),
        ('unowned action', lambda r, s: r['forced_actions'][0].update(group=False),
         'action_policy'),
        ('action time bool-as-int', lambda r, s: r['forced_actions'][0].update(monotonic_ns=True),
         'action_policy'),
        ('different status action', lambda r, s: s['forced_actions'][0].update(monotonic_ns=51),
         'action_binding'),
        ('wrong forced return', lambda r, s: (r.update(returncode=-15),
                                             s.update(returncode=-15)), 'forced_returncode'),
        ('untyped status actions', lambda r, s: s.update(forced_actions=None),
         'forced_action_count'),
        ('untyped action', lambda r, s: r.update(forced_actions=[None]), 'action_schema'),
        ('action extra key', lambda r, s: r['forced_actions'][0].update(extra=True),
         'action_schema'),
        ('action reason', lambda r, s: r['forced_actions'][0].update(reason='foreign'),
         'action_policy'),
        ('action completed bool-as-int',
         lambda r, s: r['forced_actions'][0].update(call_completed=1), 'action_policy'),
        ('negative action clock', lambda r, s: r['forced_actions'][0].update(monotonic_ns=-1),
         'action_policy')):
        pr, bad_row, bad_status = fixture('forced')
        mutate(bad_row, bad_status)
        refusal(label, reader, lambda: reader.verify(
            'forced', producer.capture(pr), bad_row, bad_status), reason)
    pr, rw, st = fixture('alarm')
    rw['returncode'] = st['returncode'] = 255
    check('alarm natural maximum', reader.verify(
        'alarm', producer.capture(pr), rw, st).reported_sampler_policy_consistent is True)
    for value in (-1, 256):
        rw['returncode'] = st['returncode'] = value
        refusal('alarm natural boundary ' + str(value), reader,
                lambda: reader.verify('alarm', producer.capture(pr), rw, st),
                'natural_returncode')

    changed, edit = variant(producer, 'verify_unchanged',
                            "_need(capsule == current, 'changed_cached_policy')",
                            "_need(True, 'changed_cached_policy')")
    private, row, status = fixture('live')
    capsule = producer.capture(private)
    private['cleanup_decided'] = True
    caught = error(lambda: producer.verify_unchanged(capsule, private))
    check('cached mutation guard-disabled witness', type(caught) is producer.PolicyRefusal and
          changed(capsule, private) is None, guard_disabled_admits_identical_bad_data=True, **edit)
    for name, before, after, mutate in (
        ('identity', "_need(capsule['pid'] == row['pid'] == status['sampler_pid'], 'identity')",
         "_need(True, 'identity')", lambda c: c.update(pid=22)),
        ('cleanup policy', "_need(capsule['cleanup_decided'] is forced, 'cleanup_policy')",
         "_need(True, 'cleanup_policy')", lambda c: c.update(cleanup_decided=True))):
        changed, edit = variant(reader, 'verify', before, after)
        private, row, status = fixture('live')
        capsule = producer.capture(private)
        mutate(capsule)
        caught = error(lambda: reader.verify('live', capsule, row, status))
        check(name + ' guard-disabled witness', type(caught) is reader.PolicyRefusal and
              changed('live', capsule, row, status).reported_sampler_policy_consistent is True,
              guard_disabled_admits_identical_bad_data=True, **edit)
    for module in (producer, reader):
        original = module._need
        for primary in (KeyboardInterrupt('entry'), SystemExit(61)):
            def fail(*args):
                raise primary
            module._need = fail
            try:
                action = (lambda: module.capture(private)) if module is producer else (
                    lambda: module.verify('live', capsule, row, status))
                check(module.__name__ + ' interrupt ' + type(primary).__name__,
                      error(action) is primary, callee_only=True)
            finally:
                module._need = original


def source_inverse():
    delta = json.loads((D / 'source-delta.json').read_bytes())
    body = (R / delta['candidate_path']).read_bytes()
    need(sha(body) == delta['candidate_sha256'], 'I require the exact authored caller delta.')
    def span(raw, scope):
        if scope == 'module':
            return 0, len(raw)
        node = next(n for n in ast.parse(raw).body
                    if isinstance(n, ast.FunctionDef) and n.name == scope)
        lines = raw.splitlines(keepends=True)
        return (sum(map(len, lines[:node.lineno-1])) + node.col_offset,
                sum(map(len, lines[:node.end_lineno-1])) + node.end_col_offset)
    for edit in reversed(delta['edits']):
        a, b = span(body, edit['scope'])
        before, after = edit['before'].encode(), edit['after'].encode()
        need(body[a:b].count(after) == 1, 'I require one scoped caller inverse.')
        body = body[:a] + body[a:b].replace(after, before, 1) + body[b:]
    check('exact eleven-edit caller inverse (static)', len(delta['edits']) == 11 and
          sha(body) == delta['original_sha256'] and
          body == (R / delta['original_path']).read_bytes(), candidate_executed=False)
    product = delta['product_collect_sample_caller_unchanged']
    check('product caller unchanged (static)',
          sha((R / product['path']).read_bytes()) == product['sha256'])
    check('candidate observation module matches tested producer',
          (D / 'candidate/sampler_policy.py').read_bytes() ==
          (D / 'sampler_policy.py').read_bytes())
    original = ast.parse(body)
    candidate = ast.parse((R / delta['candidate_path']).read_bytes())
    for name in ('live_fixture_control', 'alarm_fixture_control', 'forced_fixture_control'):
        old = next(n for n in original.body if isinstance(n, ast.FunctionDef) and n.name == name)
        new = next(n for n in candidate.body if isinstance(n, ast.FunctionDef) and n.name == name)
        handlers = lambda node: [ast.dump(n, include_attributes=False) for n in ast.walk(node)
                                 if isinstance(n, ast.ExceptHandler)]
        check(name + ' original error handlers (static)', handlers(old) == handlers(new),
              actual_caller_execution=False)
        captures = [n for n in ast.walk(new) if isinstance(n, ast.Assign) and
                    any(isinstance(t, ast.Name) and t.id == 'retained_sample_policy'
                        for t in n.targets)]
        need(len(captures) == 1, 'I require one actual capsule capture per caller.')
        blocks = [n for n in ast.walk(new) if isinstance(n, ast.Try) and
                  captures[0] in n.body]
        check(name + ' original primary guard (static)', len(blocks) == 1 and
              any(isinstance(h.type, ast.Name) and h.type.id == 'BaseException'
                  for h in blocks[0].handlers) and
              blocks[0].body.index(captures[0]) > 0 and
              isinstance(blocks[0].body[blocks[0].body.index(captures[0]) - 1], ast.Assign),
              actual_caller_execution=False)


def main():
    resource.setrlimit(resource.RLIMIT_FSIZE, (65536, 65536))
    resource.setrlimit(resource.RLIMIT_CPU, (20, 22))
    before, mode, review_sha = admission()
    producer = load('sampler1358_producer', D / 'sampler_policy.py')
    reader = load('sampler1358_reader', D / 'reader_sampler_policy.py')
    controls(producer, reader)
    source_inverse()
    need(len(ROWS) == len({r['name'] for r in ROWS}), 'I require unique focused control names.')
    pins(before)
    report = dict(complete=True, mode=mode['name'], pid=os.getpid(), version=sys.version,
                  executable=sys.executable, optimized=bool(sys.flags.optimize),
                  review_invocation_sha256=review_sha, checks=ROWS, count=len(ROWS),
                  inputs_unchanged=True, candidate_native_controller_executed=False,
                  source_case_regression_executed=False, actual_caller_priority_executed=False,
                  source_host_authenticated=False, clock_authenticated=False,
                  native_execution=False, independent_full_reader_checked=False,
                  whole_main_approved=False, release_accepted=False)
    raw = json.dumps(report, sort_keys=True, allow_nan=False)
    need(len(raw.encode()) <= 48 * 1024, 'I require my bounded focused report.')
    print(raw, flush=True)


if __name__ == '__main__':
    main()
