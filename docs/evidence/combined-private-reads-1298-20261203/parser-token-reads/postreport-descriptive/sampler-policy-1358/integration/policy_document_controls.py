"""I test my real composed policy entry over complete synthetic reader packets."""
import ast
import copy
import hashlib
import types
from contextlib import ExitStack
from unittest.mock import patch

ROUTES = ('live', 'wrong-parent', 'nonfatal', 'alarm', 'forced', 'held-writer')
GUARD = "_need(not (sampling and require_sampler_policy) or present,'sampler_policy_required')"


def need(value, message):
    if not value:
        raise RuntimeError(message)


def caught(action, kind, reason=None):
    try:
        action()
    except BaseException as error:
        need(type(error) is kind, 'I require the exact composed refusal class.')
        if reason is not None:
            need(error.reason == reason, 'I require the named composed guard.')
        return error
    raise RuntimeError('I require the composed policy refusal.')


def disabled(document, source):
    node = next(n for n in ast.parse(source).body
                if isinstance(n, ast.FunctionDef) and n.name == '_verify')
    original = ast.get_source_segment(source.decode(), node)
    need(original.count(GUARD) == 1, 'I require one mandatory policy predicate.')
    replacement = "_need(True,'sampler_policy_required')"
    changed = original.replace(GUARD, replacement, 1)
    need(changed.replace(replacement, GUARD, 1) == original,
         'I require my exact policy predicate inverse.')
    code = compile(changed, document.__file__, 'exec', dont_inherit=True,
                   optimize=__import__('sys').flags.optimize)
    body = next(c for c in code.co_consts
                if type(c) is types.CodeType and c.co_name == '_verify')
    old = document._verify
    need(body.co_freevars == old.__code__.co_freevars == (),
         'I require the original policy guard closure shape.')
    result = types.FunctionType(body, old.__globals__, old.__name__,
                                old.__defaults__, old.__closure__)
    result.__kwdefaults__ = old.__kwdefaults__
    return result, dict(before=GUARD, after=replacement, inverse_checked=True,
                        source_sha256=hashlib.sha256(original.encode()).hexdigest(),
                        variant_sha256=hashlib.sha256(changed.encode()).hexdigest())


def run(fixtures, direct, document_source, *, public_call, public_refusal):
    """I require the newly pinned fixtures/graph; I launch no process or native code."""
    rows = []
    for route in ROUTES:
        sampling = route in ('live', 'alarm', 'forced')
        legacy = fixtures.build(route)
        legacy_args = fixtures.arguments(legacy)
        current = fixtures.build_policy(route)
        current_args = fixtures.arguments(current)
        with direct.graph() as document:
            old = document.verify(*legacy_args)
            need(old.sampler_policy is None and old.sampler_policy_present is False and
                 old.reported_sampler_policy_consistent is False,
                 'I retain a descriptive legacy packet without policy authority.')
            if sampling:
                caught(lambda: document._verify(*legacy_args, require_sampler_policy=True),
                       document._Invalid, 'sampler_policy_required')
                error = caught(lambda: document.verify_policy_document(*legacy_args),
                               document.DocumentRefusal)
                need(error.args == ('I refuse my reported control document.',) and
                     error.__cause__ is error.__context__ is None and
                     error.__suppress_context__ is True,
                     'I retain the exact redacted mandatory-policy refusal.')
                variant, edit = disabled(document, document_source)
                with patch.object(document, '_verify', variant):
                    admitted = document.verify_policy_document(*legacy_args)
                need(admitted.sampler_policy_present is False,
                     'I attribute legacy admission to the disabled mandatory guard.')
                rows.append(dict(control=route, name='mandatory capsule sensitivity',
                                 identical_invalid_packet=True, **edit))
            events = []
            originals = ((document.roots, 'verify', 4),
                         (document.capture, 'verify', 5),
                         (document.publication, 'verify', 4),
                         (document.raw_lifecycle, 'verify', 10))
            with ExitStack() as stack:
                for owner, name, index in originals:
                    original = getattr(owner, name)
                    def observe(*args, _fn=original, _index=index, _name=owner.__name__, **kw):
                        events.append((_name, args[_index] is current_args[-1]))
                        return _fn(*args, **kw)
                    stack.enter_context(patch.object(owner, name, observe))
                policy = document.sampler_policy.verify
                def observe_policy(*args):
                    events.append(('sampler_policy', True))
                    return policy(*args)
                stack.enter_context(patch.object(document.sampler_policy, 'verify', observe_policy))
                value = document.verify_policy_document(*current_args)
            need(len(events) == 6 + int(sampling) and all(same for name, same in events),
                 'I retain the same original index through every real child.')
            need(not sampling or events[-1][0] == 'sampler_policy',
                 'I compose policy only after fresh root/capture/publication/lifecycle checks.')
            need(value.sampler_policy_present is sampling and
                 value.reported_sampler_policy_consistent is sampling and
                 value.envelope_data_keys == tuple(sorted(current['control']['data'])),
                 'I report the actual exact envelope and policy presence.')
            if sampling:
                need(type(value.sampler_policy) is document.sampler_policy.Result and
                     value.sampler_policy.reported_sampler_policy_consistent is True,
                     'I retain the exact independently implemented kernel result.')
            for name in ('independent_full_reader_checked', 'native_execution',
                         'source_host_authenticated', 'clock_authenticated',
                         'whole_main_approved', 'security_accepted',
                         'platform_accepted', 'release_accepted'):
                need(getattr(value, name) is False, 'I preserve every authority boundary.')
            rows.append(dict(control=route, name='real fresh composed entry',
                             delegated_calls=len(events), policy_present=sampling))
            changed = copy.deepcopy(current)
            if not sampling:
                changed['control']['data']['sampler_row_policy'] = {}
                args = fixtures.arguments(changed)
                caught(lambda: document._verify(*args), document._Invalid, 'data_keys')
                caught(lambda: document.verify_policy_document(*args), document.DocumentRefusal)
                rows.append(dict(control=route, name='nonsampler capsule forbidden'))
                continue
            for key, bad in (('pid', True), ('pid', 0), ('schema', True),
                             ('label', 'fixture'), ('owned_session', False),
                             ('reap_after_finalizers', False),
                             ('cleanup_decided', route != 'forced')):
                changed = copy.deepcopy(current)
                changed['control']['data']['sampler_row_policy'][key] = bad
                args = fixtures.arguments(changed)
                caught(lambda: document.verify_policy_document(*args), document.DocumentRefusal)
                rows.append(dict(control=route, name='composed capsule refusal '+key+'='+repr(bad), key=key, value=bad))
            for primary in (KeyboardInterrupt('policy'), SystemExit(47)):
                with patch.object(document.sampler_policy, 'verify', side_effect=primary):
                    error = caught(lambda: document.verify_policy_document(*current_args), type(primary))
                need(error is primary, 'I preserve exact cancellation identity through composition.')
                rows.append(dict(control=route, name='composed cancellation '+type(primary).__name__, kind=type(primary).__name__))
    for route in ROUTES:
        sampling = route in ('live', 'alarm', 'forced')
        args = fixtures.arguments(fixtures.build_policy(route))
        value = public_call('policy', args)
        need(value.sampler_policy_present is sampling and
             value.reported_sampler_policy_consistent is sampling and
             value.independent_full_reader_checked is False,
             'I exercise my real bound reader policy entry with a fresh graph.')
        rows.append(dict(control=route, name='bound policy entry'))
        if sampling:
            legacy_args = fixtures.arguments(fixtures.build(route))
            error = caught(lambda: public_call('policy', legacy_args), public_refusal)
            need(error.args == ('I refuse my reported control document.',) and
                 error.__cause__ is error.__context__ is None and error.__suppress_context__,
                 'I retain exact redaction through my actual bound policy entry.')
            rows.append(dict(control=route, name='bound mandatory policy refusal'))
    need(len(rows)==len({(r['control'],r['name']) for r in rows}),
         'I require uniquely named composed controls.')
    return dict(complete=True, checks=rows, count=len(rows),
                candidate_native_controller_executed=False,
                actual_caller_priority_executed=False,
                independent_full_reader_checked=False, native_execution=False)
