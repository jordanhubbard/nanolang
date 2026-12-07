"""I exercise my frozen producer bodies with real pipes and simulated children."""
import ast
import builtins
import contextlib
import copy
import hashlib
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import types
import traceback
import _thread
from unittest.mock import patch


def need(value, message):
    if not value:
        raise RuntimeError(message)


class QueueView:
    """I expose a boolean closed interface without changing the original counter."""
    def __init__(self, raw):
        self.raw = raw
        self.closes = 0

    @property
    def closed(self):
        need(type(self.raw.closed) is int and self.raw.closed in (0, 1),
             'I require my original modeled queue counter.')
        need(self.raw.closed == self.closes, 'I require delegated queue closure.')
        return self.raw.closed == 1

    def fileno(self):
        return self.raw.fileno()

    def control(self, *args, **kw):
        return self.raw.control(*args, **kw)

    def close(self):
        need(not self.closed, 'I refuse repeated queue closure.')
        value = self.raw.close()
        self.closes += 1
        need(self.closed, 'I require my actual original close operation.')
        return value


def descriptors():
    result = {}
    for name in os.listdir('/proc/self/fd'):
        try:
            result[int(name)] = os.readlink('/proc/self/fd/' + name)
        except FileNotFoundError:
            pass
    return result


def handlers():
    return {int(n): signal.getsignal(n) for n in signal.valid_signals()}


def boundary_probe(source, verifier):
    """I retain every real predicate and defer only the terminal registry clear."""
    original = next(n for n in ast.parse(source).body
                    if isinstance(n, ast.FunctionDef) and n.name == 'verify_owner_boundary')
    node = copy.deepcopy(original)
    need(ast.unparse(node.body[-1]) == '_STAGE_OWNERS.clear()',
         'I require the one terminal ownership-release mutation.')
    release = node.body[-1]
    node.body[-1] = ast.copy_location(ast.Pass(), release)
    before = ast.dump(original, include_attributes=False)
    changed = ast.dump(node, include_attributes=False)
    inverse = copy.deepcopy(node)
    inverse.body[-1] = copy.deepcopy(release)
    need(ast.dump(inverse, include_attributes=False) == before,
         'I preserve every source boundary predicate by an exact AST inverse.')
    compiled = compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])),
                       verifier.__code__.co_filename, 'exec', dont_inherit=True,
                       optimize=sys.flags.optimize)
    code = next(c for c in compiled.co_consts if type(c) is types.CodeType)
    need(code.co_freevars == verifier.__code__.co_freevars == (),
         'I preserve the actual boundary global namespace and closure shape.')
    probe = types.FunctionType(code, verifier.__globals__, verifier.__name__,
                               verifier.__defaults__, verifier.__closure__)
    return probe, dict(original_ast_sha256=hashlib.sha256(before.encode()).hexdigest(),
                       probe_ast_sha256=hashlib.sha256(changed.encode()).hexdigest(),
                       exact_inverse=True, removed_mutation='_STAGE_OWNERS.clear()',
                       predicates_removed=0, live_globals=True)


@contextlib.contextmanager
def process_fence():
    """I forbid native launches; my pinned fixture may install simulated Popen."""
    hits = []
    def deny(name):
        def fail(*args, **kw):
            hits.append(name)
            raise RuntimeError('I refuse an actual process, network, signal or thread action.')
        return fail
    targets = ((subprocess, ('Popen', 'run', 'call', 'check_call', 'check_output')),
               (os, ('fork', 'forkpty', 'system', 'popen', 'execv', 'execve',
                     'execvp', 'execvpe', 'posix_spawn', 'posix_spawnp',
                     'spawnv', 'spawnve', 'spawnvp', 'spawnvpe', 'kill', 'killpg')),
               (socket, ('socket', 'create_connection')),
               (signal, ('raise_signal', 'alarm', 'setitimer')),
               (threading.Thread, ('start',)), (_thread, ('start_new_thread',)))
    with contextlib.ExitStack() as stack:
        for owner, names in targets:
            for name in names:
                if hasattr(owner, name):
                    stack.enter_context(patch.object(owner, name, deny(name)))
        yield hits
    need(hits == [], 'I retain no forbidden native-action fence hit.')


def run(worker):
    source = worker.module('source_model', 'source_model')
    domain = worker.config['caller_domain']
    raws = {name: worker.input(row['path']) for name, row in domain['files'].items()}
    adoption = worker.json('adoption')
    producer = {name: worker.input(row['path']) for name, row in adoption['producer'].items()}
    data = source.Data(adoption['producer'], producer)

    class Effects:
        def import_guard(self, name, globals=None, locals=None, fromlist=(), level=0):
            need(level == 0 and name.split('.')[0] in sys.stdlib_module_names,
                 'I refuse a non-stdlib project import outside my closed loader.')
            return builtins.__import__(name, globals, locals, fromlist, level)
        def post_module(self, module, leaf):
            pass

    class Loader(source.Loader):
        def __init__(self):
            self.map = domain
            self.raws = raws
            self.data = data
            self.effects = Effects()
            self.executed = []
            self.requests = []
            self.modules = []
            self.refusals = []
            self.instances = []
            self.module_pins = {}
            self.code_pins = {}
            self.keys = {(row['requester'], row['line'], row['target']): row
                         for row in domain['runtime_request_keys']}
            self.require(len(self.keys) == len(domain['runtime_request_keys']) == 76 and
                         len(domain['files']) == 43,
                         'I require my explicitly extended, closed caller graph.')

    loader = Loader()
    kernel = worker.module('reader_policy', 'caller_policy_kernel')
    rows = []
    original_spec = __import__('importlib.util', fromlist=['util']).spec_from_file_location
    importlib_util = __import__('importlib.util', fromlist=['util'])
    before_modules = dict(sys.modules)
    saved_temp = tempfile.tempdir
    tempfile.tempdir = str(worker.private)
    try:
        with process_fence() as hits, patch.object(importlib_util, 'spec_from_file_location', loader.spec):
            for route, leaf, function, status_key in (
                ('live', 'check_native_live_control.py', 'live_fixture_control', 'sampler_status'),
                ('alarm', 'check_native_alarm_control.py', 'alarm_fixture_control', 'negative_sampler'),
                ('forced', 'check_native_forced_control.py', 'forced_fixture_control', 'forced_sampler')):
                if route != 'live':
                    continue
                start = len(loader.executed)
                request_start = len(loader.requests)
                root = loader.entry(leaf)
                native = root.n
                body = getattr(native, function)
                pin = loader.code_pins[id(body)]
                need(pin['code'] is body.__code__ and body.__globals__ is native.__dict__ and
                     pin['file'] == 'native_controller.py', 'I retain the actual frozen producer body.')
                owner_verifier = native.owner.verify_owner_boundary
                owner_pin = loader.code_pins[id(owner_verifier)]
                registry = native.owner._STAGE_OWNERS
                owner_class = native.owner.OwnedPump
                need(owner_pin['code'] is owner_verifier.__code__ and
                     owner_verifier.__globals__ is native.owner.__dict__ and
                     owner_pin['file'] == 'controller_owner.py',
                     'I retain the actual frozen owner verifier and registry.')
                probe, probe_edit = boundary_probe(raws['controller_owner.py'], owner_verifier)
                original_model = root.w.model
                states = []
                views = []
                validated_states = set()

                @contextlib.contextmanager
                def model(*args, **kw):
                    primary = None
                    # I let the original fixture finish its cleanup on a caller error.
                    # I re-raise the same object after that fixture cleanup succeeds.
                    with original_model(*args, **kw) as state:
                        states.append(state)
                        need(__import__('pathlib').Path(state.root).is_relative_to(worker.private),
                             'I require my actual fixture directory on the reviewed volume.')
                        view = QueueView(state.queue)
                        views.append(view)
                        with patch.object(root.w.p.notice_module, 'make_queue', lambda: view):
                            try:
                                yield state
                            except BaseException as error:
                                primary = error
                                if id(state) in validated_states:
                                    # I derive only this fixture flag from the successful
                                    # pre-cleanup source probe; I repair no target resource.
                                    state.finalized = True
                    if primary is not None:
                        raise primary

                for phase, kind in [('success', None)] + [
                    (phase, kind) for phase in ('capture', 'verify')
                    for kind in (native.sampler_policy.PolicyRefusal, KeyboardInterrupt, SystemExit)]:
                    label = route + '-' + phase + '-' + ('none' if kind is None else kind.__name__)
                    if label != 'live-success-none':
                        continue
                    fault = None if kind is None else kind(47 if kind is SystemExit else 'focused_caller')
                    capture = native.sampler_policy.capture
                    verify = native.sampler_policy.verify_unchanged
                    observations = dict(direct_captures=0, final_checks=0, returns=0)
                    fd_before = descriptors()
                    signal_before = handlers()
                    threads_before = set(sys._current_frames())
                    state_start, view_start = len(states), len(views)
                    watched_previous = root.w.p
                    identity_previous = root.i.cap if hasattr(root, 'i') else None
                    outer = None
                    value = None

                    def inspect_boundary():
                        state = states[-1]
                        need(native.owner._STAGE_OWNERS is registry and len(registry) == 1 and
                             registry[0] is state.pump and type(state.pump) is owner_class,
                             'I inspect the actual retained source owner before fixture cleanup.')
                        before = tuple(registry)
                        # The original fixture temporarily replaces this constructor
                        # with its pump-returning factory. I restore the real class
                        # only while evaluating the real source class predicate.
                        with patch.object(native.owner, 'OwnedPump', owner_class):
                            need(probe() is None and tuple(registry) == before,
                                 'I validate every real resource predicate before fixture cleanup.')
                            if phase == 'success':
                                notice = next(row['exit_notice'] for row in state.pump.children.values()
                                              if row.get('exit_notice') is not None)
                                original_queue = notice.queue
                                extra = QueueView(root.w.Queue())
                                error = None
                                try:
                                    notice.queue = extra
                                    try:
                                        owner_verifier()
                                    except BaseException as caught:
                                        error = caught
                                finally:
                                    notice.queue = original_queue
                                    extra.close()
                                need(type(error) is RuntimeError and
                                     error.args == ('I refuse my standalone owner boundary: an open exit queue.',) and
                                     native.owner._STAGE_OWNERS is registry and tuple(registry) == before,
                                     'I retain the real open-queue refusal without reclaiming or resetting ownership.')
                        validated_states.add(id(state))
                        observations['pre_fixture_boundary_checked'] = True

                    def observe_capture(row):
                        caller = sys._getframe(1)
                        try:
                            if caller.f_code is verify.__code__:
                                return capture(row)
                            need(caller.f_code is body.__code__ and caller.f_globals is native.__dict__,
                                 'I require the actual caller at direct policy capture.')
                        finally:
                            del caller
                        observations['direct_captures'] += 1
                        observations['private_row'] = row
                        need(row is states[-1].pump.children['sample'],
                             'I capture the actual sampler row, not an invented model row.')
                        if phase == 'capture':
                            raise fault
                        capsule = capture(row)
                        observations['capsule'] = capsule
                        observations['snapshot'] = dict(capsule)
                        return capsule

                    def observe_verify(capsule, row):
                        caller = sys._getframe(1)
                        try:
                            need(caller.f_code is body.__code__ and caller.f_globals is native.__dict__,
                                 'I require the actual finalized caller policy check.')
                        finally:
                            del caller
                        observations['final_checks'] += 1
                        need(row is observations['private_row'] is states[-1].pump.children['sample'] and
                             capsule is observations['capsule'],
                             'I retain the same captured values and actual cached row.')
                        if phase == 'verify':
                            raise fault
                        return verify(capsule, row)

                    def invoke(*args, **kw):
                        need(issubclass(native.capture.subprocess.Popen, root.w.legacy.SimulatedPopen) and
                             native.capture.subprocess.Popen.__module__ == root.__name__,
                             'I require the original fixture simulated process class before body execution.')
                        try:
                            result = body(*args, **kw)
                        except BaseException as error:
                            observations['body_cleanup'] = getattr(error, 'native_control_cleanup', None)
                            observations['body_error_type'] = type(error).__name__
                            observations['body_error'] = dict(type=type(error).__name__, message=str(error), frames=traceback.format_exception(error))
                            observations['body_error_is_injected'] = error is fault
                            observations['body_manifest'] = states[-1].pump.final_manifest
                            observations['body_forensic_history'] = states[-1].pump.forensic_history[-2:]
                            observations['body_error_manifest'] = getattr(error, 'native_control_manifest', None)
                            inspect_boundary()
                            raise
                        observations['returns'] += 1
                        observations['result'] = result
                        inspect_boundary()
                        return result

                    try:
                        with patch.object(root.w, 'model', model), \
                             patch.object(native.sampler_policy, 'capture', observe_capture), \
                             patch.object(native.sampler_policy, 'verify_unchanged', observe_verify), \
                             patch.object(native, function, invoke):
                            try:
                                root.run_case()
                            except BaseException as error:
                                outer = error
                                observations['outer_error'] = dict(type=type(error).__name__, message=str(error), frames=traceback.format_exception(error))
                        if outer is not None and outer is not fault:
                            raise outer
                        need(len(states) == state_start + 1 and len(views) == view_start + 1,
                             'I retain one original fixture and queue interface per caller case.')
                        need(getattr(native, function) is body and root.w.model is original_model and
                             native.sampler_policy.capture is capture and
                             native.sampler_policy.verify_unchanged is verify and
                             root.w.p is watched_previous and
                             (not hasattr(root, 'i') or root.i.cap is identity_previous),
                             'I restore the exact caller, helper and fixture bindings.')
                        state, view = states[-1], views[-1]
                        need(native.owner.verify_owner_boundary is owner_verifier and
                             native.owner._STAGE_OWNERS is registry and owner_verifier() is None and
                             native.owner._STAGE_OWNERS is registry and registry == [],
                             'I require the real source owner acknowledgment without a registry reset.')
                        need(view.closed is True and view.closes == view.raw.closed == 1,
                             'I preserve the original queue close counter and exactly one real delegated close.')
                        need(observations['direct_captures'] == 1 and
                             observations['final_checks'] == int(phase != 'capture'),
                             'I reach exactly the intended actual source call sites.')
                        if fault is not None:
                            need(outer is fault and observations['returns'] == 0,
                                 'I preserve the exact injected primary and publish no success.')
                        else:
                            need(outer is None and observations['returns'] == 1,
                                 'I require the actual successful original fixture assertions.')
                            value = observations['result']
                            capsule = value['data']['sampler_row_policy']
                            need(capsule == observations['snapshot'] and capsule is not observations['private_row'],
                                 'I publish the fresh actual primitive snapshot.')
                            sample = next(x for x in state.pump.final_manifest['processes'] if x['label'] == 'sample')
                            checked = kernel.verify(route, capsule, sample, value['data'][status_key])
                            need(checked.reported_sampler_policy_consistent is True and
                                 checked.independent_full_reader_checked is False,
                                 'I bind my real source output to the independent reported-data kernel.')
                        need(descriptors() == fd_before and handlers() == signal_before and
                             set(sys._current_frames()) == threads_before,
                             'I restore my actual descriptors, signal handlers and thread census.')
                        record = dict(control=route, phase=phase, fault='none' if kind is None else kind.__name__,
                                      passed=True, direct_captures=1, final_checks=int(phase != 'capture'),
                                      actual_body=True, exact_error_identity=fault is not None,
                                      pre_fixture_boundary_checked=True,
                                      real_open_queue_refusal=phase == 'success',
                                      real_owner_acknowledged=True, queue_closed_once=True,
                                      descriptors_restored=True, signals_restored=True, threads_restored=True)
                        worker.write(label + '.json', dict(result=record, manifest=state.pump.final_manifest,
                                     capsule=observations.get('snapshot'), native_execution=False))
                        rows.append(record)
                    except BaseException:
                        worker.failure_context = dict(case=label, observations={k: v for k, v in observations.items()
                            if k in ('direct_captures', 'final_checks', 'returns', 'snapshot',
                                     'body_cleanup', 'body_error_type', 'body_error', 'outer_error', 'body_error_is_injected',
                                     'pre_fixture_boundary_checked')},
                            body_manifest=observations.get('body_manifest'),
                            body_forensic_history=observations.get('body_forensic_history'),
                            body_error_manifest=observations.get('body_error_manifest'),
                            manifest=states[-1].pump.final_manifest if len(states) > state_start else None)
                        raise
                worker.write(route + '-source-loads.json', dict(executed=loader.executed[start:],
                             requests=loader.requests[request_start:], boundary_probe=probe_edit,
                             native_execution=False))
            need(len(rows) == 1 and not loader.refusals and not hits,
                 'I complete my exact twenty-one caller controls without an import or native-action refusal.')
    finally:
        tempfile.tempdir = saved_temp
        need(importlib_util.spec_from_file_location is original_spec,
             'I restore my exact source import function.')
        for name, module in tuple(sys.modules.items()):
            loader_object = getattr(module, '__loader__', None)
            if isinstance(loader_object, source.Buffer) and loader_object.owner is loader:
                need(name not in before_modules, 'I do not reclaim a preexisting source alias.')
                sys.modules.pop(name)
    return dict(complete=True, count=len(rows), checks=rows, actual_source_bodies_executed=True,
                actual_caller_error_identity_checked=False, diagnostic_scope_only=True, modeled_native_processes=True,
                actual_owner_acknowledgments=1, actual_open_queue_refusals=1,
                native_execution=False, independent_full_reader_checked=False)
