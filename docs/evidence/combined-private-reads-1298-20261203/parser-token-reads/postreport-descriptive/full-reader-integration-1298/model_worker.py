"""I join one producer cohort to whole-graph reads and focused new controls."""
import ast
from collections import deque
import copy
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback
import types
from unittest.mock import patch
import zipfile


def need(value, message):
    if not value:
        raise RuntimeError(message)


def qualify_owner(entry, install, output, pins):
    """I run only the reproduced registry failure and guarded fixture repair."""
    install, output = Path(install), Path(output)
    core = sys.modules[entry.__package__ + '.loader']
    pin = pins['model_capture.py']
    raw = core._safe_file(str(install), 'qualification/model_capture.py',
                         pin['bytes'], pin['sha256'], 16 * 1024 ** 2)
    module = types.ModuleType('_qualification_model_owner_focus')
    module.__file__ = str(install / 'qualification/model_capture.py')
    sys.modules[module.__name__] = module
    exec(compile(raw, module.__file__, 'exec', dont_inherit=True), module.__dict__)
    pin = pins['model-source-map.json']
    source_map = json.loads(core._safe_file(str(install), 'qualification/model-source-map.json',
        pin['bytes'], pin['sha256'], 16 * 1024 ** 2))
    result = module.owner_probe(core, install / 'model-sources', source_map, output)
    return dict(complete=result['complete'], count=result['count'], owner_probe_checked=True,
                whole_artifact_graph_tested=False, native_execution=False,
                independent_full_reader_checked=False)


def qualify_projection(entry, install, output, pins):
    """I diagnose only the retained cross-route publication identity failure."""
    install, output = Path(install), Path(output)
    core = sys.modules[entry.__package__ + '.loader']
    def read(name):
        pin = pins[name]
        return core._safe_file(str(install), 'qualification/' + name,
                               pin['bytes'], pin['sha256'], 16 * 1024 ** 2)
    modules = {}
    for name in ('model_projection', 'model_artifact'):
        module = types.ModuleType('_projection_focus_' + name)
        module.__file__ = str(install / 'qualification' / (name + '.py'))
        sys.modules[module.__name__] = module
        exec(compile(read(name + '.py'), module.__file__, 'exec', dont_inherit=True), module.__dict__)
        modules[name] = module
    inputs = json.loads(read('model-inputs.json'))
    assembler = modules['model_artifact']
    spec = inputs['producer_capture_reuse']
    routes = (*assembler.LABELS, 'product')
    names = tuple(route + '/returned.json' for route in routes)
    data = assembler.checked_files(dict(root=spec['root'], files={name: spec['files'][name] for name in names}))
    originals = [json.loads(data[name]) for name in names]
    def identity(route, value):
        node = value['finalized_window'] if route == 'product' else value['data']
        return tuple(node['owner_manifest_storage'][key] for key in ('device', 'inode'))
    old_ids = [identity(route, value) for route, value in zip(routes, originals)]
    # I execute only the exact final cardinality predicate, copied from the
    # protected artifact source AST. This is not a graph/Result acceptance run.
    artifact_module = sys.modules[entry.__package__ + '.artifact']
    source = (install / 'core/artifact.py').read_bytes()
    tree = ast.parse(source)
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'verify_graph')
    expected = "need(len(set((*identities, product.source_publication_identity))) == len(LABELS) + 1)"
    statements = [node for node in function.body if ast.unparse(node) == expected]
    need(len(statements) == 1 and tuple(artifact_module.LABELS) == assembler.LABELS,
         'I require the exact actual graph publication cardinality predicate.')
    expression = copy.deepcopy(statements[0].value.args[0])
    # I substitute only the product identity operand with a primitive tuple.
    class ProductIdentity(ast.NodeTransformer):
        def visit_Attribute(self, node):
            need(ast.unparse(node) == 'product.source_publication_identity',
                 'I require only the exact primitive identity operand.')
            return ast.copy_location(ast.Name(id='product_identity', ctx=ast.Load()), node)
    expression = ast.fix_missing_locations(ast.Expression(ProductIdentity().visit(expression)))
    predicate = compile(expression, '<exact-publication-cardinality-predicate>', 'eval')
    def accepted(values):
        return eval(predicate, dict(identities=tuple(values[:-1]), product_identity=values[-1],
            LABELS=artifact_module.LABELS, len=len, set=set, __builtins__={}))
    need(not accepted(old_ids), 'I reproduce the original reused-inode refusal.')
    checks = ['exact original captured identity tuple fails the actual cardinality predicate']
    projected, receipts = [], []
    for route, value in zip(routes, originals):
        before = json.dumps(value, sort_keys=True)
        result, receipt = assembler.project_publication(route, value)
        need(json.dumps(value, sort_keys=True) == before, 'I preserve every original source capture.')
        projected.append(result); receipts.append(receipt)
        node = result['finalized_window'] if route == 'product' else result['data']
        if route != 'product':
            need(all(node['owner_manifest_storage'][key] == node['owner_manifest_readback'][key]
                     for key in ('device', 'inode')), 'I preserve synthetic readback identity binding.')
        reverted = copy.deepcopy(result)
        target = reverted['finalized_window'] if route == 'product' else reverted['data']
        for key in ('owner_manifest_storage',) if route == 'product' else ('owner_manifest_storage', 'owner_manifest_readback'):
            target[key]['device'], target[key]['inode'] = receipt['original']
        need(reverted == value and receipt['source_host_authenticated'] is False,
             'I change only declared model identity fields with no source authentication.')
    new_ids = [identity(route, value) for route, value in zip(routes, projected)]
    need(accepted(new_ids) and new_ids == [(0, n) for n in range(1, 8)],
         'I require seven explicit distinct synthetic model owners.')
    checks.append('seven projected primitive identities pass exact predicate without changing any other field')
    for n in range(1, 7):
        invalid = list(new_ids); invalid[n] = invalid[0]
        need(not accepted(invalid), 'I require duplicate publication identities to remain rejected.')
    checks.append('all six duplicate-owner sensitivity controls remain refused')
    checks.append('all original source values unchanged and storage/readback identity bindings retained')
    result = dict(kind='focused_model_publication_projection', complete=True, count=len(checks),
        checks=checks, original_identities=old_ids, projections=receipts,
        full_suite_run=False, producer_cases_run=False, native_execution=False,
        independent_full_reader_checked=False)
    with (output / 'projection-probe.json').open('xb') as stream:
        stream.write((json.dumps(result, indent=2) + '\n').encode())
    return dict(complete=result['complete'], count=result['count'], projection_probe_checked=True,
                whole_artifact_graph_tested=False, native_execution=False,
                independent_full_reader_checked=False)


def qualify_preparation(entry, install, output, pins):
    """I check the missing-reference cause and current pure preparation packet."""
    install, output = Path(install), Path(output)
    runtime = entry._runtime()
    core = sys.modules[entry.__package__ + '.loader']
    modules = {}
    for name in ('model_capture', 'model_artifact', 'model_projection'):
        pin = pins[name + '.py']
        raw = core._safe_file(str(install), 'qualification/' + name + '.py',
                             pin['bytes'], pin['sha256'], 16 * 1024 ** 2)
        module = types.ModuleType('_preparation_focus_' + name)
        module.__file__ = str(install / 'qualification' / (name + '.py'))
        sys.modules[module.__name__] = module
        exec(compile(raw, module.__file__, 'exec', dont_inherit=True), module.__dict__)
        modules[name] = module
    io, assembler = modules['model_capture'], modules['model_artifact']
    io.audit_models(output)
    pin = pins['model-inputs.json']
    inputs = json.loads(core._safe_file(str(install), 'qualification/model-inputs.json',
        pin['bytes'], pin['sha256'], 16 * 1024 ** 2))
    base = assembler.checked_files(inputs['preparation'])
    current = assembler.current_preparation(core, runtime, install, inputs, base)
    current, _ = assembler.normalize_preparation(current, modules['model_projection'])
    delta = output / 'preparation-data-delta'
    io.mkdir(delta, output)
    changed = {name: raw for name, raw in current.items() if base.get(name) != raw}
    directories = {'/'.join(name.split('/')[:n]) for name in changed
                   for n in range(1, len(name.split('/')))}
    for name in sorted(directories, key=lambda name: (name.count('/'), name)):
        io.mkdir(delta / name, output)
    for name, raw in sorted(changed.items()):
        io.write(delta / name, raw, output)
    io.write(output / 'preparation-data-index.json', io.encoded(dict(
        files={name: dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
               for name, raw in sorted(current.items())},
        changed_files=sorted(changed), base_root=inputs['preparation']['root'])), output)
    transaction = sys.modules[entry.__package__ + '.transaction']
    preparation = sys.modules[entry.__package__ + '.preparation']
    contracts = sys.modules[entry.__package__ + '.contracts']
    class HeldBytes:
        # I model only an immutable byte ledger. I claim no Tree/FD operation.
        def __init__(self, data):
            self.data = types.MappingProxyType(dict(data))
            self.closed = False
            self.rows = tuple((name, len(raw), hashlib.sha256(raw).hexdigest())
                              for name, raw in sorted(data.items()))
            self.verifications = 0
        def __enter__(self):
            return self
        def index(self):
            return self.rows
        def directories(self):
            return tuple(sorted({'/'.join(name.split('/')[:n]) for name in self.data
                                 for n in range(1, len(name.split('/')))}))
        def read(self, name, limit):
            need(not self.closed and len(self.data[name]) <= limit, 'I require a bounded held data read.')
            return self.data[name]
        def verify(self):
            need(not self.closed and self.rows == tuple((name, len(raw), hashlib.sha256(raw).hexdigest())
                for name, raw in sorted(self.data.items())), 'I verify my held bytes unchanged.')
            self.verifications += 1
        def close(self):
            need(not self.closed, 'I close my data ledger exactly once.')
            self.closed = True
    checks = []
    provider = runtime.prep._modules['reader_provider']
    stamp = '2026-12-07T08:58:51Z'
    original_standard = runtime.prep._stdlib
    need(original_standard['_strptime'] is sys.modules['_strptime'],
         'I require my exact declared standard module identity.')
    with patch.object(runtime.prep, '_stdlib',
                      {name: value for name, value in original_standard.items() if name != '_strptime'}):
        refusal = None
        try:
            provider._stamp(stamp)
        except core._Invalid as caught:
            refusal = caught
        need(refusal is not None, 'I reproduce the original implicit import refusal.')
        frames = []
        cursor = refusal.__traceback__
        while cursor is not None:
            if cursor.tb_frame.f_code is core._PinnedLoader._import.__code__:
                frames.append(cursor.tb_frame.f_locals.get('name'))
            cursor = cursor.tb_next
        need(frames == ['_strptime'], 'I attribute the exact denied implicit import.')
    checks.append('old allowlist denies the actual timestamp implicit import')
    parsed = provider._stamp(stamp)
    need((parsed.year, parsed.month, parsed.day, parsed.hour, parsed.minute, parsed.second) ==
         (2026, 12, 7, 8, 58, 51), 'I parse the exact valid timestamp with my named import.')
    checks.append('declared pinned standard module parses the exact timestamp')
    try:
        provider._stamp('2026-02-30T00:00:00Z')
    except ValueError:
        pass
    else:
        raise RuntimeError('I require invalid calendar dates to remain invalid.')
    checks.append('invalid calendar date remains refused')
    need('graphlib' not in original_standard, 'I retain an undeclared standard module control.')
    try:
        runtime.prep._import('graphlib')
    except core._Invalid:
        pass
    else:
        raise RuntimeError('I require undeclared imports to remain denied.')
    checks.append('undeclared standard module remains denied')
    old_backend = HeldBytes(base)
    old = transaction._ReferenceSession(old_backend, 'directory')
    old.enter()
    error = None
    try:
        preparation.verify_preparation(runtime.prep, runtime.data, old,
            base['documents/prepared.json'], persistent_bytes=len(base['documents/prepared.json']))
    except contracts._Invalid as caught:
        error = caught
    need(error is not None, 'I require the original missing receipt failure.')
    frames = []
    cursor = error.__traceback__
    while cursor is not None:
        if cursor.tb_frame.f_code is transaction._ReferenceSession.ref.__code__:
            frames.append(cursor.tb_frame.f_locals.get('relative'))
        cursor = cursor.tb_next
    need(frames == ['fixed-preparation/helpers/query_identity.before.resolution.json'],
         'I attribute the exact original required-reference failure.')
    try:
        old.close_after_failure(error)
    except contracts._Invalid as closed:
        need(closed is error and old_backend.closed and old_backend.verifications == 0,
             'I preserve the exact early refusal without publishing a result.')
    checks.append('exact old missing-reference refusal with no result')
    backend = HeldBytes(current)
    session = transaction._ReferenceSession(backend, 'directory')
    session.enter()
    ref = session.ref('prepared-model-document', 'documents/prepared.json', 64 * 1024 ** 2)
    with session.stage((ref,)) as stage:
        raw = stage.read(ref.role)
    observations = deque(maxlen=32)
    events_seen = 0
    dropped = 0
    def trace(frame, event, argument):
        nonlocal events_seen, dropped
        module_name = frame.f_globals.get('__name__', '')
        if not (module_name.startswith('_nanoreader_prep.') or
                module_name == entry.__package__ + '.loader'):
            return None
        frame.f_trace_lines = False
        frame.f_trace_opcodes = False
        if event == 'exception':
            events_seen += 1
            try:
                caller = frame.f_back
                scalars = {}
                for key in ('name', 'key', 'path', 'relative', 'reason', 'helper', 'stage', 'field', 'role', 'limit'):
                    value = caller.f_locals.get(key)
                    if value is None or type(value) in (bool, int) or type(value) is str and len(value) <= 256:
                        scalars[key] = value
                observation = dict(module=caller.f_globals.get('__name__'),
                    function=caller.f_code.co_name, line=caller.f_lineno,
                    origin_module=module_name, origin_function=frame.f_code.co_name,
                    origin_line=frame.f_lineno, error_type=argument[0].__name__, scalars=scalars)
                if type(argument[1]) in (TypeError, NameError, AttributeError, KeyError):
                    observation['builtin_message'] = str(argument[1])[:256]
                observations.append(observation)
            except Exception:
                dropped += 1
        return trace
    instrumented = False
    previous_trace = sys.gettrace()
    need(previous_trace is None, 'I require an uninstrumented worker before my focused trace.')
    primary = None
    try:
        if instrumented:
            sys.settrace(trace)
        relations = preparation.verify_preparation(runtime.prep, runtime.data, session, raw,
                                                    persistent_bytes=len(raw))
    except BaseException as caught:
        primary = caught
        raise
    finally:
        if instrumented:
            sys.settrace(previous_trace)
        try:
            io.write(output / 'preparation-diagnostic.json', io.encoded(dict(
                instrumented=instrumented, need_exceptions=list(observations), events_seen=events_seen, dropped=dropped,
                returned=primary is None,
                error_type=None if primary is None else type(primary).__name__)), output)
        except BaseException as diagnostic_error:
            if primary is None:
                raise
            primary.add_note('I could not retain my focused diagnostic: ' + repr(diagnostic_error))
    need(sys.gettrace() is None and not instrumented, 'I require uninstrumented acceptance.')
    summary = session.finish(allowed_empty_directories=())
    need(len(base) == 142 and len(current) == summary.indexed_files == 190 and
         relations.helper_commands == 10 and relations.helper_streams == 20 and
         relations.helper_images == 3 and backend.closed and backend.verifications == 1,
         'I require the complete current pure preparation and closed byte ledger.')
    checks.append('190-file packet passes all seven actual preparation gates and closure')
    result = dict(kind='focused_current_preparation_data', complete=True, checks=checks,
        old_files=len(base), current_files=len(current), helper_commands=relations.helper_commands,
        tree_operations_checked=False, full_suite_run=False, producer_cases_run=False,
        native_execution=False, independent_full_reader_checked=False)
    io.write(output / 'preparation-probe.json', io.encoded(result), output)
    return dict(complete=True, preparation_probe_checked=True, count=len(checks),
                whole_artifact_graph_tested=False, native_execution=False,
                independent_full_reader_checked=False)


def qualify(entry, install, output, pins):
    install, output = Path(install), Path(output)
    runtime = entry._runtime()
    core = sys.modules[entry.__package__ + '.loader']
    def read(name):
        pin = pins[name]
        return core._safe_file(str(install), 'qualification/' + name,
                               pin['bytes'], pin['sha256'], 16 * 1024 ** 2)
    modules = {}
    for name in ('model_capture', 'model_projection', 'model_artifact'):
        module = types.ModuleType('_qualification_' + name)
        module.__file__ = str(install / 'qualification' / (name + '.py'))
        sys.modules[module.__name__] = module
        exec(compile(read(name + '.py'), module.__file__, 'exec', dont_inherit=True), module.__dict__)
        modules[name] = module
    io = modules['model_capture']
    projection = modules['model_projection']
    assembler = modules['model_artifact']
    inputs = json.loads(read('model-inputs.json'))
    source_map = json.loads(read('model-source-map.json'))
    # I retain one input read, then reuse those exact bytes in the assembler.
    preparation = assembler.checked_files(inputs['preparation'])
    images = {name: preparation[path] for name, path in (
        ('owned_fixture', 'fixed-preparation/helpers/owned_fixture'),
        ('owned_held_writer', 'fixed-preparation/held-helper/owned_held_writer'),
        ('nanoc_c', 'fixed-preparation/inputs/images/nanoc_c'))}
    reuse = inputs['producer_capture_reuse']
    evidence = reuse['evidence']
    matching_mode = (evidence['version'] == sys.version and
                     evidence['executable'] == os.path.realpath(sys.executable) and
                     evidence['optimized'] == sys.flags.optimize)
    capture_files = None
    if matching_mode:
        io.audit_models(output)
        package_raw = core._safe_file(str(install), 'package-manifest.json',
            (install / 'package-manifest.json').stat().st_size, runtime.package_sha256, 16 * 1024 ** 2)
        package = json.loads(package_raw)
        need(evidence['model_capture'] == pins['model_capture.py'] and
             evidence['source_map'] == pins['model-source-map.json'] and
             evidence['loader'] == package['files']['core/loader.py'] and
             evidence['interpreter_policy'] == package['files']['interpreter-policy.json'] and
             evidence['images'] == {name: dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
                                    for name, raw in images.items()},
             'I refuse producer evidence for different exact execution inputs.')
        capture_files = assembler.checked_files(reuse)
        receipt = json.loads(capture_files['captures.json'])
        controls = json.loads(capture_files['retention-controls.json'])
        need(tuple(row['route'] for row in receipt['routes']) ==
             ('live', 'wrong-parent', 'nonfatal', 'alarm', 'forced', 'held-writer', 'product') and
             all(row['calls'] == 1 and row['returned'] is True and row['owner_closed'] is True
                 for row in receipt['routes']) and
             receipt['retention_controls'] == controls['count'] == 80,
             'I require the actual completed producer substage, never a full-batch pass.')
        captures = Path(reuse['root'])
    else:
        captures = output / 'producer-captures'
        io.mkdir(captures, output)
        io.capture(core, install / 'model-sources', source_map, captures,
                   image_bytes=images, audit_output=output)
    preparation = assembler.current_preparation(core, runtime, install, inputs, preparation)
    artifact = output / 'whole-artifact'
    io.mkdir(artifact, output)
    build = assembler.build(runtime=runtime, package=install,
        manifest_raw=read('candidate-manifest.json'), inputs=inputs, captures=captures,
        output=artifact, io=io, projection_module=projection, preparation_files=preparation,
        capture_files=capture_files)
    build['producer_capture_execution_reused'] = matching_mode
    if matching_mode:
        build['producer_capture_source'] = str(captures)
    io.write(output / 'artifact-model.json', io.encoded(build), output)
    checks = []
    def check(name, value):
        need(value, name)
        checks.append(name)
    artifact_module = sys.modules[entry.__package__ + '.artifact']
    stages = []
    def instrument(name, function):
        def call(*args, **kwargs):
            label = name + (':' + args[2] if name == 'control' else '')
            stages.append(dict(stage=label, state='entered'))
            try:
                result = function(*args, **kwargs)
            except BaseException as error:
                stages.append(dict(stage=label, state='failed', error_type=type(error).__name__,
                                   error=str(error), traceback=traceback.format_exc()))
                # I preserve the first failing trace before the public API
                # clears private exceptions. I do not replay the full graph.
                try:
                    if not (output / 'first-graph-failure.json').exists():
                        io.write(output / 'first-graph-failure.json', io.encoded(stages), output)
                except BaseException as capture_error:
                    error.add_note('I could not write my first graph trace: ' + repr(capture_error))
                raise
            stages.append(dict(stage=label, state='returned'))
            return result
        return call
    with patch.object(entry, '_read', instrument('entry-read', entry._read)), \
         patch.object(entry, 'verify_graph', instrument('graph', entry.verify_graph)), \
         patch.object(artifact_module, 'verify_preparation', instrument('preparation', artifact_module.verify_preparation)), \
         patch.object(artifact_module, '_control', instrument('control', artifact_module._control)), \
         patch.object(artifact_module, '_product', instrument('product', artifact_module._product)):
        directory = entry.read_model(str(artifact), 'directory', entry.ModelExpectations())
        check('full directory graph returns model result', type(directory) is entry.ModelResult)
        archive = output / 'whole-artifact.zip'
        io.admit(output, output)
        with zipfile.ZipFile(archive, 'x', allowZip64=False) as target:
            for path in sorted(artifact.rglob('*')):
                if path.is_file():
                    info = zipfile.ZipInfo(path.relative_to(artifact).as_posix())
                    info.create_system = 3
                    info.external_attr = 0o100600 << 16
                    info.compress_type = zipfile.ZIP_DEFLATED
                    target.writestr(info, path.read_bytes())
        raw = archive.read_bytes()
        zipped = entry.read_model(str(archive), 'zip', entry.ModelExpectations(
            zip_bytes=len(raw), zip_sha256=hashlib.sha256(raw).hexdigest(),
            inventory_sha256=directory.transaction.inventory_sha256))
        del raw
        check('full ZIP graph returns model result', type(zipped) is entry.ModelResult)
    check('directory and ZIP reported graph agrees', directory.graph == zipped.graph)
    check('both transports close over the same file inventory',
          directory.transaction.inventory_sha256 == zipped.transaction.inventory_sha256 and
          directory.transaction.indexed_files == zipped.transaction.indexed_files == build['files'])
    for result in (directory, zipped):
        for field in dataclasses.fields(result):
            value = getattr(result, field.name)
            if type(value) is bool:
                check('limited model result ' + field.name,
                      value is (field.name in ('reported_artifact_graph_checked', 'model_only')))
    # I reuse the already accepted exact product bytes for two focused tool-path
    # controls. I do not repeat preparation or the six passing control routes.
    product_module = sys.modules[entry.__package__ + '.product']
    packet_raw = (artifact / 'documents/product.json').read_bytes()
    packet = json.loads(packet_raw)
    owner_raw = (artifact / 'single-product/observer/capture-manifest.json').read_bytes()
    owner = runtime.controls.callable('reader_control_capture', '_owner_json')(owner_raw)
    prepared = json.loads((artifact / 'documents/prepared.json').read_bytes())
    streams = {path.relative_to(artifact).as_posix(): path.read_bytes()
               for path in sorted((artifact / 'single-product/observer/capture').iterdir())}
    kwargs = dict(packet_raw=packet_raw, document_raw=packet_raw, owner=owner, owner_raw=owner_raw,
        streams=streams, image=images['nanoc_c'],
        raw_report=(artifact / 'single-product/observer/sample.txt').read_bytes(),
        prepared=prepared, controller_pid=directory.graph.controller_pid)
    contracts = sys.modules[entry.__package__ + '.contracts']
    def refused(action, kind):
        try:
            action()
        except BaseException as error:
            check('focused refusal type ' + kind.__name__, type(error) is kind)
            return
        raise RuntimeError('I require this focused invalid input to refuse.')
    package_raw = core._safe_file(str(install), 'package-manifest.json',
        (install / 'package-manifest.json').stat().st_size, runtime.package_sha256, 16 * 1024 ** 2)
    product_pin = json.loads(package_raw)['files']['core/product.py']
    product_source = core._safe_file(str(install), 'core/product.py',
        product_pin['bytes'], product_pin['sha256'], 16 * 1024 ** 2)
    tree = ast.parse(product_source)
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'verify_product')
    needle = ast.parse("need(preflight['query_tool']['path'] == QUERY and preflight['sample_tool']['path'] == '/usr/bin/sample')").body[0]
    matches = [node for node in function.body if ast.dump(node, include_attributes=False) == ast.dump(needle, include_attributes=False)]
    check('one exact tool path guard variant site', len(matches) == 1)
    function.body.remove(matches[0])
    scope = dict(vars(product_module))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])),
                 '<reviewed-tool-path-sensitivity>', 'exec', dont_inherit=True), scope)
    for tool, admitted in (('query_tool', ('helpers', 'query_identity', 'image')),
                           ('sample_tool', ('tools', 'tools', 'sample'))):
        bad = copy.deepcopy(packet)
        altered = copy.deepcopy(prepared)
        bad['preflight'][tool]['path'] = '/unrelated/modeled-tool'
        cursor = altered
        for key in admitted:
            cursor = cursor[key]
        cursor['path'] = '/unrelated/modeled-tool'
        raw = io.encoded(bad)
        changed = dict(kwargs, packet_raw=raw, document_raw=raw, prepared=altered)
        refused(lambda: product_module.verify_product(runtime.parsers, runtime.controls, bad, **changed), contracts._Invalid)
        witness = scope['verify_product'](runtime.parsers, runtime.controls, bad, **changed)
        check('same wrong ' + tool + ' admitted without path guard',
              type(witness) is product_module.ProductRelations)
    io.write(output / 'whole-reader-stages.json', io.encoded(stages), output)
    result = dict(kind='full_reader_whole_artifact_qualification', complete=True, checks=checks,
        artifact=build, directory=dataclasses.asdict(directory.transaction),
        zip=dataclasses.asdict(zipped.transaction), whole_artifact_graph_tested=True,
        source_host_authenticated=False, independent_full_reader_checked=False,
        native_execution=False, product_accepted=False, release_accepted=False)
    io.write(output / 'whole-reader-result.json', io.encoded(result), output)
    return dict(complete=True, count=len(checks), whole_artifact_graph_tested=True,
                artifact_files=build['files'], inventory_sha256=directory.transaction.inventory_sha256,
                native_execution=False, independent_full_reader_checked=False)
