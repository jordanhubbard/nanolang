"""I join one producer cohort to whole-graph reads and focused new controls."""
import ast
import copy
import dataclasses
import hashlib
import json
from pathlib import Path
import sys
import traceback
import types
from unittest.mock import patch
import zipfile


def need(value, message):
    if not value:
        raise RuntimeError(message)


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
    captures = output / 'producer-captures'
    io.mkdir(captures, output)
    io.capture(core, install / 'model-sources', source_map, captures,
               image_bytes=images, audit_output=output)
    artifact = output / 'whole-artifact'
    io.mkdir(artifact, output)
    build = assembler.build(runtime=runtime, package=install,
        manifest_raw=read('candidate-manifest.json'), inputs=inputs, captures=captures,
        output=artifact, io=io, projection_module=projection, preparation_files=preparation)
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
    with patch.object(entry, 'verify_graph', instrument('graph', entry.verify_graph)), \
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
