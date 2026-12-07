"""I assemble a complete, explicitly synthetic artifact from retained model data.

I do not execute retained artifact code. The producer capture and the independent
reader use separate module instances. My output has no provider-origin, native,
host, clock, main or release authority, even when every reported relation passes.
"""
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import types
from unittest.mock import patch

LABELS = ('live', 'wrong-parent', 'nonfatal', 'alarm', 'forced', 'held-writer')


def need(value, message):
    if not value:
        raise RuntimeError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def encode(value):
    return (json.dumps(value, indent=2, ensure_ascii=True, allow_nan=False) + '\n').encode()


def checked_files(specification):
    """I read only the separately frozen fixture's exact regular-file snapshots."""
    root = Path(specification['root'])
    need(root == root.resolve(strict=True), 'I require a canonical frozen model input root.')
    result = {}
    for name, pin in sorted(specification['files'].items()):
        parts = name.split('/')
        need(parts and all(part not in ('', '.', '..') for part in parts),
             'I require local fixture file names.')
        path = root / name
        need(path == path.resolve(strict=True) and path.is_file() and
             path.stat().st_nlink == 1, 'I refuse a linked fixture input.')
        raw = path.read_bytes()
        need(len(raw) == pin['bytes'] and sha(raw) == pin['sha256'],
             'I refuse changed fixture bytes.')
        result[name] = raw
    return result


def execution_residual():
    sources = (
        ('scripts/ci_select_capture_clang.py', 'whole_module',
         '5715114a039807f595ce9fb8d0af57a8d19203ec12df07e81522cbeac6c86d41'),
        ('scripts/ci_selfhosted_compound_audit.py', 'whole_frozen_guard',
         '889be5cbbe7fcbdfd05a40dac7076f6f88413f5c253c3f5e205d41972391259b'),
        ('scripts/ci_current_emitter_cpu.py', 'provider_bytes_ast_only',
         '16d9ce82fb716a60c736e33a7c239ee947d010289db6b3bf702a0fbd0240768a'))
    false = ('configuration_policy_enforced', 'configuration_child_census_checked',
             'transitive_execution_qualified', 'absence_of_configuration_execution_established',
             'fingerprints_establish_execution_policy', 'configuration_keys_exported',
             'configuration_values_exported')
    git = dict(kind='unqualified_git_configuration_execution', policy='record_only_no_key_policy',
               route_inventory='declared_source_routes_only', unowned_git_routes_present=True)
    git.update({name: False for name in false})
    git['routes'] = [dict(file=file, symbol=symbol, argv0='/usr/bin/git', root_process_owned=owned)
        for file, symbol, owned in (('native_admission.py', 'git', False),
            ('guard_commands.py', 'PinnedCommands.check_output', False),
            ('main_git_context.py', 'GitContext._query', True))]
    return dict(kind='unqualified_repo_tree_execution_admission', admitted_digests_only=True,
        sources=[dict(path=path, form=form, admitted_sha256=digest, outside_verified_bundle=True,
                      bootstrap_ast_scan_checked=False, executable_closure_qualified=False)
                 for path, form, digest in sources],
        open_boundaries=['Git configuration-driven execution', 'transitive tools',
                         'stdlib and launcher trust'], git_configuration_execution=git)


def current_preparation(core, runtime, install, inputs, base):
    """I reuse the qualified 190-file Packet constructor, never its old suites.

    Its trusted method serializer constructs DATA with modeled IO. I preserve
    the three original image byte inputs so completed producer cases still match.
    No simulated owner object is passed to the independent reader.
    """
    install = Path(install)
    names = ('helper_caller_model.py', 'command-producer-capture-model.py.txt',
             'process_pump.py', 'controller_owner.py')
    spec = inputs['preparation_sources']['files']
    need(set(spec) == set(names), 'I require my exact qualified preparation source set.')
    source = {name: core._safe_file(str(install), 'preparation-model-sources/' + name,
        spec[name]['bytes'], spec[name]['sha256'], 16 * 1024 ** 2) for name in names}
    folder = install / 'preparation-model-sources'
    reads = {str(Path(inputs['preparation']['root']) / name): raw for name, raw in base.items()}
    reads.update({str(folder / name): raw for name, raw in source.items()})
    reads[str(folder / 'reader-admission-restore-policy.json')] = runtime.data.verified_bytes('reader-admission-restore-policy.json')
    original = Path.read_bytes
    def sealed(path):
        name = os.fspath(path)
        need(type(name) is str and os.path.abspath(name) == name and name in reads,
             'I refuse an undeclared preparation constructor read.')
        return reads[name]
    model = types.ModuleType('_qualified_preparation_packet')
    model.__file__ = str(folder / names[0])
    sys.modules[model.__name__] = model
    serializer = dict(__file__=str(folder / names[1]), __name__='_qualified_preparation_serializer')
    inputs_module = runtime.prep._load('reader_inputs')
    images = {name: base['fixed-preparation/' +
        ('held-helper/' if name == 'owned_held_writer' else 'helpers/') + name]
        for name in inputs_module.HELPERS}
    def image(number=1):
        need(type(number) is int and 1 <= number <= len(inputs_module.HELPERS),
             'I require a declared helper image role.')
        return images[inputs_module.HELPERS[number - 1]]
    def check(name, condition):
        need(type(condition) is bool and condition, 'I refuse my preparation data input: ' + name)
    with patch.object(Path, 'read_bytes', sealed):
        exec(compile(source[names[0]], model.__file__, 'exec', dont_inherit=True), model.__dict__)
        exec(compile(source[names[1]], serializer['__file__'], 'exec', dont_inherit=True), serializer)
        with patch.object(model, 'image', image):
            packet = model.Packet(inputs['preparation'], runtime.prep._load('reader_helper_commands'),
                                  serializer['model'], check)
            packet.arguments()
    need(Path.read_bytes is original and len(packet.data) == 190,
         'I require restored read adapters and the complete current preparation data.')
    need(all(packet.data['fixed-preparation/' +
         ('held-helper/' if name == 'owned_held_writer' else 'helpers/') + name] == raw
         for name, raw in images.items()), 'I preserve exact producer image inputs.')
    return packet.data


def normalize_preparation(files, projection_module):
    projection = projection_module.Projection('product', dict(
        source_root='/__unused_source__', output_root='/__unused_output__',
        physical_root='/__unused_root__', query_path='/__unused_query__',
        sample_tool='/__unused_tool__'))
    projection.mapping = ((projection_module.SOURCE + '/sample', '/usr/bin/sample'),)
    opaque = tuple(name for name in files if not name.endswith('.json'))
    return projection.files(files, opaque=opaque), projection


def project_publication(route, value):
    """I name distinct synthetic owners; I never authenticate source filesystem IDs."""
    routes = (*LABELS, 'product')
    need(route in routes, 'I require one fixed model owner route.')
    result = copy.deepcopy(value)
    data = result['finalized_window'] if route == 'product' else result['data']
    storage = data['owner_manifest_storage']
    before = (storage['device'], storage['inode'])
    need(all(type(item) is int for item in before) and before[0] >= 0 and before[1] > 0,
         'I require a valid original reported source identity.')
    after = (0, routes.index(route) + 1)
    storage['device'], storage['inode'] = after
    if route != 'product':
        readback = data['owner_manifest_readback']
        need((readback['device'], readback['inode']) == before,
             'I preserve original storage/readback identity agreement before projection.')
        readback['device'], readback['inode'] = after
    receipt = dict(kind='synthetic_model_publication_identity_v1', route=route,
        original=list(before), projected=list(after), source_host_authenticated=False,
        source_captures_preserved=True, native_execution=False)
    return result, receipt


def build(*, runtime, package, manifest_raw, inputs, captures, output, io, projection_module,
          preparation_files, capture_files=None):
    """I write one immutable full graph, leaving its source captures untouched."""
    output, captures, package = Path(output), Path(captures), Path(package)
    io.admit(output, output)
    files = preparation_files
    templates = checked_files(inputs['roots'])
    # These old preparation fixtures are data, including their failed original
    # provider outcome. Only the explicit modeled sample tool coordinate moves.
    files, prep_projection = normalize_preparation(files, projection_module)
    prepared_raw = files['documents/prepared.json']
    prepared = json.loads(prepared_raw)
    tree = {}
    def retain(name, raw):
        need(type(name) is str and type(raw) is bytes and not name.startswith('/') and
             all(part not in ('', '.', '..') for part in name.split('/')),
             'I require a relative model artifact file.')
        need(name not in tree or tree[name] == raw, 'I refuse conflicting model file roles.')
        tree[name] = raw
    for name, raw in files.items():
        if (name.startswith(('fixed-preparation/', 'entry-inputs/', 'resources/')) or
                name == 'documents/prepared.json'):
            retain(name, raw)
    receipts = []
    uids = set()
    def capture_read(name):
        return capture_files[name] if capture_files is not None else (captures / name).read_bytes()
    for route in (*LABELS, 'product'):
        capture = json.loads(capture_read(route + '/capture.json'))
        need(capture['route'] == route and capture['calls'] == 1 and
             capture['returned'] is True and capture['owner_closed'] is True,
             'I require a single finalized positive source capture.')
        originals = {}
        for row in capture['snapshot']['files']:
            name = row['path']
            raw = capture_read(route + '/files/' + name)
            need(len(raw) == row['bytes'] and sha(raw) == row['sha256'],
                 'I refuse a changed producer model capture.')
            originals[name] = raw
        value = json.loads(capture_read(route + '/returned.json'))
        value, publication_projection = project_publication(route, value)
        projection = projection_module.Projection(route, capture)
        # The preparation tool metadata is a modeled host projection. I declare
        # its substitution; it is never used as proof of source-host identity.
        if route == 'product':
            value['preflight']['query_tool'] = copy.deepcopy(prepared['helpers']['query_identity']['image'])
            value['preflight']['sample_tool'] = copy.deepcopy(prepared['tools']['tools']['sample'])
        else:
            value['prepared_context'] = copy.deepcopy(prepared)
        originals['returned-model.json'] = encode(value)
        projected = projection.files(originals)
        value = json.loads(projected.pop('returned-model.json'))
        physical = Path(capture['output_root']).relative_to(capture['physical_root']).as_posix()
        prefix = '' if physical == '.' else physical + '/'
        if route == 'product':
            source_owner = prefix + 'observer/capture-manifest.json'
            destination = 'single-product/observer/'
            source_prefix = prefix + 'observer/'
            owner_name = 'capture-manifest.json'
        else:
            source_owner = prefix + 'manifest.json'
            destination = 'controls/' + route + '/'
            source_prefix = prefix
            owner_name = 'manifest.json'
        owner = json.loads(projected[source_owner])
        retain(destination + owner_name, projected[source_owner])
        for row in owner['processes']:
            for channel in ('stdout', 'stderr'):
                relative = 'capture/' + row['label'] + '.' + channel
                retain(destination + relative, projected[source_prefix + relative])
        report = source_prefix + 'sample.txt'
        if report in projected:
            retain(destination + 'sample.txt', projected[report])
        if route == 'product':
            # I use the projected returned packet for both publications. The
            # original source packet/disk equality was checked before projection.
            raw = encode(value)
            retain('single-product/observer/product-packet.json', raw)
            retain('documents/product.json', raw)
        else:
            retain('documents/' + route + '.json', encode(value))
            need(value['data']['owner_manifest_readback']['effective_uid'] == capture['effective_uid'],
                 'I require the captured controller UID to match its publication readback.')
        uids.add(capture['effective_uid'])
        receipt = projection.receipt()
        receipt['publication_identity_projection'] = publication_projection
        receipt['tool_metadata_substituted_from_preparation_model'] = route == 'product'
        receipts.append(receipt)
    need(len(uids) == 1, 'I require one reported model UID across all seven owners.')
    uid = next(iter(uids))
    need(sha(manifest_raw) == runtime.manifest_sha256, 'I require my current candidate manifest.')
    manifest = json.loads(manifest_raw)
    retain('verified-bundle/manifest.json', manifest_raw)
    for name, pin in sorted(manifest['files'].items()):
        raw = (package / 'producer' / name).read_bytes()
        need(len(raw) == pin['bytes'] and sha(raw) == pin['sha256'],
             'I require exact retained candidate producer bytes.')
        retain('verified-bundle/files/' + name, raw)
    inventory = dict(kind='declared_verified_source_bundle_only',
        external_manifest_sha256=sha(manifest_raw), manifest_bytes=len(manifest_raw),
        manifest_sha256=sha(manifest_raw), files=[dict(name=name,
            role='code' if name in manifest['python_files'] else 'data',
            bytes=pin['bytes'], sha256=pin['sha256'], path='files/' + name)
            for name, pin in sorted(manifest['files'].items())],
        complete_transitive_inventory_proved=False,
        retained_bootstrap_bytes_bound_to_executing_bootstrap=False)
    retain('verified-bundle/inventory.json', encode(inventory))
    run = json.loads(templates['run-envelope.json'])
    ready = json.loads(templates['entry-ready.json'])
    run['stages'] = list(runtime.controls._load('reader_roots').STAGES)
    run['repo_tree_execution'] = execution_residual()
    run['source_identity'] = dict(kind='reported_fixed_run_effective_uid_v1',
        effective_uid=uid, boundary_policy='checked_at_fixed_run_boundaries', host_authenticated=False)
    run['verified_bundle'] = inventory
    def ref(name):
        raw = tree[name]
        return dict(path=name, bytes=len(raw), sha256=sha(raw))
    run['documents'] = {route: ref('documents/' + route + '.json') for route in ('prepared', *LABELS, 'product')}
    run['resources'] = {route: dict(path='resources/' + route + '/admission.json',
        sha256=sha(tree['resources/' + route + '/admission.json'])) for route in (*LABELS, 'product')}
    run['preparation_inputs'] = {'restore-intent': ref('fixed-preparation/restore-intent.json'),
        'original-resources': ref('fixed-preparation/inputs/resource-admission.original.json')}
    retain('run-envelope.json', encode(run))
    ready.update(manifest_sha256=sha(manifest_raw), entry_sha256=runtime.entry_sha256,
                 bootstrap_sha256=runtime.bootstrap_sha256, run_envelope=ref('run-envelope.json'))
    for name, row in ready['inputs'].items():
        row.update(ref('entry-inputs/' + name))
        row['original_file_identity'][4] = uid
        row['original_parent_identity'][3] = uid
    retain('entry-ready.json', encode(ready))
    # I materialize only this full graph. Raw source captures and projection
    # receipts remain outside the artifact namespace and cannot close its refs.
    directories = {'single-product', 'single-product/observer', 'single-product/product',
                   'single-product/product/tmp'}
    for name in tree:
        parts = name.split('/')
        directories.update('/'.join(parts[:n]) for n in range(1, len(parts)))
    for name in sorted(directories, key=lambda name: (name.count('/'), name)):
        io.mkdir(output / name, output)
    for name, raw in sorted(tree.items()):
        io.write(output / name, raw, output)
    return dict(kind='full_reader_whole_artifact_model_v1', files=len(tree),
        bytes=sum(map(len, tree.values())), projections=receipts,
        preparation_projection=prep_projection.receipt(),
        original_provider_conclusion_preserved=True, native_execution=False,
        source_host_authenticated=False, independent_reader_checked=False,
        whole_main_approved=False, release_accepted=False)
