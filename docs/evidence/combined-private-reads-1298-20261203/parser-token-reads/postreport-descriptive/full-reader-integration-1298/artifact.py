"""I compose an entire reported artifact graph; origin qualification stays separate."""
from dataclasses import dataclass

from .contracts import canonical, document, integer, keys, need, reference, same, sha
from .held import verify_held
from .preparation import verify_preparation
from .product import verify_product
from .reports import disk_guard, verify_report
from .samplers import retained_row, verify_sampler

MIB = 1024 ** 2
LABELS = ('live', 'wrong-parent', 'nonfatal', 'alarm', 'forced', 'held-writer')
ORDERS = {
    'live': ('fixture', 'live-pre', 'sample', 'live-post', 'owned-zombie', 'owned-absent'),
    'wrong-parent': ('parent-a', 'parent-a-pre', 'parent-b', 'parent-b-pre', 'wrong-parent-query', 'parent-a-post', 'parent-b-post'),
    'nonfatal': ('nonfatal', 'nonfatal-pre', 'nonfatal-post'),
    'alarm': ('fixture', 'alarm-pre', 'sample', 'alarm-mid', 'alarm-zombie', 'alarm-absent'),
    'forced': ('fixture', 'forced-pre', 'sample', 'forced-mid', 'forced-post'),
}
FIXTURES = {'live': ('fixture',), 'wrong-parent': ('parent-a', 'parent-b'),
            'nonfatal': ('nonfatal',), 'alarm': ('fixture',), 'forced': ('fixture',),
            'held-writer': ('held-parent',)}
ROOT_INPUTS = (('ready', 'entry-ready.json', 2 * MIB), ('run', 'run-envelope.json', 2 * MIB),
               ('manifest', 'verified-bundle/manifest.json', MIB),
               ('inventory', 'verified-bundle/inventory.json', 2 * MIB),
               ('prepared', 'documents/prepared.json', 64 * MIB))
EMPTY_DIRECTORIES = ('single-product', 'single-product/observer', 'single-product/product',
                     'single-product/product/tmp')


@dataclass(frozen=True, slots=True)
class _GraphSummary:
    source_uid: int
    controller_pid: int
    root_inventory_sha256: str
    preparation: object
    controls: tuple
    raw_relations: tuple
    product: object
    model_only: bool


def _normalize_refs(session, refs, namespace, expected_type):
    for ref in refs:
        need(type(ref) is expected_type)
        session.bind_opaque(reference(namespace + ':' + ref.role,
                                      ref.path, ref.bytes, ref.sha256))


def _streams(session, route, owner):
    rows = owner['processes']
    if route == 'held-writer':
        need(type(rows) is list and 4 <= len(rows) <= 6)
        labels = ('held-parent', 'held-pre', 'held-detached',
                  *('held-absence-' + str(n) for n in range(len(rows) - 3)))
    else:
        labels = ORDERS[route]
    need(type(rows) is list and tuple(row.get('label') for row in rows) == labels)
    refs = []
    for label in labels:
        cap = (8192 if label in ('sample', 'held-parent') else MIB if label in FIXTURES[route]
               else 24576)
        for channel in ('stdout', 'stderr'):
            relative = 'controls/' + route + '/capture/' + label + '.' + channel
            refs.append(session.ref('control-stream:' + route + ':' + label + ':' + channel,
                                    relative, cap))
    return tuple(refs)


def _control(runtime, session, route, root_raw, prepared, persistent):
    controls = runtime.controls
    metadata = (session.ref('control-doc:' + route, 'documents/' + route + '.json', 64 * MIB),
                session.ref('control-owner:' + route, 'controls/' + route + '/manifest.json', 32 * MIB))
    with session.stage(metadata, persistent_bytes=persistent) as stage:
        raw_doc = stage.read(metadata[0].role)
        raw_owner = stage.read(metadata[1].role)
        doc = controls.callable('reader_control_document', '_json')(raw_doc)
        owner = controls.callable('reader_control_capture', '_owner_json')(raw_owner)
    data = doc['data']
    refs = list(_streams(session, route, owner))
    helper = 'owned_held_writer' if route == 'held-writer' else 'owned_fixture'
    image_relative = 'fixed-preparation/' + ('held-helper' if route == 'held-writer' else 'helpers') + '/' + helper
    image_ref = session.ref('control-image:' + route, image_relative, 64 * MIB)
    refs.append(image_ref)
    report_relative = 'controls/' + route + '/sample.txt'
    report_ref = None
    if route in ('live', 'alarm', 'forced') and report_relative in session.index:
        report_ref = session.ref('control-report:' + route, report_relative, 64 * MIB)
        refs.append(report_ref)
    with session.stage(tuple(refs), persistent_bytes=persistent + len(raw_doc) + len(raw_owner),
                       decoded_copy_budget=65536) as stage:
        rawmap = {ref.path: stage.read(ref.role) for ref in refs if ref is not image_ref and ref is not report_ref}
        image = stage.read(image_ref.role)
        need(sha(image) == prepared['helpers'][helper]['image']['sha256'])
        raw_report = None if report_ref is None else stage.read(report_ref.role)
        result = controls.callable('reader_control_document', 'verify_policy_document')(
            route, root_raw['ready'], root_raw['run'], root_raw['manifest'], root_raw['inventory'],
            runtime.policy_raw, root_raw['prepared'], raw_doc, raw_owner,
            tuple(sorted(rawmap.items())), session.rows)
        need(type(result) is controls.callable('reader_control_document', 'Result') and
             result.control == route and result.prepared_sha256 == sha(root_raw['prepared']))
        raw_results = []
        if route in ('live', 'alarm', 'forced'):
            raw_results.append(verify_sampler(runtime.parsers, controls, route, data, owner, rawmap))
            parent = retained_row(owner, 'fixture')
            need(same(data['independent_parent_exit'], parent['exit_observation']))
            raw_results.append(verify_report(runtime.parsers, route, data, raw_report=raw_report,
                image=image, pre_query=rawmap.get('controls/' + route + '/capture/live-pre.stdout'),
                post_query=rawmap.get('controls/' + route + '/capture/live-post.stdout'), fixture_row=parent))
        elif route == 'held-writer':
            parent = retained_row(owner, 'held-parent')
            raw_results.append(verify_held(runtime.parsers, data, owner, rawmap))
            disk_guard(data['disk_guard'], image_sha256=sha(image),
                       executable=parent['argv'][0], owner_row=parent)
        else:
            for label in FIXTURES[route]:
                parent = retained_row(owner, label)
                custody = data['fixture_custody'][label]
                disk_guard(custody['disk_guard'], image_sha256=sha(image),
                           executable=parent['argv'][0], owner_row=parent)
                need(same(custody['independent_parent_exit'], parent['exit_observation']))
    return result, tuple(raw_results)


def _product(runtime, session, root_raw, prepared, controller_pid, persistent):
    metadata = (session.ref('product-document', 'documents/product.json', 64 * MIB),
                session.ref('product-packet', 'single-product/observer/product-packet.json', 64 * MIB),
                session.ref('product-owner', 'single-product/observer/capture-manifest.json', 32 * MIB))
    with session.stage(metadata, persistent_bytes=persistent) as stage:
        raw_doc, raw_packet, raw_owner = (stage.read(ref.role) for ref in metadata)
        packet = document(raw_packet, 64 * MIB)
        owner = runtime.controls.callable('reader_control_capture', '_owner_json')(raw_owner)
    refs = []
    for label in ('compiler', 'pre-query', 'sample', 'post-query'):
        cap = 8 * MIB if label == 'compiler' else 8192 if label == 'sample' else 24576
        for channel in ('stdout', 'stderr'):
            relative = 'single-product/observer/capture/' + label + '.' + channel
            refs.append(session.ref('product-stream:' + label + ':' + channel, relative, cap))
    image_ref = session.ref('product-image', 'fixed-preparation/inputs/images/nanoc_c', 256 * MIB)
    report_ref = session.ref('product-report', 'single-product/observer/sample.txt', 64 * MIB)
    refs.extend((image_ref, report_ref))
    with session.stage(tuple(refs), persistent_bytes=persistent + len(raw_doc) + len(raw_packet) + len(raw_owner),
                       decoded_copy_budget=32 * MIB) as stage:
        streams = {ref.path: stage.read(ref.role) for ref in refs if ref not in (image_ref, report_ref)}
        image = stage.read(image_ref.role)
        need(sha(image) == prepared['retained_inputs']['files']['images/nanoc_c']['expected_sha256'])
        return verify_product(runtime.parsers, runtime.controls, packet,
            packet_raw=raw_packet, document_raw=raw_doc, owner=owner, owner_raw=raw_owner,
            streams=streams, image=image, raw_report=stage.read(report_ref.role),
            prepared=prepared, controller_pid=controller_pid)


def verify_graph(runtime, session, *, authority=None):
    """I take only the trusted bootstrap's runtime and an already held session."""
    refs = tuple(session.ref('root-read:' + name, relative, limit) for name, relative, limit in ROOT_INPUTS)
    with session.stage(refs) as stage:
        raw = {name: stage.read(ref.role) for (name, _, _), ref in zip(ROOT_INPUTS, refs)}
    persistent = sum(map(len, raw.values())) + len(runtime.policy_raw)
    need(persistent <= 16 * MIB)
    root = runtime.controls.callable('reader_roots', 'verify')(
        raw['ready'], raw['run'], raw['manifest'], raw['inventory'], session.rows,
        runtime.manifest_sha256)
    need(type(root) is runtime.controls.callable('reader_roots', 'Result'))
    ready = document(raw['ready'], 2 * MIB)
    run = document(raw['run'], 2 * MIB)
    need(ready['controls'] == run['controls'] == list(LABELS))
    need(ready['entry_sha256'] == runtime.entry_sha256 and
         ready['bootstrap_sha256'] == runtime.bootstrap_sha256 and
         sha(runtime.policy_raw) == runtime.policy_sha256 and
         sha(raw['manifest']) == runtime.manifest_sha256)
    prepared = runtime.prep.callable('reader_inputs', '_json')(raw['prepared'], 64 * MIB)
    if authority is not None:
        need(ready['entry_sha256'] == authority.entry_sha256 and
             ready['bootstrap_sha256'] == authority.bootstrap_sha256)
        job = prepared['source']['job']
        need(job['GITHUB_RUN_ID'] == str(authority.run_id) and
             job['GITHUB_RUN_ATTEMPT'] == str(authority.run_attempt) and
             job['GITHUB_JOB'] == authority.job_name and
             job['GITHUB_REPOSITORY'] == 'jordanhubbard/nanolang')
    preparation = verify_preparation(runtime.prep, runtime.data, session, raw['prepared'],
                                      persistent_bytes=persistent)
    control_results = []
    raw_results = []
    controller_pid = None
    for route in LABELS:
        result, additions = _control(runtime, session, route, raw, prepared, persistent)
        if controller_pid is None:
            controller_pid = result.controller_pid
        need(result.controller_pid == controller_pid and
             result.reported_effective_uid == root.reported_effective_uid)
        control_results.append(result)
        raw_results.extend(additions)
    product = _product(runtime, session, raw, prepared, controller_pid, persistent)
    identities = tuple(result.capture.source_publication_identity for result in control_results)
    need(len(set((*identities, product.source_publication_identity))) == len(LABELS) + 1)
    # Schema-derived root references account for exact declared bundle/copy
    # bytes; semantic documents/resources were independently consumed above.
    _normalize_refs(session, root.references, 'root', runtime.controls.callable('reader_roots', 'Reference'))
    optional_output = 'single-product/product/emitter'
    if optional_output in session.index:
        session.bind_opaque(session.ref('compiler-output:emitter', optional_output, 256 * MIB))
    return _GraphSummary(root.reported_effective_uid, controller_pid, sha(canonical(session.rows)),
                         preparation, tuple(control_results), tuple(raw_results), product,
                         authority is None)
