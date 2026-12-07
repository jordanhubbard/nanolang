"""I qualify provisioned registration plumbing with explicitly synthetic data.

I never install a production registry or authenticate a real collector/outcome.
My fixture bootstrap/manifest/authority inverses are retained before execution.
"""
import copy
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

ORIGIN = dict(repository='jordanhubbard/nanolang', run_id=99999999999,
              run_attempt=1, job_id=88888888888, job_name='modeled_future_diagnostic')
COLLECTOR = 'model-only-collector-v1'
REGISTRATION = 'model-only-registration-v1'


def need(value):
    if not value:
        raise RuntimeError('I refuse my synthetic registration fixture.')


def encode(value):
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=True,
                       allow_nan=False) + '\n').encode('ascii')


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def pin(raw):
    return dict(bytes=len(raw), sha256=sha(raw))


def collect_fixture(raw, expected_sha, expected_origin):
    """I validate a pinned MODEL outcome, never a live API or host statement."""
    need(type(raw) is bytes and sha(raw) == expected_sha)
    value = json.loads(raw)
    need(type(value) is dict and set(value) ==
         {'schema', 'fixture_only', 'origin', 'wait', 'job_conclusion', 'zip', 'inventory_sha256'})
    need(type(value['schema']) is int and value['schema'] == 1 and value['fixture_only'] is True)
    origin = value['origin']
    need(type(origin) is dict and set(origin) == set(expected_origin) and origin == expected_origin)
    for key in ('run_id', 'run_attempt', 'job_id'):
        need(type(origin[key]) is int and origin[key] > 0)
    need(value['wait'] == {'terminal': True, 'returncode': 0} and
         type(value['wait']['terminal']) is bool and type(value['wait']['returncode']) is int)
    need(value['job_conclusion'] == 'success')
    archive = value['zip']
    need(type(archive) is dict and set(archive) == {'bytes', 'sha256'} and
         type(archive['bytes']) is int and 0 < archive['bytes'] <= 8 * 1024**3)
    for digest in (archive['sha256'], value['inventory_sha256']):
        need(type(digest) is str and len(digest) == 64 and all(c in '0123456789abcdef' for c in digest))
    return value


def prepare(manifest_raw, authority_raw, bootstrap_raw, fixture_inputs, probe_pin, target):
    """I return exact test-only variants; my parent retains all original bytes."""
    manifest = json.loads(manifest_raw)
    need(manifest['collector_ids'] == [] and manifest['collector_package_sha256'] == '0' * 64)
    old_root = b"TRUST_ROOT = '/etc/nanolang/reader-trust'"
    new_root = ('TRUST_ROOT = ' + repr(str(target / 'fixture'))).encode()
    need(authority_raw.count(old_root) == 1)
    authority_variant = authority_raw.replace(old_root, new_root, 1)
    need(authority_variant.replace(new_root, old_root, 1) == authority_raw)
    outcome = dict(schema=1, fixture_only=True, origin=ORIGIN,
        wait=dict(terminal=True, returncode=0), job_conclusion='success',
        zip={k: fixture_inputs['zip'][k] for k in ('bytes', 'sha256')},
        inventory_sha256=fixture_inputs['inventory_sha256'])
    outcome_raw = encode(outcome)
    admitted = collect_fixture(outcome_raw, sha(outcome_raw), ORIGIN)
    provisioning = dict(kind='model_only_provisioning_v1', fixture_only=True,
        expected_origin=ORIGIN, outcome_pin=pin(outcome_raw),
        original_authority=pin(authority_raw), original_manifest=pin(manifest_raw),
        probe_pin=probe_pin)
    provisioning_raw = encode(provisioning)
    manifest['files']['core/authority.py'] = pin(authority_variant)
    manifest['files']['fixture/outcome.json'] = pin(outcome_raw)
    manifest['files']['fixture/provisioning.json'] = pin(provisioning_raw)
    manifest['collector_ids'] = [COLLECTOR]
    manifest['collector_package_sha256'] = probe_pin['sha256']
    fixture_manifest = encode(manifest)
    record = dict(registration_id=REGISTRATION, repository=ORIGIN['repository'],
        product_commit='9d7ce352cabbc374fae0e3d7bfbe5f21908f66c3',
        product_tree='b1c806d7b08aae74c908de94859d82bcddac6c2e',
        observer_manifest_sha256=manifest['observer_manifest_sha256'],
        policy_sha256=manifest['files'][manifest['policy']]['sha256'],
        entry_sha256=manifest['entry_sha256'], bootstrap_sha256=manifest['bootstrap_sha256'],
        collector_id=COLLECTOR, collector_package_sha256=probe_pin['sha256'],
        collector_receipt_sha256=sha(outcome_raw),
        **{k: ORIGIN[k] for k in ('run_id', 'run_attempt', 'job_id', 'job_name')},
        entry_wait_returncode=admitted['wait']['returncode'], job_conclusion=admitted['job_conclusion'],
        zip_bytes=admitted['zip']['bytes'], zip_sha256=admitted['zip']['sha256'],
        inventory_sha256=admitted['inventory_sha256'],
        whole_main_review_sha256=sha(b'I model a review identifier; I grant no whole-main authority.'),
        native_qualification_sha256=sha(b'I model a native identifier; I grant no native authority.'))
    registry = dict(schema=1, reader_package_sha256=sha(fixture_manifest),
        interpreter_policy_sha256=manifest['files'][manifest['stdlib_policy']]['sha256'],
        collector_package_sha256=probe_pin['sha256'], records=[record])
    registry_raw = encode(registry)
    bootstrap_variant = bootstrap_raw
    replacements = (
        (b'MANIFEST_SHA256 = ' + repr(sha(manifest_raw)).encode(),
         b'MANIFEST_SHA256 = ' + repr(sha(fixture_manifest)).encode()),
    )
    # I obtain the old registry literal from the pinned bootstrap, never a guess.
    lines = bootstrap_raw.splitlines()
    old_registry = [line for line in lines if line.startswith(b'REGISTRY_SHA256 = ')]
    old_size = [line for line in lines if line.startswith(b'REGISTRY_BYTES = ')]
    need(len(old_registry) == len(old_size) == 1)
    replacements += ((old_size[0], b'REGISTRY_BYTES = ' + str(len(registry_raw)).encode()),)
    replacements = replacements + ((old_registry[0], b'REGISTRY_SHA256 = ' + repr(sha(registry_raw)).encode()),)
    for old, new in replacements:
        need(bootstrap_variant.count(old) == 1)
        bootstrap_variant = bootstrap_variant.replace(old, new, 1)
    inverse = bootstrap_variant
    for old, new in reversed(replacements):
        need(inverse.count(new) == 1)
        inverse = inverse.replace(new, old, 1)
    need(inverse == bootstrap_raw)
    return dict(manifest=fixture_manifest, authority=authority_variant, bootstrap=bootstrap_variant,
        files={'fixture/outcome.json': outcome_raw, 'fixture/provisioning.json': provisioning_raw,
               'fixture/registry-v1.json': registry_raw},
        receipt=dict(kind='explicit_synthetic_registration_package_variant', model_only=True,
            source_host_authenticated=False, native_execution=False,
            authority_change_only_fixed_fixture_registry_root=True,
            bootstrap_change_only_manifest_and_registry_pins=True,
            original_manifest=pin(manifest_raw), fixture_manifest=pin(fixture_manifest),
            original_authority=pin(authority_raw), fixture_authority=pin(authority_variant),
            bootstrap_before=pin(bootstrap_raw), bootstrap_after=pin(bootstrap_variant),
            registry=pin(registry_raw)))


def qualify(entry, install, output, execution):
    """I exercise actual registration/closure, not external collector provenance."""
    install, output = Path(install), Path(output)
    core = sys.modules[entry.__package__ + '.loader']
    authority_module = sys.modules[entry.__package__ + '.authority']
    contracts = sys.modules[entry.__package__ + '.contracts']
    transaction = sys.modules[entry.__package__ + '.transaction']
    runtime = entry._runtime()
    need(runtime.authority_store is not None)
    def protected(relative, reference):
        return core._safe_file(str(install), relative, reference['bytes'], reference['sha256'], 16*1024**2)
    reference = execution['qualification']['registration-inputs.json']
    inputs = json.loads(protected('qualification/registration-inputs.json', reference))
    manifest_raw = (install / 'package-manifest.json').read_bytes()
    need(sha(manifest_raw) == runtime.package_sha256)
    manifest = json.loads(manifest_raw)
    provisioning = json.loads(protected('fixture/provisioning.json', manifest['files']['fixture/provisioning.json']))
    need(provisioning['fixture_only'] is True and provisioning['expected_origin'] == ORIGIN)
    outcome_raw = protected('fixture/outcome.json', provisioning['outcome_pin'])
    outcome = collect_fixture(outcome_raw, provisioning['outcome_pin']['sha256'], ORIGIN)
    checks = []
    def refused(action):
        try:
            action()
        except RuntimeError:
            return
        raise RuntimeError('I require an exact model collector refusal.')
    changed = copy.deepcopy(outcome); changed['origin']['run_attempt'] += 1
    raw = encode(changed)
    refused(lambda: collect_fixture(raw, sha(raw), ORIGIN))
    checks.append('stale attempt refuses even with matching outcome bytes')
    changed = copy.deepcopy(outcome); changed['origin']['repository'] = 'untrusted/example'
    raw = encode(changed)
    refused(lambda: collect_fixture(raw, sha(raw), ORIGIN))
    checks.append('wrong origin refuses even with matching outcome bytes')
    changed = copy.deepcopy(outcome); changed['wait']['returncode'] = 1
    raw = encode(changed)
    refused(lambda: collect_fixture(raw, sha(raw), ORIGIN))
    checks.append('nonzero terminal outcome refuses')
    refused(lambda: collect_fixture(outcome_raw + b' ', provisioning['outcome_pin']['sha256'], ORIGIN))
    checks.append('mutated collector bytes refuse before parsing')
    # A failed lookup latches the store. I isolate that negative in a real store
    # with the same immutable pins, preserving the positive runtime store.
    isolated = authority_module._AuthorityStore(runtime.authority_store._pins)
    try:
        isolated.issue_registered('unregistered-model-id')
    except contracts._Invalid:
        need(isolated._failed)
    else:
        raise RuntimeError('I require an unregistered identifier refusal.')
    checks.append('actual protected registry refuses unregistered identifier and latches')
    issued = runtime.authority_store.issue_registered(REGISTRATION)
    need(type(issued) is authority_module._RegisteredAuthority and
         issued.collector_receipt_sha256 == sha(outcome_raw) and
         issued.inventory_sha256 == inputs['inventory_sha256'])
    checks.append('actual authority admission binds protected registry and outcome identifier')
    observed = []
    original_finish = transaction._ReferenceSession.finish
    def finish(session, *args, **kwargs):
        result = original_finish(session, *args, **kwargs)
        need(session._closed and session._summary is result)
        observed.append(dict(closed=session._closed, inventory=result.inventory_sha256))
        return result
    results = []
    with patch.object(transaction._ReferenceSession, 'finish', finish):
        for transport, path in (('directory', inputs['artifact_root']), ('zip', inputs['zip']['path'])):
            before = len(observed)
            result = entry.read_registered(REGISTRATION, path, transport)
            need(type(result) is entry.ProductionResult and result.model_only is False and
                 result.registered_origin_authenticated is True and result.independent_full_reader_checked is True and
                 len(observed) == before + 1 and observed[-1]['closed'] is True and
                 result.transaction.inventory_sha256 == inputs['inventory_sha256'] and
                 result.transaction.indexed_files == 378 and
                 result.native_execution is result.product_accepted is result.release_accepted is False)
            results.append(dict(transport=transport, inventory_sha256=result.transaction.inventory_sha256,
                                indexed_files=result.transaction.indexed_files, closed_before_return=True))
            checks.append('fixture-only registered ' + transport + ' read returns after verified closure')
    for method in ('verify', 'close'):
        original_method = getattr(entry.Tree, method)
        events = []
        def fail_after_actual(backend, _original=original_method):
            result = _original(backend)
            events.append(dict(actual_method_returned=True, root_closed=backend._root_fd is None))
            raise RuntimeError('I inject only after my actual registered backend ' + method + '.')
        with patch.object(entry.Tree, method, fail_after_actual):
            try:
                entry.read_registered(REGISTRATION, inputs['artifact_root'], 'directory')
            except contracts.ArtifactRefusal:
                need(len(events) == 1 and events[0]['actual_method_returned'] is True)
                if method == 'close':
                    need(events[0]['root_closed'] is True)
            else:
                raise RuntimeError('I require registered backend failure to publish no result.')
        checks.append('actual registered backend ' + method + ' failure publishes no result')
    # I intentionally publish no ProductionResult or native/provenance boolean.
    report = dict(kind='synthetic_provisioned_registration_plumbing', complete=True,
        checks=checks, count=len(checks), fixture_only=True, transports=results,
        outcome=pin(outcome_raw), registered_result_objects_published=False,
        actual_production_accepted=False, real_collector_authenticated=False,
        source_host_authenticated=False, independent_full_reader_checked=False,
        native_execution=False, security_accepted=False, platform_accepted=False,
        product_accepted=False, release_accepted=False, selected_epoch_changed=False)
    with (output / 'registration-probe.json').open('xb') as stream:
        stream.write(encode(report))
    return dict(complete=True, registered_probe_checked=True, count=len(checks),
                whole_artifact_graph_tested=False, native_execution=False,
                independent_full_reader_checked=False)
