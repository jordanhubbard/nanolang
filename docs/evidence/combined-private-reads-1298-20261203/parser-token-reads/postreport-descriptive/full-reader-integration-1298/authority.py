"""I admit only a bootstrap-pinned registry; I do not authenticate API receipts."""
from dataclasses import dataclass
import re

from .contracts import canonical, digest, document, integer, keys, need, sha
from .loader import _Pin, _safe_file

TRUST_ROOT = '/etc/nanolang/reader-trust'
REGISTRY_NAME = 'registry-v1.json'
MAX_REGISTRY = 1024 * 1024
REPOSITORY = 'jordanhubbard/nanolang'
PRODUCT = '9d7ce352cabbc374fae0e3d7bfbe5f21908f66c3'
TREE = 'b1c806d7b08aae74c908de94859d82bcddac6c2e'
ORIGINAL_RUN = 47308684183
ORIGINAL_JOB = 144958147517
ORIGINAL_ARTIFACT = 15830416017
OBSERVER_MANIFEST = '89f5b5c7674a96c88b4046c7080024f79122b81d667a6814e4434cc35c0b98eb'
OBSERVER_POLICY = '5870c302a90c577dc63630ee270352e8c8fb3ab04e67fa5f29663a0db2557105'
REGISTRY_KEYS = ('schema', 'reader_package_sha256', 'interpreter_policy_sha256',
                 'collector_package_sha256', 'records')
RECORD_KEYS = ('registration_id', 'repository', 'product_commit', 'product_tree',
               'observer_manifest_sha256', 'policy_sha256', 'entry_sha256',
               'bootstrap_sha256', 'collector_id', 'collector_package_sha256',
               'collector_receipt_sha256', 'run_id', 'run_attempt', 'job_id',
               'job_name', 'entry_wait_returncode', 'job_conclusion', 'zip_bytes',
               'zip_sha256', 'inventory_sha256', 'whole_main_review_sha256',
               'native_qualification_sha256')
HASH_KEYS = ('observer_manifest_sha256', 'policy_sha256', 'entry_sha256',
             'bootstrap_sha256', 'collector_package_sha256',
             'collector_receipt_sha256', 'zip_sha256', 'inventory_sha256',
             'whole_main_review_sha256', 'native_qualification_sha256')


@dataclass(frozen=True, slots=True)
class _BootstrapPins:
    """I am installed bootstrap data, never an artifact/public API argument."""
    registry: _Pin
    reader_package_sha256: str
    interpreter_policy_sha256: str
    collector_package_sha256: str
    collector_ids: tuple
    entry_sha256: str
    bootstrap_sha256: str


@dataclass(frozen=True, slots=True)
class _RegisteredAuthority:
    registration_id: str
    registry_sha256: str
    record_sha256: str
    run_id: int
    run_attempt: int
    job_id: int
    job_name: str
    zip_bytes: int
    zip_sha256: str
    inventory_sha256: str
    entry_sha256: str
    bootstrap_sha256: str
    collector_receipt_sha256: str
    whole_main_review_sha256: str
    native_qualification_sha256: str


def _identifier(value):
    need(type(value) is str and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,79}', value)
         is not None)
    return value


class _AuthorityStore:
    """I issue internal capabilities from one installed, immutable policy domain.

    The bootstrap validates its own package/interpreter pins before constructing
    me. Its compiled registry pin authenticates provisioning policy, not the API
    events themselves. No artifact/CLI input may construct or supply these pins.
    """
    def __init__(self, pins):
        need(type(pins) is _BootstrapPins and type(pins.registry) is _Pin)
        need(pins.registry.relative == REGISTRY_NAME and
             type(pins.registry.size) is int and 0 < pins.registry.size <= MAX_REGISTRY)
        for value in (pins.registry.sha256, pins.reader_package_sha256,
                      pins.interpreter_policy_sha256, pins.collector_package_sha256,
                      pins.entry_sha256, pins.bootstrap_sha256):
            digest(value)
        need(type(pins.collector_ids) is tuple and len(pins.collector_ids) <= 64 and
             len(set(pins.collector_ids)) == len(pins.collector_ids))
        for identifier in pins.collector_ids:
            _identifier(identifier)
        self._pins = pins
        self._failed = False

    def _record(self, value):
        keys(value, RECORD_KEYS)
        _identifier(value['registration_id'])
        _identifier(value['collector_id'])
        _identifier(value['job_name'])
        for key in HASH_KEYS:
            digest(value[key])
        need(value['repository'] == REPOSITORY and value['product_commit'] == PRODUCT
             and value['product_tree'] == TREE)
        need(value['observer_manifest_sha256'] == OBSERVER_MANIFEST and
             value['policy_sha256'] == OBSERVER_POLICY and
             value['entry_sha256'] == self._pins.entry_sha256 and
             value['bootstrap_sha256'] == self._pins.bootstrap_sha256)
        need(value['collector_package_sha256'] == self._pins.collector_package_sha256
             and value['collector_id'] in self._pins.collector_ids)
        for key in ('run_id', 'run_attempt', 'job_id'):
            integer(value[key], 1, (1 << 63) - 1)
        need(value['run_id'] != ORIGINAL_RUN and value['job_id'] != ORIGINAL_JOB)
        integer(value['entry_wait_returncode'], 0, 0)
        need(value['job_conclusion'] == 'success')
        integer(value['zip_bytes'], 1, 8 * 1024 ** 3)
        # Receipt/review/native hashes are pinned provenance identifiers. Their
        # independent verification is mandatory at the provisioning gate; I do
        # not turn an unregistered self-declared hash into that verification.
        return value

    def issue_registered(self, registration_id):
        need(not self._failed)
        try:
            _identifier(registration_id)
            pin = self._pins.registry
            raw = _safe_file(TRUST_ROOT, REGISTRY_NAME, pin.size, pin.sha256, MAX_REGISTRY)
            value = document(raw, MAX_REGISTRY, depth=8, tokens=10000, string=4096)
            keys(value, REGISTRY_KEYS)
            integer(value['schema'], 1, 1)
            for key in ('reader_package_sha256', 'interpreter_policy_sha256',
                        'collector_package_sha256'):
                digest(value[key])
                need(value[key] == getattr(self._pins, key))
            rows = value['records']
            need(type(rows) is list and len(rows) <= 64)
            seen = set()
            selected = None
            for row in rows:
                row = self._record(row)
                key = row['registration_id']
                need(key not in seen)
                seen.add(key)
                if key == registration_id:
                    selected = row
            need(selected is not None)
            return _RegisteredAuthority(
                registration_id, sha(raw), sha(canonical(selected)),
                selected['run_id'], selected['run_attempt'], selected['job_id'],
                selected['job_name'], selected['zip_bytes'], selected['zip_sha256'],
                selected['inventory_sha256'], selected['entry_sha256'],
                selected['bootstrap_sha256'], selected['collector_receipt_sha256'],
                selected['whole_main_review_sha256'], selected['native_qualification_sha256'])
        except BaseException:
            self._failed = True
            raise
