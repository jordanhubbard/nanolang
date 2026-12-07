"""I expose separate model and registered artifact reads after trusted bootstrap."""
from dataclasses import dataclass
import os
import resource
import sys

from .artifact import EMPTY_DIRECTORIES, verify_graph
from .authority import _AuthorityStore, _RegisteredAuthority
from .contracts import digest, integer, need, refuse
from .loader import _PinnedLoader
from .transaction import _ReferenceSession
from .tree import Tree

ADDRESS_LIMIT = 8 * 1024 ** 3
_RUNTIME = None


@dataclass(frozen=True, slots=True)
class _Runtime:
    prep: _PinnedLoader
    controls: _PinnedLoader
    parsers: _PinnedLoader
    data: object
    zip_tree: type
    policy_raw: bytes
    policy_sha256: str
    manifest_sha256: str
    entry_sha256: str
    bootstrap_sha256: str
    package_sha256: str
    authority_store: _AuthorityStore | None


@dataclass(frozen=True, slots=True)
class ModelExpectations:
    zip_bytes: int | None = None
    zip_sha256: str | None = None
    inventory_sha256: str | None = None


@dataclass(frozen=True, slots=True)
class ModelResult:
    graph: object
    transaction: object
    trusted_package_sha256: str
    reported_artifact_graph_checked: bool = True
    model_only: bool = True
    registered_origin_authenticated: bool = False
    independent_full_reader_checked: bool = False
    whole_main_approved: bool = False
    source_host_authenticated: bool = False
    clock_authenticated: bool = False
    native_execution: bool = False
    security_accepted: bool = False
    platform_accepted: bool = False
    product_accepted: bool = False
    release_accepted: bool = False


@dataclass(frozen=True, slots=True)
class ProductionResult:
    graph: object
    transaction: object
    trusted_package_sha256: str
    registration_id: str
    registered_record_sha256: str
    registered_whole_main_review_sha256: str
    registered_native_qualification_sha256: str
    reported_artifact_graph_checked: bool = True
    model_only: bool = False
    registered_origin_authenticated: bool = True
    independent_full_reader_checked: bool = True
    # I read a registered diagnostic. I do not execute native code or silently
    # turn its diagnostic/compiler result into broader product/release approval.
    whole_main_approved: bool = False
    source_host_authenticated: bool = False
    clock_authenticated: bool = False
    native_execution: bool = False
    security_accepted: bool = False
    platform_accepted: bool = False
    product_accepted: bool = False
    release_accepted: bool = False


def _bind_runtime(runtime):
    """Only my independently pinned installed bootstrap calls this once.

    Arbitrary Python execution inside this process is trusted code, not an
    artifact-input boundary. Public APIs never take a runtime, store or callback.
    """
    global _RUNTIME
    need(_RUNTIME is None and type(runtime) is _Runtime)
    for namespace, loader in (('prep', runtime.prep), ('controls', runtime.controls),
                              ('parsers', runtime.parsers)):
        need(type(loader) is _PinnedLoader and loader._prefix == '_nanoreader_' + namespace)
    for value in (runtime.policy_sha256, runtime.manifest_sha256, runtime.entry_sha256,
                  runtime.bootstrap_sha256, runtime.package_sha256):
        digest(value)
    need(type(runtime.policy_raw) is bytes and len(runtime.policy_raw) <= 16 * 1024 ** 2)
    need(runtime.authority_store is None or type(runtime.authority_store) is _AuthorityStore)
    _RUNTIME = runtime


def _runtime():
    need(sys.platform.startswith('linux') and type(_RUNTIME) is _Runtime)
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    need(type(soft) is int and type(hard) is int and soft == hard == ADDRESS_LIMIT)
    return _RUNTIME


def _path(value):
    need(type(value) is str and value.startswith('/') and value != '/' and
         not value.endswith('/') and '//' not in value and len(value.encode('utf-8')) <= 4096)
    need(all(part not in ('', '.', '..') for part in value[1:].split('/')))
    need(not any(ord(char) < 32 or 127 <= ord(char) <= 159 for char in value))


def _read(runtime, artifact_path, transport, *, authority, expectations):
    _path(artifact_path)
    need(type(transport) is str and transport in ('directory', 'zip'))
    need((type(authority) is _RegisteredAuthority and expectations is None) or
         (authority is None and type(expectations) is ModelExpectations))
    expected_inventory = authority.inventory_sha256 if authority is not None else expectations.inventory_sha256
    if expected_inventory is not None:
        digest(expected_inventory)
    descriptor = None
    session = None
    try:
        if transport == 'directory':
            if expectations is not None:
                need(expectations.zip_bytes is None and expectations.zip_sha256 is None)
            backend = Tree(artifact_path)
        else:
            size = authority.zip_bytes if authority is not None else expectations.zip_bytes
            checksum = authority.zip_sha256 if authority is not None else expectations.zip_sha256
            integer(size, 1, 8 * 1024 ** 3)
            digest(checksum)
            descriptor = os.open(artifact_path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
            backend = runtime.zip_tree(descriptor, size=size, sha256=checksum)
        session = _ReferenceSession(backend, transport, registered_inventory=expected_inventory)
        session.enter()
        if descriptor is not None:
            owned = descriptor
            descriptor = None
            os.close(owned)
        graph = verify_graph(runtime, session, authority=authority)
        transaction = session.finish(allowed_empty_directories=EMPTY_DIRECTORIES)
        # session.finish verifies the complete graph's bytes, closes the backend
        # successfully and returns no success before both operations complete.
        if authority is None:
            need(graph.model_only is True)
            return ModelResult(graph, transaction, runtime.package_sha256)
        need(graph.model_only is False)
        return ProductionResult(graph, transaction, runtime.package_sha256,
                                authority.registration_id, authority.record_sha256,
                                authority.whole_main_review_sha256,
                                authority.native_qualification_sha256)
    except BaseException as primary:
        if descriptor is not None:
            owned = descriptor
            descriptor = None
            try:
                os.close(owned)
            except BaseException:
                pass
        if session is not None:
            session.close_after_failure(primary)
        raise


def read_registered(registration_id, artifact_path, transport):
    value = None
    ok = False
    try:
        runtime = _runtime()
        need(runtime.authority_store is not None)
        # No backend/path open is possible until the fixed installed policy has
        # admitted the registration. Artifact bytes never supply these pins.
        authority = runtime.authority_store.issue_registered(registration_id)
        value = _read(runtime, artifact_path, transport, authority=authority, expectations=None)
        ok = True
    except Exception:
        pass
    if not ok:
        refuse()
    return value


def read_model(artifact_path, transport, expectations):
    value = None
    ok = False
    try:
        runtime = _runtime()
        need(type(expectations) is ModelExpectations)
        value = _read(runtime, artifact_path, transport, authority=None, expectations=expectations)
        ok = True
    except Exception:
        pass
    if not ok:
        refuse()
    return value
