"""I bind provisional reader bytes and close custody before publishing a result."""
from dataclasses import dataclass
from types import MappingProxyType

from .contracts import Ref, canonical, digest, integer, inventory, need, path, reference, sha

RAW_LIMIT = 512 * 1024 ** 2
DECODE_RESERVE = 8 * 1024 ** 2
MAX_READS = 16384
MAX_RETURNED = 8 * 1024 ** 3


@dataclass(frozen=True, slots=True)
class _TransactionSummary:
    inventory_sha256: str
    indexed_files: int
    indexed_bytes: int
    references: tuple
    directories: tuple
    logical_reads: int
    returned_bytes: int
    max_admitted_stage_bytes: int


class _Stage:
    __slots__ = ('_session', '_plan', '_cache', '_closed')

    def __init__(self, session, plan):
        self._session = session
        self._plan = plan
        self._cache = {}
        self._closed = False

    def __enter__(self):
        need(not self._closed and self._session._stage is self)
        return self

    def read(self, role):
        need(not self._closed and self._session._stage is self)
        try:
            need(type(role) is str and role in self._plan)
            ref = self._plan[role]
            if ref.path not in self._cache:
                self._cache[ref.path] = self._session._read(ref)
            self._session._bind(ref)
            return self._cache[ref.path]
        except BaseException:
            self._session._failed = True
            raise

    def __exit__(self, kind, error, traceback):
        self._cache.clear()
        self._closed = True
        self._session._stage = None
        if error is not None:
            self._session._failed = True
        return False


class _ReferenceSession:
    """I am internal to the closed reader, never a caller-selected byte backend."""
    def __init__(self, backend, backend_kind, *, registered_inventory=None):
        need(backend_kind in ('directory', 'zip'))
        if registered_inventory is not None:
            digest(registered_inventory)
        self._backend = backend
        self._kind = backend_kind
        self._expected = registered_inventory
        self._entered = False
        self._closed = False
        self._close_attempted = False
        self._failed = False
        self._indexed = False
        self._stage = None
        self._rows = None
        self._index = None
        self._inventory_sha = None
        self._directories = None
        self._refs = {}
        self._consumed = set()
        self._reads = 0
        self._returned = 0
        self._max_stage = 0
        self._summary = None

    def enter(self):
        need(not self._entered and not self._closed and not self._failed)
        try:
            # Outer orchestration owns cleanup even if __enter__ fails.
            self._backend.__enter__()
            self._entered = True
            rows = self._backend.index()
            index = inventory(rows)
            checksum = sha(canonical(rows))
            if self._expected is not None:
                need(checksum == self._expected)
            self._rows = rows
            self._index = MappingProxyType(index)
            self._inventory_sha = checksum
            self._directories = self._directory_snapshot()
            self._indexed = True
            return self
        except BaseException:
            self._failed = True
            raise

    def _directory_snapshot(self):
        # These are exact trusted backend implementations, not duck-typed public
        # inputs. The bootstrap pins their source and the orchestration chooses
        # the kind; no artifact object can implement this protocol.
        if self._kind == 'directory':
            names = set(self._backend.directories())
        else:
            names = set()
            for plan in self._backend._scan.plans:
                if plan[1] is True:
                    names.add(plan[0].rstrip('/'))
                name = plan[0].rstrip('/')
                pieces = name.split('/')
                names.update('/'.join(pieces[:n]) for n in range(1, len(pieces)))
        need(len(names) <= 4096)
        for name in names:
            path(name)
        return tuple(sorted(names))

    @property
    def rows(self):
        need(self._indexed and not self._failed and not self._closed)
        return self._rows

    @property
    def index(self):
        need(self._indexed and not self._failed and not self._closed)
        return self._index

    def ref(self, role, relative, limit):
        need(self._indexed and not self._failed and not self._closed)
        path(relative)
        integer(limit, 0, 1024 ** 3)
        need(relative in self._index)
        size, checksum = self._index[relative]
        need(size <= limit)
        return reference(role, relative, size, checksum)

    def stage(self, refs, *, persistent_bytes=0, decoded_copy_budget=0):
        need(self._indexed and not self._failed and not self._closed and self._stage is None)
        try:
            need(type(refs) is tuple and 0 < len(refs) <= MAX_READS)
            integer(persistent_bytes, 0, RAW_LIMIT)
            integer(decoded_copy_budget, 0, RAW_LIMIT)
            plan = {}
            unique = {}
            for ref in refs:
                self._check_ref(ref)
                need(ref.role not in plan)
                plan[ref.role] = ref
                unique[ref.path] = ref.bytes
            # I reserve two additional largest-read buffers for the current
            # backend chunks/join and child byte-copy transitions. Derived
            # Python objects remain bounded by parser caps and RLIMIT_AS.
            admitted = (sum(unique.values()) + 2 * max(unique.values(), default=0) +
                        persistent_bytes + decoded_copy_budget + DECODE_RESERVE)
            need(admitted <= RAW_LIMIT)
            self._max_stage = max(self._max_stage, admitted)
            self._stage = _Stage(self, MappingProxyType(plan))
            return self._stage
        except BaseException:
            self._failed = True
            raise

    def _check_ref(self, ref):
        need(type(ref) is Ref)
        need(reference(ref.role, ref.path, ref.bytes, ref.sha256) == ref)
        need(self._index.get(ref.path) == (ref.bytes, ref.sha256))

    def _bind(self, ref):
        self._check_ref(ref)
        prior = self._refs.get(ref.role)
        need(prior is None or prior == ref)
        self._refs[ref.role] = ref
        self._consumed.add(ref.path)

    def bind_opaque(self, ref):
        """I bind an explicitly schema-derived opaque role, not arbitrary files.

        Only integration schema adapters call me. The final CODE review freezes
        those call sites and their role/path source. Index and final verify hash
        the bytes; this method never gives those bytes executable authority.
        """
        need(self._indexed and not self._failed and not self._closed and self._stage is None)
        try:
            self._bind(ref)
        except BaseException:
            self._failed = True
            raise

    def _read(self, ref):
        need(not self._failed and not self._closed)
        self._check_ref(ref)
        need(self._reads < MAX_READS and self._returned + ref.bytes <= MAX_RETURNED)
        self._reads += 1
        self._returned += ref.bytes
        raw = self._backend.read(ref.path, ref.bytes)
        need(type(raw) is bytes and len(raw) == ref.bytes and sha(raw) == ref.sha256)
        return raw

    def finish(self, *, allowed_empty_directories):
        need(self._indexed and not self._failed and not self._closed and self._stage is None)
        try:
            need(type(allowed_empty_directories) is tuple)
            need(allowed_empty_directories == tuple(sorted(set(allowed_empty_directories))))
            allowed = set()
            for name in allowed_empty_directories:
                path(name)
                allowed.add(name)
            for name in self._index:
                pieces = name.split('/')
                allowed.update('/'.join(pieces[:n]) for n in range(1, len(pieces)))
            need(set(self._directories) <= allowed)
            need(self._consumed == set(self._index))
            need(self._directory_snapshot() == self._directories)
            summary = _TransactionSummary(
                self._inventory_sha, len(self._index), sum(size for size, _ in self._index.values()),
                tuple(self._refs[key] for key in sorted(self._refs)), self._directories,
                self._reads, self._returned, self._max_stage)
            # I publish no summary or semantic success before BOTH final custody
            # verification and successful close. No reads follow this point.
            self._backend.verify()
            self._close_attempted = True
            self._backend.close()
            self._closed = True
            self._summary = summary
            return summary
        except BaseException:
            self._failed = True
            raise

    def close_after_failure(self, primary):
        need(isinstance(primary, BaseException))
        self._failed = True
        if not self._closed and not self._close_attempted:
            self._close_attempted = True
            try:
                self._backend.close()
            except BaseException:
                # Cleanup cannot replace the exact original interrupt/refusal.
                pass
            finally:
                self._closed = True
        raise primary
