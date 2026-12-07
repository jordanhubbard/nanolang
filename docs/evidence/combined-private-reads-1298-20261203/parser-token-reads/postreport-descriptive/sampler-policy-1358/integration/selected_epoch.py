"""I bind my current external source/data selector; I authorize no native run."""
import collections,hashlib,os,stat,sys,types
from pathlib import Path
LOCATION='docs/evidence/combined-private-reads-1298-20261203/parser-token-reads/postreport-descriptive/sampler-policy-1358/integration/selected_epoch.py'
SELECTOR='docs/evidence/combined-private-reads-1298-20261203/parser-token-reads/postreport-descriptive/sampler-policy-1358/integration/selection.py'
SELECTOR_SHA256='2f95652bb7e380710420b946c0e5a284c314960fe2c9dd658122fcefd1061350'
SELECTOR_BYTES=21039
MAX_FILE=1024**2
MAX_REPORT=16*1024**2
_CURRENT=None
_INITIAL=None
class CurrentSelectionRefusal(RuntimeError):pass
class _Invalid(Exception):pass
def _need(ok,reason=None):
    if not ok:raise _Invalid()
def _sha(raw):return hashlib.sha256(raw).hexdigest()
def _mark(status):
    values=tuple(getattr(status,n) for n in ('st_dev','st_ino','st_mode','st_uid','st_gid','st_nlink','st_size','st_mtime_ns','st_ctime_ns'))
    _need(all(type(v) is int for v in values),'selected_identity');return values
Snapshot=collections.namedtuple('CurrentSnapshot','path raw identity')
def _snapshot(path,limit,*,allow_root=False):
    _need(type(limit) is int and 0<limit<=MAX_REPORT,'selected_limit');fd=None;primary=None
    try:
        fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK|os.O_CLOEXEC)
        status=os.fstat(fd);before=_mark(status)
        _need(stat.S_ISREG(status.st_mode) and status.st_uid in ((0,os.geteuid()) if allow_root else (os.geteuid(),)) and not status.st_mode&0o022 and status.st_nlink==1 and 0<=status.st_size<=limit,'selected_file')
        pieces=[];size=0
        while True:
            raw=os.read(fd,min(65536,limit+1-size))
            if not raw:break
            pieces.append(raw);size+=len(raw);_need(size<=limit,'selected_limit')
        raw=b''.join(pieces)
        _need(size==status.st_size and _mark(os.fstat(fd))==before and _mark(os.lstat(path))==before and path==path.resolve(strict=True),'selected_identity')
        return Snapshot(str(path),raw,before)
    except BaseException as error:primary=error;raise
    finally:
        if fd is not None:
            owned=fd;fd=None
            try:os.close(owned)
            except BaseException:
                if primary is None:raise
                try:primary.add_note('I also fail to close my selected source descriptor.')
                except BaseException:pass
def _module():
    global _CURRENT,_INITIAL
    path=Path(__file__);_need(path.is_absolute() and path==path.resolve(strict=True))
    root=path.parents[7];_need(path==root/LOCATION)
    snapshot=_snapshot(root/SELECTOR,MAX_FILE)
    _need(len(snapshot.raw)==SELECTOR_BYTES and _sha(snapshot.raw)==SELECTOR_SHA256)
    if _CURRENT is None:
        name='_trusted_current_clock_selector';_need(name not in sys.modules)
        m=types.ModuleType(name);m.__file__=snapshot.path;sys.modules[name]=m
        installed=sys.modules;primary=None
        try:exec(compile(snapshot.raw,m.__file__,'exec',dont_inherit=True,optimize=sys.flags.optimize),m.__dict__)
        except BaseException as error:primary=error
        owned=sys.modules is installed and installed.get(name) is m
        if owned:del installed[name]
        if primary is not None:raise primary
        _need(owned)
        _CURRENT=m;_INITIAL=snapshot
    else:_need(snapshot.raw==_INITIAL.raw and snapshot.identity==_INITIAL.identity)
    return _CURRENT
def _call(name,*args):
    value=None;ok=False
    try:value=getattr(_module(),name)(*args);ok=True
    except Exception:pass
    if not ok:
        try:raise CurrentSelectionRefusal('I refuse my current source and reader selection.') from None
        except CurrentSelectionRefusal as error:
            error.__cause__=None;error.__context__=None;error.__suppress_context__=True;raise
    return value
def select():return _call('select')
def probe(selection,action):return _call('probe',selection,action)
def reader(selection):return _call('reader',selection)
