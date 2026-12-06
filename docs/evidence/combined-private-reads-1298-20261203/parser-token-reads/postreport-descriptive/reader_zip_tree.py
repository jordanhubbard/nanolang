"""I return provisional member bytes from one held ZIP; I grant no run authority."""
import _thread
import os
import reader_zip as archive

MAX_READS=16384
MAX_RETURNED=8*1024**3

class ZipTreeRefusal(RuntimeError):pass
class _Invalid(RuntimeError):pass

def _need(ok):
    if not ok:raise _Invalid('I refuse my ZIP byte store.')

def _raise(primary=None):
    if primary is not None and not isinstance(primary,Exception):raise primary
    try:raise ZipTreeRefusal('I refuse my ZIP byte store.')
    except ZipTreeRefusal as error:
        error.__cause__=None;error.__context__=None
        raise


class ZipTree:
    def __init__(self,descriptor,*,size,sha256):
        if type(self) is not ZipTree:_raise()
        if hasattr(self,'_initialized'):
            self._failed=True;_raise()
        self._initialized=True;self._fd=None;self._owner=None;self._used=False
        self._entered=False;self._closed=False;self._failed=False;self._index_used=False;self._indexed=False
        self._reads=0;self._returned=0;self._checked=None;self._scan=None;self._files={}
        self._descriptor=descriptor;self._size=size;self._sha=sha256
        try:
            archive._arguments(descriptor,size,sha256)
            _need(type(MAX_READS) is int and MAX_READS>0 and type(MAX_RETURNED) is int and MAX_RETURNED>0)
            self._lock=_thread.allocate_lock()
        except BaseException as error:
            self._failed=True;_raise(error)

    def _close_fd(self):
        fd=self._fd;self._fd=None;self._entered=False;self._closed=True
        if fd is not None:os.close(fd)

    def _run(self,action,kind):
        if type(self) is not ZipTree:_raise()
        acquired=False;primary=None;value=None;enter_started=False
        try:
            acquired=self._lock.acquire(False);_need(acquired)
            _need(self._owner is None or self._owner==_thread.get_ident())
            if kind=='enter':
                _need(not self._used and not self._closed and not self._failed)
                self._used=True;self._owner=_thread.get_ident();enter_started=True
            elif kind!='close':
                _need(self._entered and not self._closed and not self._failed)
                if kind in ('read','verify','transport','finish'):_need(self._indexed)
                if kind=='index':_need(not self._index_used);self._index_used=True
            value=action()
            if kind!='close':_need(not self._failed)
        except BaseException as error:
            self._failed=True;primary=error
            if kind=='enter' and enter_started:
                try:self._close_fd()
                except BaseException:pass
        finally:
            if acquired:
                try:self._lock.release()
                except BaseException as error:
                    self._failed=True
                    if primary is None:primary=error
        if primary is not None:_raise(primary)
        return value

    def __enter__(self):
        def action():
            self._fd=os.dup(self._descriptor)
            self._identity=archive._admit(self._fd,self._size)
            self._entered=True
            return self
        return self._run(action,'enter')

    def _alive(self):_need(archive._mark(self._fd)==self._identity)

    def index(self):
        def action():
            self._alive();scan=archive._scan(self._fd,self._size,self._sha)
            _need(type(scan) is archive._Scan and scan.identity==self._identity)
            self._alive();self._scan=scan
            self._files={row[0]:row for row in scan.plans if row[1] is False}
            self._indexed=True
            return tuple((name,row[4],row[7]) for name,row in sorted(self._files.items()))
        return self._run(action,'index')

    def read(self,relative,limit):
        def action():
            _need(type(relative) is str and len(relative)<=archive.MAX_PATH and type(limit) is int and 0<=limit<=archive.MAX_MEMBER)
            name,directory,parts=archive._name(relative.encode('ascii'))
            _need(name==relative and not directory and name in self._files)
            row=self._files[name]
            _need(row[4]<=limit and self._reads<MAX_READS and self._returned+row[4]<=MAX_RETURNED)
            self._reads+=1;self._returned+=row[4];self._checked=None
            self._alive()
            value=archive._stream(self._fd,self._size,row[2],row[3],row[4],row[5],row[6],[0],collect_limit=limit)
            _need(type(value) is tuple and len(value)==2 and value[0]==row[7] and type(value[1]) is bytes and len(value[1])==row[4])
            self._alive();return value[1]
        return self._run(action,'read')

    def transport(self):
        def action():self._alive();return self._scan.result
        return self._run(action,'transport')

    def verify(self):
        def action():
            self._alive();scan=archive._scan(self._fd,self._size,self._sha)
            _need(type(scan) is archive._Scan and scan==self._scan and scan.identity==self._identity)
            self._alive();self._checked=self._reads
        self._run(action,'verify')

    def close(self):
        if type(self) is not ZipTree:_raise()
        if self._closed:return None
        self._run(self._close_fd,'close')

    def __exit__(self,kind,error,traceback):
        primary=None
        if error is None:
            def finish():
                _need(self._checked is not None and self._checked==self._reads)
                self._alive()
            try:self._run(finish,'finish')
            except BaseException as caught:primary=caught
        try:self.close()
        except BaseException as caught:
            if primary is None:primary=caught
        if error is None and primary is not None:raise primary
        return False
