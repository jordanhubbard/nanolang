# I derive this integration backend from the exact trusted reader_tree.py.
# Baseline SHA256: e9aec8a12981a7e9ccfbc6c3fa6cdb38fbbf72357a1d3a6e4d17f34125c8853b
# I preserve interrupt identity and expose the indexed directory names.
"""I read bounded tree bytes; I grant no artifact, native or release acceptance."""
import _thread
import hashlib
import os
import re
import stat

MAX_FILES=16384
MAX_DIRS=4096
MAX_DEPTH=24
MAX_COMPONENT=200
MAX_PATH=4096
MAX_FILE=1024**3
MAX_TOTAL=8*1024**3
CHUNK=65536
FILE_FIELDS=('st_dev','st_ino','st_mode','st_nlink','st_uid','st_gid','st_size','st_mtime_ns','st_ctime_ns')
DIR_FIELDS=('st_dev','st_ino','st_mode','st_uid','st_gid','st_mtime_ns','st_ctime_ns')


class TreeRefusal(RuntimeError):pass
class _Invalid(RuntimeError):pass


def _need(value):
    if not value:raise _Invalid('I refuse my reader tree bytes.')


def _refuse():
    try:raise TreeRefusal('I refuse my reader tree bytes.') from None
    except TreeRefusal as fixed:
        fixed.__cause__=None;fixed.__context__=None
        raise


def _uid():return os.geteuid()


def _mark(status,fields):
    result=tuple(getattr(status,k) for k in fields)
    _need(all(type(v) is int for v in result))
    return result


class Tree:
    def __init__(self,root):
        if hasattr(self,'_initialized'):self._failed=True;_refuse()
        self._initialized=True;self._primary_interrupt=None
        self._root=root;self._root_fd=None;self._thread=None;self._entered=False;self._used=False
        self._closed=False;self._failed=False;self._index_used=False;self._indexed=False
        self._fds=[];self._iterators=[];self._files={};self._dirs={};self._hashes={}
        valid=False
        try:
            _need(type(root) is str and root.startswith('/') and root!='/' and not root.endswith('/') and '//' not in root)
            _need(len(root.encode('utf-8',errors='strict'))<=MAX_PATH and not any(ord(c)<32 or 127<=ord(c)<=159 for c in root))
            _need(all(c not in ('','.','..') for c in root[1:].split('/')))
            _need(os.name=='posix' and os.open in os.supports_dir_fd and os.stat in os.supports_dir_fd and
                os.stat in os.supports_follow_symlinks and os.scandir in os.supports_fd)
            _need(all(type(getattr(os,k)) is int for k in ('O_RDONLY','O_DIRECTORY','O_NOFOLLOW','O_CLOEXEC','O_NONBLOCK')))
            _need(all(callable(getattr(os,k)) for k in ('fstat','read','close')))
            _need(all(type(v) is int and v>0 for v in (MAX_FILES,MAX_DIRS,MAX_DEPTH,MAX_COMPONENT,MAX_PATH,MAX_FILE,MAX_TOTAL,CHUNK)))
            optional=getattr(os,'O_NOCTTY',0);_need(type(optional) is int)
            self._file_flags=os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC|os.O_NONBLOCK|optional
            self._dir_flags=self._file_flags|os.O_DIRECTORY
            self._lock=_thread.allocate_lock();valid=True
        except BaseException as error:self._remember_interrupt(error)
        if not valid:
            self._failed=True
            if self._primary_interrupt is not None:raise self._primary_interrupt
            _refuse()

    def _remember_interrupt(self,error):
        if not isinstance(error,Exception) and self._primary_interrupt is None:
            self._primary_interrupt=error

    def _cleanup(self):
        clean=True
        while self._iterators:
            stream=self._iterators.pop()
            try:stream.close()
            except BaseException as error:clean=False;self._remember_interrupt(error)
        while self._fds:
            fd=self._fds.pop()
            try:os.close(fd)
            except BaseException as error:clean=False;self._remember_interrupt(error)
        return clean

    def _root_close(self):
        fd=self._root_fd;self._root_fd=None;self._entered=False;self._closed=True
        if fd is None:return True
        clean=False
        try:os.close(fd);clean=True
        except BaseException as error:self._remember_interrupt(error)
        return clean

    def _run(self,action,kind):
        acquired=False
        try:acquired=self._lock.acquire(False)
        except BaseException as error:self._remember_interrupt(error)
        if not acquired:
            self._failed=True
            if self._primary_interrupt is not None:raise self._primary_interrupt
            _refuse()
        ok=False;result=None;enter_started=False
        try:
            try:
                _need(self._thread is None or self._thread==_thread.get_ident())
                if kind=='enter':
                    _need(not self._used and not self._closed and not self._failed);self._used=True;enter_started=True
                elif kind!='close':
                    _need(self._entered and not self._closed and not self._failed)
                    if kind in ('read','verify','directories'):_need(self._indexed)
                    if kind=='index':_need(not self._index_used);self._index_used=True
                result=action()
                if kind!='close':_need(not self._failed)
                ok=True
            except BaseException as error:self._failed=True;self._remember_interrupt(error)
            finally:
                if not self._cleanup():self._failed=True;ok=False
                if not ok and kind=='enter' and enter_started:
                    if not self._root_close():self._failed=True
        finally:
            try:self._lock.release()
            except BaseException as error:
                self._failed=True;ok=False;self._remember_interrupt(error)
        if self._primary_interrupt is not None:raise self._primary_interrupt
        if not ok:_refuse()
        return result

    def _open(self,name,flags,*,parent=None):
        _need(not self._failed)
        fd=os.open(name,flags,dir_fd=parent);self._fds.append(fd);return fd

    def _fstat(self,fd):
        _need(not self._failed);return os.fstat(fd)

    def _stat(self,name,parent):
        _need(not self._failed);return os.stat(name,dir_fd=parent,follow_symlinks=False)

    def _read(self,fd,size):
        _need(not self._failed);return os.read(fd,size)

    def _drop(self,fd):
        self._fds.remove(fd);os.close(fd)

    def _drop_iterator(self,stream):
        self._iterators.remove(stream);stream.close()

    def _dir_mark(self,status,*,owned=True,device=None):
        value=_mark(status,DIR_FIELDS);_need(stat.S_ISDIR(status.st_mode))
        if owned:
            _need(status.st_uid==_uid() and status.st_mode&0o500==0o500 and not status.st_mode&0o7022)
        if device is not None:_need(status.st_dev==device)
        return value

    def _file_mark(self,status):
        value=_mark(status,FILE_FIELDS)
        _need(stat.S_ISREG(status.st_mode) and status.st_nlink==1 and status.st_uid==_uid() and
            status.st_mode&0o400 and not status.st_mode&0o7022 and status.st_dev==self._root_mark[0] and 0<=status.st_size<=MAX_FILE)
        return value

    def _absolute_root(self):
        fd=self._open('/',self._dir_flags)
        for name in self._root[1:].split('/'):
            before=self._stat(name,fd);mark=self._dir_mark(before,owned=False)
            child=self._open(name,self._dir_flags,parent=fd)
            _need(self._dir_mark(self._fstat(child),owned=False)==mark)
            self._drop(fd);fd=child
        self._dir_mark(self._fstat(fd))
        return fd

    def __enter__(self):
        def enter():
            self._thread=_thread.get_ident();fd=self._absolute_root()
            self._root_mark=self._dir_mark(self._fstat(fd));self._dirs={'':self._root_mark}
            self._fds.remove(fd);self._root_fd=fd;self._entered=True
        self._run(enter,'enter');return self

    def _root_check(self):
        _need(self._dir_mark(self._fstat(self._root_fd))==self._root_mark)
        current=self._absolute_root();_need(self._dir_mark(self._fstat(current))==self._root_mark);self._drop(current)

    def _relative(self,path):
        _need(type(path) is str and bool(path) and path.isascii() and len(path)<=MAX_PATH)
        parts=path.split('/');_need(len(parts)<=MAX_DEPTH)
        _need(all(1<=len(p)<=MAX_COMPONENT and p not in ('.','..') and re.fullmatch(r'[A-Za-z0-9_.-]+',p) is not None for p in parts))
        return parts

    def _directory(self,path,marks):
        fd=self._open('.',self._dir_flags,parent=self._root_fd)
        _need(self._dir_mark(self._fstat(fd))==marks[''])
        current=''
        for part in path.split('/') if path else ():
            current=part if not current else current+'/'+part
            before=self._stat(part,fd)
            _need(self._dir_mark(before,device=self._root_mark[0])==marks[current])
            child=self._open(part,self._dir_flags,parent=fd)
            _need(self._dir_mark(self._fstat(child),device=self._root_mark[0])==marks[current])
            self._drop(fd);fd=child
        return fd

    def _scan(self):
        self._root_check();dirs={'':self._root_mark};files={};todo=[''];seen={(self._root_mark[0],self._root_mark[1])};declared=0
        while todo:
            relative=todo.pop();fd=self._directory(relative,dirs);before=self._dir_mark(self._fstat(fd));names=set()
            _need(not self._failed)
            stream=os.scandir(fd);self._iterators.append(stream)
            while True:
                _need(not self._failed)
                try:entry=next(stream)
                except StopIteration:break
                name=entry.name;path=name if not relative else relative+'/'+name;self._relative(path)
                folded=name.lower();_need(folded not in names);names.add(folded)
                _need(not self._failed)
                status=entry.stat(follow_symlinks=False);key=(status.st_dev,status.st_ino)
                _need(key not in seen);seen.add(key)
                if stat.S_ISDIR(status.st_mode):
                    dirs[path]=self._dir_mark(status,device=self._root_mark[0]);_need(len(dirs)<=MAX_DIRS);todo.append(path)
                else:
                    files[path]=self._file_mark(status);_need(len(files)<=MAX_FILES)
                    declared+=status.st_size;_need(declared<=MAX_TOTAL)
                _need(not self._failed)
            self._drop_iterator(stream);_need(self._dir_mark(self._fstat(fd))==before==dirs[relative]);self._drop(fd)
        return files,dirs

    def _read_file(self,path,limit,files,dirs,*,collect,ledger):
        parts=self._relative(path);_need(path in files and type(limit) is int and 0<=limit<=MAX_FILE)
        expected=files[path];_need(expected[6]<=limit)
        parent='/'.join(parts[:-1]);fd=self._directory(parent,dirs)
        before=self._stat(parts[-1],fd);_need(self._file_mark(before)==expected)
        child=self._open(parts[-1],self._file_flags,parent=fd);_need(self._file_mark(self._fstat(child))==expected)
        remaining=expected[6];digest=hashlib.sha256();chunks=[];count=0
        while remaining:
            raw=self._read(child,min(CHUNK,remaining));_need(type(raw) is bytes and 0<len(raw)<=min(CHUNK,remaining))
            count+=len(raw);ledger[0]+=len(raw);_need(count<=MAX_FILE and ledger[0]<=MAX_TOTAL)
            digest.update(raw)
            if collect:chunks.append(raw)
            remaining-=len(raw);_need(not self._failed)
        probe=self._read(child,1);_need(type(probe) is bytes);ledger[0]+=len(probe)
        _need(not probe and ledger[0]<=MAX_TOTAL and count==expected[6])
        _need(self._file_mark(self._fstat(child))==expected==self._file_mark(self._stat(parts[-1],fd)))
        _need(self._dir_mark(self._fstat(fd))==dirs[parent])
        self._drop(child);self._drop(fd)
        return digest.hexdigest(),b''.join(chunks) if collect else None

    def _directory_check(self,dirs):
        self._root_check()
        for path,mark in dirs.items():
            fd=self._directory(path,dirs);_need(self._dir_mark(self._fstat(fd))==mark);self._drop(fd)

    def index(self):
        def action():
            files,dirs=self._scan();hashes={};ledger=[0]
            for path in sorted(files):hashes[path]=self._read_file(path,MAX_FILE,files,dirs,collect=False,ledger=ledger)[0]
            self._directory_check(dirs);self._files=files;self._dirs=dirs;self._hashes=hashes;self._indexed=True
            return tuple((path,files[path][6],hashes[path]) for path in sorted(files))
        return self._run(action,'index')

    def read(self,relative,limit):
        def action():
            self._relative(relative);_need(relative in self._files and type(limit) is int and 0<=limit<=MAX_FILE)
            self._root_check()
            digest,raw=self._read_file(relative,limit,self._files,self._dirs,collect=True,ledger=[0])
            _need(digest==self._hashes[relative]);return raw
        return self._run(action,'read')

    def verify(self):
        def action():
            files,dirs=self._scan();_need(files==self._files and dirs==self._dirs);ledger=[0]
            for path in sorted(files):
                digest,raw=self._read_file(path,MAX_FILE,files,dirs,collect=False,ledger=ledger)
                _need(digest==self._hashes[path])
            self._directory_check(dirs)
        self._run(action,'verify')

    def directories(self):
        def action():return tuple(sorted(path for path in self._dirs if path))
        return self._run(action,'directories')

    def close(self):
        if self._closed:return None
        def action():_need(self._root_close())
        self._run(action,'close')

    def __exit__(self,kind,error,traceback):
        if error is None:self.close()
        else:
            try:self.close()
            except BaseException:pass
        return False
