"""I test actual bounded file bytes and refusal; I run no native/process action."""
import contextlib
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import socket
import subprocess
import tempfile
import traceback
import types
from types import SimpleNamespace
from unittest.mock import patch

BASE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('reader_tree_models',BASE/'reader_tree.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
rows=[]


def check(name,value):
    if not value:raise RuntimeError('I fail my tree control: '+name)
    rows.append(dict(name=name,passed=True))


def refuse(name,action):
    caught=None
    try:action()
    except m.TreeRefusal as error:caught=error
    check(name+' refusal',type(caught) is m.TreeRefusal and str(caught)=='I refuse my reader tree bytes.')
    check(name+' no raw cause/context',caught.__cause__ is None and caught.__context__ is None)
    return caught


def count_fds():
    with os.scandir('/proc/self/fd') as entries:return sum(1 for entry in entries)


@contextlib.contextmanager
def fixture():
    with tempfile.TemporaryDirectory(prefix='reader-tree-model-') as directory:
        root=Path(directory).resolve();yield root


@contextlib.contextmanager
def no_queries(name):
    with contextlib.ExitStack() as stack:
        spies=[stack.enter_context(patch.object(m.os,n,wraps=getattr(m.os,n))) for n in ('open','stat','fstat','read','scandir')]
        yield spies
    check(name+' zero data queries',sum(spy.call_count for spy in spies)==0)


def mutant(source):
    module=types.ModuleType('deliberate_reader_test_mutant');module.__file__=str(BASE/'reader_tree.py')
    exec(compile(source,module.__file__,'exec',dont_inherit=True,optimize=0),module.__dict__)
    return module


def baseline():
    with fixture() as root:
        (root/'nested').mkdir();(root/'nested/empty').write_bytes(b'');(root/'data').write_bytes(b'abc');(root/'vacant').mkdir()
        before=count_fds()
        with m.Tree(str(root)) as tree:
            inventory=tree.index()
            check('immutable sorted actual inventory',inventory==(('data',3,hashlib.sha256(b'abc').hexdigest()),('nested/empty',0,hashlib.sha256(b'').hexdigest())))
            check('actual data',tree.read('data',3)==b'abc');check('actual empty',tree.read('nested/empty',0)==b'')
            check('verify no acceptance output',tree.verify() is None)
        check('baseline FD equality',count_fds()==before)
        tree.close();check('idempotent close',count_fds()==before)
        refuse('reuse',tree.__enter__)
    with fixture() as root:
        with m.Tree(str(root)) as tree:check('empty tree index',tree.index()==());tree.verify()
    with fixture() as root:
        unicode=root/'space \u03bb';unicode.mkdir()
        with m.Tree(str(unicode)) as tree:check('separate UTF8 root rule',tree.index()==())
    with fixture() as root:
        tree=m.Tree(str(root));tree.close();refuse('close before enter',tree.__enter__)


def invalid_roots():
    for i,root in enumerate((None,Path('/tmp'),'', '/', 'relative','/tmp//name','/tmp/name/','/tmp/./name','/tmp/../name','/tmp/\0','/tmp/\x7f','/tmp/\x85','/tmp/\ud800')):
        refuse('root '+str(i),lambda root=root:m.Tree(root))
    with fixture() as root:
        target=root/'actual';target.mkdir();alias=root/'alias';alias.symlink_to(target,target_is_directory=True)
        (target/'child').mkdir()
        refuse('root final symlink',m.Tree(str(alias)).__enter__)
        refuse('root ancestor symlink',m.Tree(str(alias/'child')).__enter__)
        (root/'private-sentinel').mkdir();secret=str(root/'private-sentinel'/'absent')
        error=refuse('missing root',m.Tree(secret).__enter__)
        text=''.join(traceback.format_exception(error));check('traceback excludes input root sentinel','private-sentinel' not in text and secret not in text)
    with fixture() as root:
        with patch.object(m.os,'supports_fd',set()):refuse('missing FD capability',lambda:m.Tree(str(root)))
        with patch.object(m.os,'supports_dir_fd',set()):refuse('missing dir_fd capability',lambda:m.Tree(str(root)))


def entries():
    for kind in ('symlink','hardlink','fifo','socket','case','foreign','file-mode','dir-mode','setuid','sticky','no-read','no-dir-execute','invalid-name'):
        with fixture() as root,contextlib.ExitStack() as stack:
            if kind=='symlink':(root/'link').symlink_to(root/'absent')
            elif kind=='hardlink':(root/'a').write_bytes(b'x');os.link(root/'a',root/'b')
            elif kind=='fifo':os.mkfifo(root/'fifo')
            elif kind=='socket':
                sock=socket.socket(socket.AF_UNIX);stack.callback(sock.close);sock.bind(str(root/'socket'))
            elif kind=='case':(root/'A').mkdir();(root/'a').mkdir()
            elif kind=='file-mode':(root/'a').write_bytes(b'x');(root/'a').chmod(0o666)
            elif kind=='dir-mode':(root/'a').mkdir();(root/'a').chmod(0o777)
            elif kind=='setuid':(root/'a').write_bytes(b'x');(root/'a').chmod(0o4600)
            elif kind=='sticky':(root/'a').mkdir();(root/'a').chmod(0o1700)
            elif kind=='no-read':(root/'a').write_bytes(b'x');(root/'a').chmod(0o200)
            elif kind=='no-dir-execute':(root/'a').mkdir();(root/'a').chmod(0o600)
            elif kind=='invalid-name':(root/'a b').write_bytes(b'x')
            else:stack.enter_context(patch.object(m,'_uid',lambda:os.geteuid()+1))
            before=count_fds()
            tree=m.Tree(str(root))
            if kind=='foreign':refuse(kind,tree.__enter__)
            else:
                with tree:
                    refuse(kind,tree.index)
                    with no_queries(kind+' latched'):refuse(kind+' latched',tree.index)
            check(kind+' FD equality',count_fds()==before)
    with fixture() as root:
        (root/'executable').write_bytes(b'x');(root/'executable').chmod(0o755)
        with m.Tree(str(root)) as tree:check('execute bits data only',tree.index()[0][0]=='executable')


def paths_and_states():
    bad=('', '/a','a/','a//b','../a','./a','a/../a','a\\b','\u03bb','a\n',Path('a'),None)
    for i,value in enumerate(bad):
        with fixture() as root:
            (root/'a').write_bytes(b'x')
            with m.Tree(str(root)) as tree:
                tree.index();refuse('relative '+str(i),lambda:tree.read(value,1))
                with no_queries('relative latch '+str(i)):refuse('relative latch '+str(i),tree.verify)
    for limit in (None,False,-1,m.MAX_FILE+1,0):
        with fixture() as root:
            (root/'a').write_bytes(b'x')
            with m.Tree(str(root)) as tree:tree.index();refuse('limit '+repr(limit),lambda:tree.read('a',limit))
    for name,action in [('preindex',lambda t:t.read('a',1)),('preverify',lambda t:t.verify()),('second-index',lambda t:(t.index(),t.index())),('missing',lambda t:(t.index(),t.read('missing',1)))]:
        with fixture() as root:
            with m.Tree(str(root)) as tree:refuse(name,lambda:action(tree))
    with fixture() as root:
        tree=m.Tree(str(root));tree.__enter__();tree.index();tree.close()
        with no_queries('closed read/verify'):
            refuse('closed read',lambda:tree.read('a',1));refuse('closed verify',tree.verify)


def caps():
    cases=[('MAX_FILES',1,lambda r:(r/'a').write_bytes(b''),lambda r:(r/'b').write_bytes(b'')),
        ('MAX_DIRS',2,lambda r:(r/'a').mkdir(),lambda r:(r/'b').mkdir()),
        ('MAX_DEPTH',1,lambda r:(r/'a').mkdir(),lambda r:(r/'a/b').write_bytes(b'')),
        ('MAX_COMPONENT',2,lambda r:(r/'aa').write_bytes(b''),lambda r:(r/'aaa').write_bytes(b'')),
        ('MAX_FILE',2,lambda r:(r/'a').write_bytes(b'ab'),lambda r:(r/'a').write_bytes(b'abc')),
        ('MAX_TOTAL',2,lambda r:(r/'a').write_bytes(b'ab'),lambda r:(r/'b').write_bytes(b'x'))]
    for cap,value,initial,extra in cases:
        for over in (False,True):
            with fixture() as root:
                initial(root)
                if over:extra(root)
                with patch.object(m,cap,value),m.Tree(str(root)) as tree:
                    if over:refuse(cap+' over',tree.index)
                    else:tree.index();tree.verify();check(cap+' exact',True)
    with fixture() as root:
        (root/'ab').mkdir();(root/'ab/c').write_bytes(b'')
        tree=m.Tree(str(root));tree.__enter__()
        try:
            with patch.object(m,'MAX_PATH',4):check('relative path exact',tree.index()[0][0]=='ab/c')
        finally:tree.close()
    with fixture() as root:
        (root/'ab').mkdir();(root/'ab/cd').write_bytes(b'')
        tree=m.Tree(str(root));tree.__enter__()
        try:
            with patch.object(m,'MAX_PATH',4):refuse('relative path over',tree.index)
        finally:tree.close()


def mutation():
    kinds=('content','restore','replace','add','remove','mode','hardlink','empty-dir','root-replace')
    for kind in kinds:
        with fixture() as root:
            path=root/'a';path.write_bytes(b'abc');before=count_fds()
            with m.Tree(str(root)) as tree:
                tree.index()
                if kind=='content':path.write_bytes(b'xyz')
                elif kind=='restore':
                    initial=path.stat().st_ctime_ns;different=False
                    for i in range(10000):
                        path.write_bytes(b'xyz')
                        if path.stat().st_ctime_ns!=initial:different=True;break
                    check('observable ctime precondition',different);path.write_bytes(b'abc')
                elif kind=='replace':path.unlink();path.write_bytes(b'abc')
                elif kind=='add':(root/'extra').write_bytes(b'')
                elif kind=='remove':path.unlink()
                elif kind=='mode':path.chmod(0o644 if path.stat().st_mode&0o777!=0o644 else 0o600)
                elif kind=='hardlink':os.link(path,root/'extra')
                elif kind=='empty-dir':(root/'new').mkdir()
                else:
                    moved=root.with_name(root.name+'-moved');root.rename(moved);root.mkdir(mode=0o700)
                refuse(kind+' verify',tree.verify)
            if kind=='root-replace':root.rmdir();moved.rename(root)
            check(kind+' mutation FD equality',count_fds()==before)
    with fixture() as root:
        path=root/'a';path.write_bytes(b'abc')
        with m.Tree(str(root)) as tree:
            tree.index();path.write_bytes(b'xyz');refuse('read changed bytes',lambda:tree.read('a',3))


def failure_paths():
    for kind in ('read-error','interrupt','short','growth','early-close-error'):
        with fixture() as root:
            (root/'a').write_bytes(b'abc');before=count_fds()
            with m.Tree(str(root)) as tree:
                original_read=m.os.read;original_close=m.os.close;count=[0]
                def read(fd,size):
                    count[0]+=1
                    if kind=='read-error':raise OSError('PRIVATE_SENTINEL')
                    if kind=='interrupt':raise KeyboardInterrupt('PRIVATE_SENTINEL')
                    if kind=='short':return b''
                    if kind=='growth' and size==1:return b'x'
                    return original_read(fd,size)
                def close(fd):
                    original_close(fd)
                    if fd!=tree._root_fd:raise OSError('PRIVATE_SENTINEL')
                with patch.object(m.os,'read',read):
                    if kind=='early-close-error':
                        with patch.object(m.os,'close',close):refuse(kind,tree.index)
                    else:refuse(kind,tree.index)
                with no_queries(kind+' latch'):refuse(kind+' latch',tree.index)
            check(kind+' FD equality',count_fds()==before)
    with fixture() as root:
        original_close=m.os.close;tree=m.Tree(str(root));tree.__enter__();fd=tree._root_fd;calls=[]
        def close(fd):original_close(fd);calls.append(fd);raise OSError('PRIVATE_SENTINEL')
        with patch.object(m.os,'close',close):refuse('root close',tree.close);tree.close()
        check('close clears before one attempt',calls==[fd] and tree._root_fd is None)
        replacement=os.open(root,os.O_RDONLY|os.O_DIRECTORY)
        if replacement!=fd:os.dup2(replacement,fd);os.close(replacement)
        try:tree.close();check('reused FD survives second close',os.fstat(fd).st_ino==root.stat().st_ino)
        finally:original_close(fd)
    with fixture() as root:
        tree=m.Tree(str(root));tree.__enter__();primary=RuntimeError('caller primary');original_close=m.os.close
        def close(fd):original_close(fd);raise KeyboardInterrupt('PRIVATE_SENTINEL')
        with patch.object(m.os,'close',close):check('cleanup preserves caller primary',tree.__exit__(type(primary),primary,None) is False)
        check('primary no cleanup attribute',primary.__dict__=={})
    with fixture() as root:
        with m.Tree(str(root)) as tree:
            fired=[];after=[];original_open=m.os.open
            def nested_uid():
                if not fired:fired.append(True);refuse('reentrant close no IO',tree.close)
                return os.geteuid()
            def opened(*args,**kwargs):
                after.append(tree._failed);return original_open(*args,**kwargs)
            with patch.object(m,'_uid',nested_uid),patch.object(m.os,'open',opened):refuse('outer after reentrant close',tree.index)
            check('active failure no new filesystem opens',not any(after))
            check('reentrant close preserves root FD',tree._root_fd is not None)
    with fixture() as root:
        with m.Tree(str(root)) as tree:
            fd=tree._root_fd
            with patch.object(m._thread,'get_ident',lambda:-1),patch.object(m.os,'close',side_effect=AssertionError('I forbid foreign close IO.')):
                refuse('foreign close',tree.close)
            check('foreign close preserves owned FD',tree._root_fd==fd)
    with fixture() as root:
        try:raise OSError('CALLER_PRIVATE_SENTINEL')
        except OSError:refuse('caller handler context',m.Tree(str(root/'missing')).__enter__)


def races():
    with fixture() as root:
        (root/'a').write_bytes(b'x');original=m.os.scandir;changed=[]
        class ChangedIterator:
            def __init__(self,fd):self.stream=original(fd)
            def __iter__(self):return self
            def __next__(self):
                value=next(self.stream)
                if not changed:(root/'added').write_bytes(b'');changed.append(True)
                return value
            def close(self):self.stream.close()
        before=count_fds()
        with m.Tree(str(root)) as tree:
            with patch.object(m.os,'scandir',ChangedIterator):refuse('directory changed during enumeration',tree.index)
        check('listing mutation FD equality',count_fds()==before)
    with fixture() as root:
        (root/'file').write_bytes(b'abc');original=m.os.open;reads=[];changed=[]
        def replaced(name,flags,*args,**kwargs):
            if name=='file' and not flags&m.os.O_DIRECTORY and not changed:
                (root/'file').unlink();os.mkfifo(root/'file');changed.append(True)
            return original(name,flags,*args,**kwargs)
        before=count_fds()
        with m.Tree(str(root)) as tree:
            with patch.object(m.os,'open',replaced),patch.object(m.os,'read',side_effect=lambda *args:reads.append(args)):
                refuse('regular to FIFO before open',tree.index)
            check('FIFO swap no bytes read',changed==[True] and reads==[])
        check('FIFO swap FD equality',count_fds()==before)
    with fixture() as root:
        path=root/'a';path.write_bytes(b'abc');original=m.os.read;changed=[]
        def grown(fd,size):
            raw=original(fd,size)
            if raw and not changed:
                with path.open('ab') as out:out.write(b'x')
                changed.append(True)
            return raw
        before=count_fds()
        with m.Tree(str(root)) as tree:
            with patch.object(m.os,'read',grown):refuse('actual file growth during read',tree.index)
        check('actual growth occurred',changed==[True]);check('actual growth FD equality',count_fds()==before)


def stronger_guards():
    for state in ('live','indexed','failed','closed'):
        with fixture() as root:
            (root/'a').write_bytes(b'abc');before=count_fds();tree=m.Tree(str(root));tree.__enter__();fd=tree._root_fd
            try:
                if state in ('indexed','failed'):tree.index()
                if state=='failed':refuse('prepare failed read',lambda:tree.read('missing',0))
                if state=='closed':tree.close()
                with no_queries('reinit '+state):refuse('reinit '+state,lambda:tree.__init__('PRIVATE_REPLACEMENT_ROOT'))
                check('reinit keeps original root '+state,tree._root==str(root) and tree._root_fd==(None if state=='closed' else fd))
                with no_queries('reuse enter '+state):refuse('reuse enter '+state,tree.__enter__)
                check('reuse enter preserves root '+state,tree._root_fd==(None if state=='closed' else fd))
            finally:tree.close()
            check('reinit FD equality '+state,count_fds()==before)
    with fixture() as root:
        with m.Tree(str(root)) as tree:
            fd=tree._root_fd
            with patch.object(m._thread,'get_ident',lambda:-1),no_queries('foreign enter'):refuse('foreign enter',tree.__enter__)
            check('foreign enter keeps owned root',tree._root_fd==fd)
    with fixture() as root:
        with m.Tree(str(root)) as tree:
            fd=tree._root_fd
            with no_queries('direct same-thread reuse'):refuse('direct same-thread reuse',tree.__enter__)
            check('direct same-thread reuse preserves root',tree._root_fd==fd)
    for operation in ('read','verify'):
        with fixture() as root:
            path=root/'a';path.write_bytes(b'abc')
            with m.Tree(str(root)) as tree:
                tree.index();saved=tree._files['a'];path.write_bytes(b'xyz')
                with patch.object(tree,'_file_mark',lambda status:saved):
                    refuse('digest-only '+operation,lambda:tree.read('a',3) if operation=='read' else tree.verify())
                with no_queries('after digest '+operation):refuse('digest latch '+operation,lambda:tree.read('a',3))
    source=(BASE/'reader_tree.py').read_text()
    changed=source.replace(' and not self._failed','').replace('_need(not self._failed)','_need(True)')
    check('failed-guard mutant differs',changed!=source);bad=mutant(changed)
    with fixture() as root:
        (root/'a').write_bytes(b'abc')
        with bad.Tree(str(root)) as tree:
            tree.index()
            with patch.object(bad.os,'read',side_effect=OSError('PRIVATE_SENTINEL')):
                try:tree.read('a',3)
                except bad.TreeRefusal:pass
                else:raise RuntimeError('I miss the mutant failure precondition.')
            detected=False;returned=None
            try:
                with no_queries('deliberately removed guards'):returned=tree.read('a',3)
            except RuntimeError as error:detected=type(error) is RuntimeError
            check('query spy rejects missing-guard mutant',detected and returned==b'abc')
    changed=source.replace('digest==self._hashes[relative]','True').replace('digest==self._hashes[path]','True')
    check('digest mutant differs',changed!=source);bad=mutant(changed)
    for operation in ('read','verify'):
        with fixture() as root:
            path=root/'a';path.write_bytes(b'abc')
            with bad.Tree(str(root)) as tree:
                tree.index();saved=tree._files['a'];path.write_bytes(b'xyz')
                with patch.object(tree,'_file_mark',lambda status:saved):
                    value=tree.read('a',3) if operation=='read' else tree.verify()
                check('missing digest mutant exposes '+operation,value==(b'xyz' if operation=='read' else None))
    for kind in ('late-close','iterator-close'):
        with fixture() as root:
            (root/'a').write_bytes(b'abc');before=count_fds()
            with m.Tree(str(root)) as tree:
                original_read=m.os.read;original_close=m.os.close;original_scan=m.os.scandir;read_count=[];failed=[]
                def read(fd,size):read_count.append(size);return original_read(fd,size)
                def close(fd):
                    original_close(fd)
                    if read_count and len(read_count)>=2 and not failed:failed.append(True);raise OSError('PRIVATE_SENTINEL')
                class IteratorClose:
                    def __init__(self,fd):self.stream=original_scan(fd)
                    def __iter__(self):return self
                    def __next__(self):return next(self.stream)
                    def close(self):
                        self.stream.close()
                        if not failed:failed.append(True);raise OSError('PRIVATE_SENTINEL')
                with patch.object(m.os,'read',read):
                    if kind=='late-close':
                        with patch.object(m.os,'close',close):refuse(kind,tree.index)
                        check('late close follows data and EOF reads',read_count[:2]==[3,1])
                    else:
                        with patch.object(m.os,'scandir',IteratorClose):refuse(kind,tree.index)
                check(kind+' injected once',failed==[True])
            check(kind+' FD equality',count_fds()==before)


def attribute_boundaries():
    with fixture() as parent:
        root=parent/'space \u03bb';root.mkdir();length=len(str(root).encode('utf-8'))
        with patch.object(m,'MAX_PATH',length),m.Tree(str(root)) as tree:check('root UTF8 exact cap',tree.index()==())
        with patch.object(m,'MAX_PATH',length-1):refuse('root UTF8 cap over',lambda:m.Tree(str(root)))
    for mode in (0o777,0o720,0o702,0o1700,0o4700,0o200,0o400):
        with fixture() as root:
            tree=m.Tree(str(root));root.chmod(mode)
            try:refuse('root mode '+oct(mode),tree.__enter__)
            finally:root.chmod(0o700);tree.close()
    with fixture() as root:
        (root/'\u03bb').write_bytes(b'x')
        with m.Tree(str(root)) as tree:refuse('nonASCII descendant',tree.index)
    for kind in ('unchanged-file','unchanged-directory','foreign-file','foreign-directory','device-file','device-directory'):
        with fixture() as root:
            target=root/'a'
            if kind.endswith('directory'):target.mkdir()
            else:target.write_bytes(b'x')
            identity=(target.stat().st_dev,target.stat().st_ino);before=count_fds()
            original_stat=m.os.stat;original_fstat=m.os.fstat;original_scan=m.os.scandir
            def altered(status):
                if kind.startswith('unchanged') or (status.st_dev,status.st_ino)!=identity:return status
                values={key:getattr(status,key) for key in set(m.FILE_FIELDS)|set(m.DIR_FIELDS)}
                key='st_uid' if kind.startswith('foreign') else 'st_dev';values[key]+=1
                return SimpleNamespace(**values)
            class Entry:
                def __init__(self,entry):self.entry=entry;self.name=entry.name
                def stat(self,**kwargs):return altered(self.entry.stat(**kwargs))
            class Scanner:
                def __init__(self,fd):self.stream=original_scan(fd)
                def __iter__(self):return self
                def __next__(self):return Entry(next(self.stream))
                def close(self):self.stream.close()
            with m.Tree(str(root)) as tree:
                with patch.object(m.os,'stat',lambda *a,**kw:altered(original_stat(*a,**kw))),patch.object(m.os,'fstat',lambda fd:altered(original_fstat(fd))),patch.object(m.os,'scandir',Scanner):
                    if kind.startswith('unchanged'):
                        inventory=tree.index();tree.verify()
                        check(kind+' adapter positive',len(inventory)==(0 if kind.endswith('directory') else 1))
                    else:refuse(kind,tree.index)
            check(kind+' FD equality',count_fds()==before)
    with fixture() as parent:
        ancestor=parent/'ancestor';ancestor.mkdir();root=ancestor/'tree';root.mkdir()
        with m.Tree(str(root)) as tree:
            tree.index();moved=parent/'moved';ancestor.rename(moved);ancestor.symlink_to(moved,target_is_directory=True)
            try:refuse('ancestor symlink after enter',tree.verify)
            finally:ancestor.unlink();moved.rename(ancestor)
    with fixture() as root:
        current=root
        for depth in range(m.MAX_DEPTH):current=current/'d';current.mkdir()
        (current.parent/'file').write_bytes(b'x')
        original_open=m.os.open;original_scan=m.os.scandir;peaks=[]
        def fd_count():
            with original_scan('/proc/self/fd') as stream:return sum(1 for entry in stream)
        baseline=fd_count();limit=resource.getrlimit(resource.RLIMIT_NOFILE)
        def opened(*args,**kwargs):
            fd=original_open(*args,**kwargs);peaks.append(fd_count()-baseline);return fd
        def scanned(*args,**kwargs):
            stream=original_scan(*args,**kwargs);peaks.append(fd_count()-baseline);return stream
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE,(min(64,limit[0]),limit[1]))
            with m.Tree(str(root)) as tree:
                with patch.object(m.os,'open',opened),patch.object(m.os,'scandir',scanned):
                    inventory=tree.index();tree.verify()
                check('depth24 under FD64',len(inventory)==1 and len(inventory[0][0].split('/'))==24)
                check('observed peak at most 3 explicit plus 1 scandir FD',bool(peaks) and max(peaks)<=4)
        finally:resource.setrlimit(resource.RLIMIT_NOFILE,limit)
        check('depth FD equality',fd_count()==baseline)


def directory_budget():
    with fixture() as root:
        for i in range(m.MAX_DIRS-1):(root/('d'+str(i))).mkdir()
        before=count_fds();limit=resource.getrlimit(resource.RLIMIT_NOFILE)
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE,(min(64,limit[0]),limit[1]))
            with m.Tree(str(root)) as tree:check('4096 directories under FD64',tree.index()==());tree.verify()
        finally:resource.setrlimit(resource.RLIMIT_NOFILE,limit)
        check('directory budget FD equality',count_fds()==before)


if __name__=='__main__':
    with patch.object(subprocess,'Popen',side_effect=AssertionError('I forbid all process/native launches.')):
        baseline();invalid_roots();entries();paths_and_states();caps();mutation();failure_paths();races();stronger_guards();attribute_boundaries();directory_budget()
    print(json.dumps(dict(kind='bounded_reader_tree_source_data_controls',count=len(rows),controls=rows,
        native_execution=False,independent_full_reader_checked=False,whole_main_approved=False,release_accepted=False),indent=2))
