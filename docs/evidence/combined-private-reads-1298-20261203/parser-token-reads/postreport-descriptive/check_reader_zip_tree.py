"""I check one ZIP-byte-store cohort; I emit no authoritative bytes before exit."""
from pathlib import Path
import ast,dataclasses,hashlib,importlib.machinery,importlib.util,json,os,resource,sys,threading,time
from contextlib import contextmanager
from unittest.mock import patch
B=Path(__file__).resolve().parent
checks=[];counter=0

def need(label,ok):
    if not ok:raise AssertionError(label)
    checks.append(label)

def sha(raw):return hashlib.sha256(raw).hexdigest()

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path,loader=importlib.machinery.SourceFileLoader(name,str(path)))
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module);return module

def refused(label,action,primary=None):
    try:action()
    except BaseException as error:
        if primary is None:need(label,type(error) is tree.ZipTreeRefusal and str(error)=='I refuse my ZIP byte store.' and error.__cause__ is None and error.__context__ is None)
        else:need(label,error is primary)
    else:raise AssertionError('I expected refusal: '+label)

@contextmanager
def fixture(entries=None,raw=None,flags=os.O_RDONLY):
    global counter
    counter+=1;raw=legacy.build([{}] if entries is None else entries) if raw is None else raw
    need('small authored fixture '+str(counter),len(raw)<=1024**2)
    path=root/(str(counter)+'.zip')
    with path.open('xb') as stream:stream.write(raw)
    path.chmod(0o600);fd=os.open(path,flags);os.lseek(fd,7,os.SEEK_SET)
    try:yield fd,raw,path
    finally:os.close(fd);path.unlink()

def store(fd,raw):return tree.ZipTree(fd,size=len(raw),sha256=sha(raw))

def basic(entries,expected):
    with fixture(entries) as (fd,raw,path):
        obj=store(fd,raw)
        with obj as value:
            index=value.index();need('immutable index '+str(counter),type(index) is tuple and all(type(r) is tuple for r in index))
            need('exact inventory '+str(counter),index==tuple(sorted((n,len(b),sha(b)) for n,b in expected.items())))
            transport=value.transport();need('unchanged transport result '+str(counter),transport.zip_transport_checked and all(v is False for k,v in dataclasses.asdict(transport).items() if type(v) is bool and k!='zip_transport_checked'))
            for name,body in expected.items():
                provisional=value.read(name,len(body));need('exact provisional bytes '+str(counter)+name,type(provisional) is bytes and provisional==body)
            value.verify()
        need('offset and successful close '+str(counter),os.lseek(fd,0,os.SEEK_CUR)==7 and obj._fd is None and obj._closed)
        obj.close()

def models():
    need('fixed store bounds',tree.MAX_READS==16384 and tree.MAX_RETURNED==8*1024**3)
    for filename,allowed in [('reader_zip.py',{'dataclasses','binascii','fcntl','hashlib','json','os','re','stat','struct','zlib'}),('reader_zip_tree.py',{'_thread','os','reader_zip'})]:
        nodes=list(ast.walk(ast.parse((B/filename).read_bytes())));imports=set()
        for node in nodes:
            if isinstance(node,ast.Import):imports.update(a.name for a in node.names)
            if isinstance(node,ast.ImportFrom):imports.add(node.module)
        need('trusted imports '+filename,imports==allowed)
        need('no removable assertions '+filename,not any(isinstance(n,ast.Assert) for n in nodes))
    for method in [0,8]:
        basic([dict(method=method)],{'file':b'payload'})
        body=b'abc1234567'*20000;basic([dict(name='large',body=body,method=method)],{'large':body})
    basic([dict(l64=True,c64=False,descriptor=True)],{'file':b'payload'})
    basic([dict(l64=True,c64=True,descriptor=True)],{'file':b'payload'})
    basic([dict(name='d/',method=0,body=b''),dict(name='d/empty',body=b'')],{'d/empty':b''})
    with fixture() as (fd,raw,path):
        for options in [dict(size=True,sha256=sha(raw)),dict(size=len(raw),sha256='bad')]:
            with patch.object(core.os,'dup',wraps=core.os.dup) as calls:
                refused('constructor arguments before duplicate',lambda:tree.ZipTree(fd,**options));need('no duplicate on bad arguments',calls.call_count==0)
        class Derived(tree.ZipTree):
            @property
            def hostile(self):raise AssertionError('I forbid a subclass property.')
        refused('exact class constructor',lambda:Derived(fd,size=len(raw),sha256=sha(raw)))
        obj=store(fd,raw);refused('reinitialization',lambda:obj.__init__(fd,size=len(raw),sha256=sha(raw)));obj.close()
    with fixture() as (fd,raw,path):
        plan=core._scan(fd,len(raw),sha(raw)).plans[0]
        for limit in [False,True,1.0,-1,core.MAX_MEMBER+1,6]:
            with patch.object(core.os,'pread',wraps=core.os.pread) as calls:
                try:core._stream(fd,len(raw),plan[2],plan[3],plan[4],plan[5],plan[6],[0],collect_limit=limit)
                except core._Invalid:pass
                else:raise AssertionError('I require a private collection bound refusal.')
                need('collection limit before read '+repr(limit),calls.call_count==0)
        digest,body=core._stream(fd,len(raw),plan[2],plan[3],plan[4],plan[5],plan[6],[0],collect_limit=7)
        need('private bounded collector hashes same bytes',digest==sha(body) and body==b'payload')
    for action in ['read','index','verify','transport']:
        with fixture() as (fd,raw,path):
            obj=store(fd,raw)
            if action=='read':refused('read before enter',lambda:obj.read('file',7))
            else:refused(action+' before enter',getattr(obj,action))
            obj.close()
    with fixture() as (fd,raw,path):
        obj=store(fd,raw);obj.close();refused('enter after close',obj.__enter__)
    for action in ['read','verify','transport']:
        with fixture() as (fd,raw,path):
            def before_index():
                with store(fd,raw) as obj:
                    if action=='read':obj.read('file',7)
                    else:getattr(obj,action)()
            refused(action+' before index',before_index)
    with fixture() as (fd,raw,path):
        obj=store(fd,raw)
        reached=[]
        def twice():
            with obj:obj.index();reached.append(True);obj.index()
        with patch.object(core,'_scan',wraps=core._scan) as scans:
            refused('second index consumes no new archive scan',twice)
            need('successful first index only',reached==[True] and scans.call_count==1)
        need('failed index closes',obj._fd is None)
    for name,limit in [('absent',7),('/file',7),('../file',7),('file/',7),('file',6),('file',-1),('file',True),('file',1.0),('file','7'),('x'*4097,7)]:
        with fixture() as (fd,raw,path):
            obj=store(fd,raw)
            def bad_read():
                with obj:
                    obj.index()
                    with patch.object(core,'_stream',wraps=core._stream) as calls:
                        refused('specific bad read '+repr((name,limit)),lambda:obj.read(name,limit))
                        need('bad read before payload',calls.call_count==0)
                    with patch.object(core,'_mark',wraps=core._mark) as calls:
                        for again in [lambda:obj.read('file',7),obj.index,obj.verify,obj.transport]:refused('latched method refusal',again)
                        need('no metadata IO after latch',calls.call_count==0)
            refused('suppressed failure refuses normal exit',bad_read);need('suppressed failure closes',obj._fd is None)
    for sequence in ['missing','read-after','empty-after']:
        entries=[{},dict(name='empty',body=b'')]
        with fixture(entries) as (fd,raw,path):
            obj=store(fd,raw)
            def invalid_epoch():
                with obj:
                    obj.index()
                    if sequence!='missing':obj.verify()
                    obj.read('empty' if sequence=='empty-after' else 'file',0 if sequence=='empty-after' else 7)
            refused('final verification epoch '+sequence,invalid_epoch);need('epoch failure closes',obj._fd is None)
    for field,cap,count,want in [('MAX_READS',2,2,True),('MAX_READS',2,3,False),('MAX_RETURNED',14,2,True),('MAX_RETURNED',13,2,False)]:
        with fixture() as (fd,raw,path),patch.object(tree,field,cap):
            def repeated():
                with store(fd,raw) as obj:
                    obj.index()
                    for i in range(count):need('repeated immutable bytes',obj.read('file',7)==b'payload')
                    obj.verify()
            if want:repeated()
            else:refused('cumulative read budget '+field,repeated)
    with fixture() as (fd,raw,path):
        obj=store(fd,raw)
        def reenter():
            with obj:obj.__enter__()
        refused('single-use context',reenter)
    with fixture() as (fd,raw,path):
        obj=store(fd,raw);obj.__enter__();obj.index();original=core._stream;seen=[]
        def nested(*args,**kwargs):
            refused('reentrant call',obj.transport);seen.append(True);return original(*args,**kwargs)
        with patch.object(core,'_stream',side_effect=nested):refused('outer suppressed-reentry result withheld',lambda:obj.read('file',7))
        need('nested control reached',seen==[True]);obj.close()
    with fixture() as (fd,raw,path):
        obj=store(fd,raw);obj.__enter__();obj.index();errors=[]
        def foreign():
            try:obj.read('file',7)
            except BaseException as error:errors.append(error)
        with patch.object(core,'_mark',wraps=core._mark) as calls:
            worker=threading.Thread(target=foreign);worker.start();worker.join(5)
            need('foreign thread terminal',not worker.is_alive());need('foreign thread fixed refusal',len(errors)==1 and type(errors[0]) is tree.ZipTreeRefusal)
            need('foreign thread no archive IO',calls.call_count==0)
        obj.close()
    with fixture(flags=os.O_RDWR) as (fd,raw,path):
        obj=store(fd,raw);refused('read-write FD enter',obj.__enter__);need('enter refusal closes recorded duplicate',obj._closed and obj._fd is None)
    with fixture() as (fd,raw,path):
        obj=store(fd,raw);obj.__enter__();obj.index();writer=os.open(path,os.O_WRONLY)
        try:
            os.pwrite(writer,b'X',0)
            with patch.object(core,'_stream',wraps=core._stream) as calls:refused('changed FD generation',lambda:obj.read('file',7));need('mutation before payload',calls.call_count==0)
        finally:os.close(writer);obj.close()
    for primary in [KeyboardInterrupt(),SystemExit(19)]:
        with fixture() as (fd,raw,path):
            obj=store(fd,raw);obj.__enter__()
            with patch.object(core,'_scan',side_effect=primary):refused('first interruption identity',obj.index,primary)
            obj.close()
    real_close=os.close;real_dup=os.dup
    with fixture() as (fd,raw,path):
        obj=store(fd,raw);obj.__enter__();obj.index();obj.verify();closed=[]
        def close_fail(value):closed.append(value);real_close(value);raise OSError('private close detail')
        with patch.object(tree.os,'close',side_effect=close_fail):refused('close failure refuses',obj.close)
        replacement=real_dup(fd)
        try:obj.close();need('no close retry on reused FD',len(closed)==1 and os.fstat(replacement).st_size==len(raw))
        finally:real_close(replacement)
    with fixture() as (fd,raw,path):
        obj=store(fd,raw);obj.__enter__();obj.index();obj.verify()
        with patch.object(core,'_mark',side_effect=OSError('private stat detail')):refused('final stat refusal',lambda:obj.__exit__(None,None,None))
        need('final stat refusal still closes',obj._fd is None and obj._closed)
    with fixture() as (fd,raw,path):
        obj=store(fd,raw);obj.__enter__();primary=KeyboardInterrupt();closed=[]
        def close_fail(value):closed.append(value);real_close(value);raise OSError('private secondary')
        with patch.object(core,'_scan',side_effect=primary),patch.object(tree.os,'close',side_effect=close_fail):
            def interrupted_context():
                try:obj.index()
                except BaseException as error:obj.__exit__(type(error),error,error.__traceback__);raise
            refused('interrupt identity through failed close',interrupted_context,primary)
        need('interrupt close attempted once',len(closed)==1 and obj._fd is None)
    with fixture() as (fd,raw,path):
        hidden=[];primary=KeyboardInterrupt();obj=store(fd,raw)
        def lose_slot(value):hidden.append(real_dup(value));raise primary
        try:
            with patch.object(tree.os,'dup',side_effect=lose_slot):refused('dup-slot residual preserves interrupt',obj.__enter__,primary)
            need('known residual refuses without ownership publication',len(hidden)==1 and obj._fd is None and obj._closed)
        finally:
            for value in hidden:real_close(value)
    need('store limits restored',tree.MAX_READS==16384 and tree.MAX_RETURNED==8*1024**3)


def actual():
    source=config['data'];archive=Path(source['archive']);reference=Path(source['tree_reference']);fd=os.open(archive,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK|os.O_CLOEXEC);expected_fd=os.open(reference,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK|os.O_CLOEXEC)
    before=os.fstat(expected_fd);selected=[];started=time.monotonic()
    try:
        need('independent tree current custody',before.st_uid==os.geteuid() and before.st_nlink==1 and before.st_mode&0o170000==0o100000 and not before.st_mode&0o022 and before.st_size==source['selected'][-1]['bytes'])
        with patch.object(core,'_scan',wraps=core._scan) as scans,patch.object(core,'_stream',wraps=core._stream) as streams:
            with tree.ZipTree(fd,size=source['archive_bytes'],sha256=source['archive_sha256']) as obj:
                index=obj.index();expected=json.loads(Path(source['reference']).read_bytes())['rows'];need('actual full file index',index==tuple(tuple(r) for r in expected))
                for row in source['selected']:
                    provisional=obj.read(row['path'],row['bytes']);need('actual member bytes '+row['path'],type(provisional) is bytes and len(provisional)==row['bytes'] and sha(provisional)==row['sha256'])
                    if row is source['selected'][-1]:
                        view=memoryview(provisional);same=True
                        for offset in range(0,len(view),65536):same=same and view[offset:offset+65536]==os.pread(expected_fd,min(65536,len(view)-offset),offset)
                        need('actual entire tree equals independent Git bytes',same);del view
                    selected.append(dict(path=row['path'],bytes=len(provisional),sha256=sha(provisional)));del provisional
                obj.verify();facts=dataclasses.asdict(obj.transport())
            scan_count=scans.call_count;stream_count=streams.call_count
        need('exact real consumer scan budget',scan_count==2 and stream_count==2*len(index)+len(source['selected']))
        need('caller archive offset unchanged',os.lseek(fd,0,os.SEEK_CUR)==0)
        after=os.fstat(expected_fd);need('independent reference generation unchanged',tuple(getattr(before,k) for k in ('st_dev','st_ino','st_mode','st_nlink','st_uid','st_gid','st_size','st_mtime_ns','st_ctime_ns'))==tuple(getattr(after,k) for k in ('st_dev','st_ino','st_mode','st_nlink','st_uid','st_gid','st_size','st_mtime_ns','st_ctime_ns')))
        return {'full_scans':scan_count,'member_streams':stream_count,'selected':selected,'transport':facts,'seconds':time.monotonic()-started,'published_after_normal_context_exit':True}
    finally:os.close(fd);os.close(expected_fd)


if __name__=='__main__':
    report={'complete':False,'checks':checks,'optimized':bool(sys.flags.optimize),'version':sys.version,'sys_platform':sys.platform,'executable':sys.executable,'flags':{n:getattr(sys.flags,n) for n in ('isolated','no_site','dont_write_bytecode','safe_path','ignore_environment','optimize')}};started=time.monotonic()
    try:
        config=json.loads(Path(sys.argv[2]).read_bytes())
        need('isolated supported Linux mode',sys.platform=='linux' and sys.flags.isolated==1 and sys.flags.no_site==1 and sys.flags.dont_write_bytecode==1 and sys.flags.safe_path and sys.flags.ignore_environment==1)
        for name,want in config['sources'].items():need('source pin '+name,sha((B/name).read_bytes())==want)
        parent=Path(sys.argv[1]);parent.mkdir(mode=0o700,exist_ok=False);root=parent/'store';root.mkdir(mode=0o700)
        saved=sys.argv[:]
        try:sys.argv=[str(B/'zip-transport-ram-check.py.txt'),str(parent/'legacy')];legacy=load('zip_store_legacy',B/'zip-transport-ram-check.py.txt')
        finally:sys.argv=saved
        legacy.run();report['legacy_controls']=legacy.controls;report['legacy_count']=len(legacy.controls)
        need('unchanged old authored control array',legacy.controls==json.loads((B/'zip-transport-ram-315-opt.stdout.json').read_bytes())['controls'])
        core=legacy.m;sys.modules['reader_zip']=core;tree=load('trusted_zip_tree',B/'reader_zip_tree.py')
        need('exact pinned module binding',tree.archive is core and Path(core.__file__).resolve()==B/'reader_zip.py')
        models();report['model_check_count']=len(checks)
        report['actual']=None if sys.flags.optimize else actual()
        report.update(complete=True,count=len(checks),seconds=time.monotonic()-started,ru_maxrss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,rss_unit='KiB' if sys.platform=='linux' else 'bytes')
    finally:
        report['count']=len(checks);print(json.dumps(report,sort_keys=True,separators=(',',':')),flush=True)
