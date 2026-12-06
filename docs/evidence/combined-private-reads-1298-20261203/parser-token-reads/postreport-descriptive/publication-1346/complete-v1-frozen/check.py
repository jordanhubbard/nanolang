"""I run only an approved in-memory publication source/model cohort."""
from pathlib import Path
import ast,copy,dataclasses,hashlib,io,json,os,re,signal,socket,stat,sys,threading,time,types,subprocess,_thread
from contextlib import ExitStack,contextmanager
from unittest.mock import patch
D=Path(__file__).resolve().parent;B=D.parent;checks=[];variant_records=[]
def need(name,ok):
    if not ok:raise AssertionError(name)
    checks.append(name)
def sha(raw):return hashlib.sha256(raw).hexdigest()
def encode(value):return (json.dumps(value,indent=2,ensure_ascii=True)+'\n').encode()
def module(name,raw):
    need('fresh module '+name,name not in sys.modules);m=types.ModuleType(name);m.__file__='<'+name+'>';sys.modules[name]=m;exec(compile(raw,m.__file__,'exec',dont_inherit=True,optimize=sys.flags.optimize),m.__dict__);return m
def selected(name,raw,names,namespace):
    tree=ast.parse(raw);nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names];need('selected actual AST '+name,len(nodes)==len(names));m=types.ModuleType(name);m.__dict__.update(namespace);exec(compile(ast.Module(body=nodes,type_ignores=[]),'<'+name+'>','exec',dont_inherit=True,optimize=sys.flags.optimize),m.__dict__);return m
def raised(name,fn,expected=None,identity=None):
    try:fn()
    except BaseException as error:
        need(name,error is identity if identity is not None else isinstance(error,expected));return error
    raise AssertionError('I expected refusal: '+name)
FENCES=[(__import__('builtins'),['open']),(io,['open']),(os,['open','read','write','stat','lstat','fstat','listdir','scandir','readlink','close','fork','execv','execve','system','kill','killpg','mkdir','unlink','rename','replace','pipe','getpid','getppid','geteuid']),(subprocess,['Popen','run']),(socket,['socket']),(signal,['signal','raise_signal','alarm','pthread_sigmask']),(threading.Thread,['start']),(_thread,['start_new_thread']),(time,['time','time_ns','monotonic','monotonic_ns','perf_counter','perf_counter_ns','sleep','clock_gettime_ns'])]
@contextmanager
def fence():
    hits=[]
    def blocked(label):
        def fail(*a,**kw):hits.append(label);raise AssertionError('I refuse an actual IO call.')
        return fail
    with ExitStack() as stack:
        for obj,names in FENCES:
            for name in names:
                if hasattr(obj,name):stack.enter_context(patch.object(obj,name,side_effect=blocked(name)))
        yield hits

def main():
    config=json.loads(Path(sys.argv[1]).read_bytes());sources={n:(D/n).read_bytes() for n in config['files']}
    for n,h in config['files'].items():need('input source pin '+n,sha(sources[n])==h)
    need('supported isolated flags',sys.flags.isolated==sys.flags.no_site==sys.flags.dont_write_bytecode==sys.flags.ignore_environment==1 and sys.flags.safe_path is True)
    model=module('publication_fake_io',sources['model_io.py.txt']);reader=module('publication_data_reader',sources['reader_publication.py']);raw=sources['successor/publication.py'];old=sources['../publication.py'];newtree=ast.parse(raw);oldtree=ast.parse(old)
    for name in ('publish','readback'):
        find=lambda tree:next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
        need('byte-identical public '+name,ast.get_source_segment(raw.decode(),find(newtree))==ast.get_source_segment(old.decode(),find(oldtree)))
    manifest=json.loads(sources['candidate-manifest.json']);oldmanifest=json.loads(sources['../gitexec-successor-manifest.json']);changed=[]
    need('single complete directory',set(p.name for p in (D/'successor').iterdir())==set(manifest['files']) and len(manifest['files'])==96 and len(manifest['python_files'])==31)
    for name,ref in manifest['files'].items():
        body=sources['successor/'+name];need('materialized package pin '+name,ref==dict(bytes=len(body),sha256=sha(body)))
        if ref!=oldmanifest['files'][name]:changed.append(name)
    need('exact two overrides',set(changed)=={'publication.py','native_controller.py'} and manifest['python_files']==oldmanifest['python_files'])
    delta=json.loads(sources['source-delta.json']);controller=sources['successor/native_controller.py'].decode();inverse=controller.replace(delta['controller_after'],delta['controller_before']);need('whole controller inverse',controller.count(delta['controller_after'])==2 and inverse.encode()==sources['../native_controller.py'])
    prefix=raw.decode().removesuffix(delta['publication_suffix']).replace('import hashlib\n'+delta['publication_import_additions'],'import hashlib\n',1);need('whole publication inverse',prefix.encode()==old)
    ct=ast.parse(controller);ot=ast.parse(sources['../native_controller.py']);defs=lambda t:{n.name:ast.dump(n,include_attributes=False) for n in t.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))};a=defs(ct);b=defs(ot);need('only two definitions change',{n for n in b if a[n]!=b[n]}==set(delta['controller_functions']) and set(a)==set(b))
    aliases=[n for n in ct.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='publication' for t in n.targets)];need('actual owner alias source',len(aliases)==1 and ast.unparse(aliases[0])=='publication = owner.publication')
    owner_tree=ast.parse(sources['successor/controller_owner.py']);owner_class=next(n for n in owner_tree.body if isinstance(n,ast.ClassDef) and n.name=='OwnedPump');owner_nodes=[n for n in owner_class.body if isinstance(n,ast.FunctionDef) and n.name in ('_publish','final_manifest_storage')]
    io_tree=ast.parse(sources['successor/controller_io.py']);need('unchanged BASE loader path',sha(sources['successor/controller_io.py'])==oldmanifest['files']['controller_io.py']['sha256'] and "BASE/filename" in sources['successor/controller_io.py'].decode());need('unchanged owner publication binding',"publication=io._load('owned_capture_publication','publication.py')" in sources['successor/controller_owner.py'].decode())
    # I extract the real normalize method; its globals are trusted stdlib only.
    run_tree=ast.parse(sources['successor/observer_run.py']);normalize=next(n for n in ast.walk(run_tree) if isinstance(n,ast.FunctionDef) and n.name=='_normalize');normal_nodes=[n for n in run_tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in ('RunRefusal','require','_raw_shape','_nonfinite')]+[n for n in run_tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='MAX_DOCUMENT' for t in n.targets)]+[normalize];ns={'json':json};exec(compile(ast.Module(body=normal_nodes,type_ignores=[]),'<actual normalize>','exec',dont_inherit=True,optimize=sys.flags.optimize),ns);phase_tree=ast.parse(sources['successor/phase_window.py']);phase_nodes=[n for n in phase_tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in ('Refusal','DuplicateKey','unique_object')];phase={};exec(compile(ast.Module(body=phase_nodes,type_ignores=[]),'<actual unique object>','exec',dont_inherit=True,optimize=sys.flags.optimize),phase);normal_self=types.SimpleNamespace(_core=types.SimpleNamespace(product=types.SimpleNamespace(phase=types.SimpleNamespace(unique_object=phase['unique_object']))))
    cases=[]
    def setup(route):
        path=reader.OUTPUT+'/controls/'+route+'/manifest.json';world=model.World(path);p=selected('actual_publication_'+route,raw,{'publish','readback','_readback_strict','retained_readback'},dict(copy=copy,re=re,json=json,hashlib=hashlib,stat=stat,sys=sys,os=world.os,Path=world.Path,tempfile=world.tempfile));value=dict(kind='reported publication model',acceptance=False);return world,p,value
    def args(case):
        route,value,storage,receipt=case;payload=encode(value);relative='controls/'+route+'/manifest.json';return route,payload,encode(storage),encode(receipt),((relative,len(payload),sha(payload)),),1001
    def refuse(name,call,target=reader):
        error=raised(name,call,expected=target.PublicationRefusal);need(name+' privacy',str(error)=='I refuse my reported publication evidence.' and error.__cause__ is None and error.__context__ is None and error.__suppress_context__ is True)
    with fence() as hits:
        for route in ('forced','held-writer'):
            world,p,value=setup(route);on={'copy':copy,'publication':p,'__name__':'publication_owner_model'};klass=ast.ClassDef(name='ModelOwner',bases=[],keywords=[],body=owner_nodes,decorator_list=[]);ast.fix_missing_locations(klass);exec(compile(ast.Module(body=[klass],type_ignores=[]),'<actual owner methods>','exec',dont_inherit=True,optimize=sys.flags.optimize),on);owner=on['ModelOwner']();owner._manifest=value;owner.publication=p;owner._publish(world.Path(world.path));alias={'owner':owner};exec(compile(ast.Module(body=aliases,type_ignores=[]),'<actual controller alias>','exec',dont_inherit=True,optimize=sys.flags.optimize),alias);need('same publishing/retention module '+route,alias['publication'] is p and p.retained_readback.__globals__ is p.__dict__)
            original=owner.final_manifest_storage;retained,receipt=alias['publication'].retained_readback(value,world.Path(world.path),original);need('actual storage nonmutation '+route,original==owner.final_manifest_storage==retained and original is not retained and owner._manifest_storage is not retained)
            pair=ns['_normalize'](normal_self,dict(owner_manifest_storage=retained,owner_manifest_readback=receipt));need('actual normalize projection identity '+route,encode(pair['owner_manifest_storage'])==encode(retained) and encode(pair['owner_manifest_readback'])==encode(receipt))
            case=(route,value,copy.deepcopy(retained),copy.deepcopy(receipt));cases.append(case);result=reader.verify(*args(case));need('reported publication positive '+route,type(result) is reader.Result and result.reported_publication_relations_match and all(v is False for k,v in dataclasses.asdict(result).items() if type(v) is bool and k!='reported_publication_relations_match'))
            retained['device']=999;receipt['device']=999;need('returned mutations do not affect owner '+route,owner.final_manifest_storage==original)
            old_result=p.readback(value,world.Path(world.path),original);need('old public exact five keys '+route,set(old_result)=={'bytes','sha256','source_host_identity_checked','caller_bytes_checked','zip_readback_checked'})
            for key,replacement in [('mode',0o100644),('uid',1002)]:
                world.files[world.path][key]=replacement;raised('strict refuses '+route+key,lambda:p.retained_readback(value,world.Path(world.path),original),expected=RuntimeError);world.files[world.path][key]=0o100600 if key=='mode' else 1001
            close=OSError('modeled close failure');world.fail['close']=close
            try:raise ValueError('ambient unrelated')
            except ValueError as ambient:
                raised('strict ambient close propagates '+route,lambda:p.retained_readback(value,world.Path(world.path),original),identity=close)
                old_result=p.readback(value,world.Path(world.path),original);need('legacy ambient close defect observed '+route,old_result['caller_bytes_checked'] is True and hasattr(ambient,'publication_readback_close_error'))
            for primary in (ValueError('body'),KeyboardInterrupt(),SystemExit(17)):
                world.fail['read']=primary
                try:raise RuntimeError('foreign ambient')
                except RuntimeError:err=raised('strict local primary '+route+type(primary).__name__,lambda:p.retained_readback(value,world.Path(world.path),original),identity=primary);need('local primary retains close diagnostic '+route+type(primary).__name__,hasattr(err,'publication_readback_close_error'))
            world.fail.clear();world.after_read=lambda blob:blob.update(gid=3333);raised('strict ownership changes during read '+route,lambda:p.retained_readback(value,world.Path(world.path),original),expected=RuntimeError)
        for failure in ['unlink','stat.2']:
            world,p,value=setup('forced');storage={};error=OSError('modeled postlink '+failure);world.fail[failure]=error
            raised('publisher retains postlink failure '+failure,lambda:p.publish(value,world.Path(world.path),storage),identity=error)
            need('failed postlink leaves published nonauthoritative bytes '+failure,world.path in world.files and storage['published'] is True and (storage.get('temporary_removed') is not True or 'post_publication_stat_error' in storage))
            raised('retention refuses failed postlink '+failure,lambda:p.retained_readback(value,world.Path(world.path),storage),expected=RuntimeError)
        for case in cases:
            route=case[0]
            for which,values in [(2,{'published':False,'error':'post link failure','temporary_removed':False,'nlink':2,'device':True,'inode':0,'bytes':True,'sha256':'0'*64,'temporary_path':'/wrong'}),(3,{'schema':True,'mode':0o100644,'uid':1002,'effective_uid':1002,'gid':True,'nlink':2,'device':999,'inode':999,'caller_bytes_checked':False,'source_host_identity_checked':False,'zip_readback_checked':True})]:
                for key,value in values.items():
                    bad=list(copy.deepcopy(case));bad[which][key]=value;refuse('projection '+route+str(which)+key,lambda:reader.verify(*args(bad)))
            for key in ['temporary_cleanup_error','post_publication_stat_error','unknown']:
                bad=list(copy.deepcopy(case));bad[2][key]=None;refuse('extra storage '+route+key,lambda:reader.verify(*args(bad)))
            for which in (2,3):
                for key in list(case[which]):
                    bad=list(copy.deepcopy(case));del bad[which][key];refuse('missing projection key '+route+str(which)+key,lambda:reader.verify(*args(bad)))
            values=list(args(case));values[4]=((values[4][0][0],1,'0'*64),);refuse('independent inventory binding '+route,lambda:reader.verify(*values))
            for raw_bad in [b'bad',b'\xff',b'{"x":1,"x":2}',b'{"x":NaN}',b'['*20+b']'*20,b' '*4097]:
                values=list(args(case));values[2]=raw_bad;refuse('malformed projection '+route+repr(raw_bad[:24]),lambda:reader.verify(*values))
            for value in (True,-1,2**32):
                values=list(args(case));values[5]=value;refuse('expected UID exact type/bounds '+route+repr(value),lambda:reader.verify(*values))
            goodargs=args(case);cap=max(len(goodargs[2]),len(goodargs[3]))
            with patch.object(reader,'MAX_PROJECTION',cap):need('projection cap admitted '+route,reader.verify(*goodargs).reported_publication_relations_match)
            with patch.object(reader,'MAX_PROJECTION',cap-1):refuse('projection cap exceeded '+route,lambda:reader.verify(*goodargs))
            with patch.object(reader,'MAX_MANIFEST',len(goodargs[1])):need('manifest cap admitted '+route,reader.verify(*goodargs).reported_publication_relations_match)
            with patch.object(reader,'MAX_MANIFEST',len(goodargs[1])-1):refuse('manifest cap exceeded '+route,lambda:reader.verify(*goodargs))
            magic=[]
            class Hostile(str):
                def __eq__(self,other):magic.append('eq');raise AssertionError('I refuse overloaded equality.')
                def __hash__(self):magic.append('hash');raise AssertionError('I refuse overloaded hashing.')
            values=list(goodargs);values[0]=Hostile(route);refuse('primitive control type '+route,lambda:reader.verify(*values))
            values=list(goodargs);values[4]=((Hostile(values[4][0][0]),*values[4][0][1:]),);refuse('primitive inventory path '+route,lambda:reader.verify(*values));need('no input magic methods '+route,magic==[])
            try:raise ValueError('private ambient path')
            except ValueError:
                values=list(args(case));values[2]=b'bad';refuse('active exception redaction '+route,lambda:reader.verify(*values))
            for primary in (KeyboardInterrupt(),SystemExit(19)):
                with patch.object(reader,'_json',side_effect=primary):raised('reader primary identity '+route+type(primary).__name__,lambda:reader.verify(*args(case)),identity=primary)
        need('no modeled or reader actual IO',hits==[])
    # Diagnostic variants compile only retained source bytes after authorization.
    def variant(label,edits):
        text=sources['reader_publication.py'].decode()
        for before,after in edits:need('unique variant anchor '+label,text.count(before)==1);text=text.replace(before,after)
        variant_records.append(dict(name=label,sha256=sha(text.encode()),edits=edits));return module('publication_bad_'+label,text)
    index=variant('index',[('_need(index.get(relative)==(length,digest))','_need(True)')]);values=list(args(cases[0]));values[4]=((values[4][0][0],1,'0'*64),)
    with fence() as hits:need('index guard disabled accepts counterexample',index.verify(*values).reported_publication_relations_match);need('disabled index no IO',hits==[])
    uid=variant('UID',[("_int(receipt['uid'],expected_effective_uid,expected_effective_uid)","_int(receipt['uid'],0,2**32-1)"),("_int(receipt['effective_uid'],expected_effective_uid,expected_effective_uid)","_int(receipt['effective_uid'],0,2**32-1)")]);bad=list(copy.deepcopy(cases[0]));bad[3]['uid']=1002;bad[3]['effective_uid']=1002
    with fence() as hits:need('UID guard disabled accepts counterexample',uid.verify(*args(bad)).reported_publication_relations_match);need('disabled UID no IO',hits==[])
    for label,expr,obj,method in [('open','__import__("builtins").open("/never","rb")',__import__('builtins'),'open'),('stat','__import__("os").stat("/never")',os,'stat'),('process','__import__("subprocess").run(["/never"])',subprocess,'run'),('signal','__import__("signal").signal(2,0)',signal,'signal'),('thread','__import__("threading").Thread().start()',threading.Thread,'start'),('clock','__import__("time").monotonic_ns()',time,'monotonic_ns'),('network','__import__("socket").socket()',socket,'socket')]:
        bad=variant(label,[('    index=_index(index_rows);','    '+expr+'\n    index=_index(index_rows);')])
        with patch.object(obj,method,side_effect=AssertionError('I lack my primary fence.')):
            with fence() as hits:refuse('injected '+label,lambda:bad.verify(*args(cases[0])),target=bad)
        need('injected class attribution '+label,hits==[method])
    for n,h in config['files'].items():need('final source pin '+n,sha((D/n).read_bytes())==h)
    return dict(complete=True,count=len(checks),checks=checks,variants=variant_records,version=sys.version,executable=sys.executable,flags={n:getattr(sys.flags,n) for n in ('isolated','no_site','dont_write_bytecode','safe_path','ignore_environment','optimize')},optimized=bool(sys.flags.optimize),actual_publication_function_ASTs=True,full_controller_or_package_imported=False,actual_FD_or_native_executed=False,expected_uid_bound_to_host=False,control_document_projection_bound=False,package_policy_updated=False,full_reader_checked=False,release_accepted=False)
if __name__=='__main__':
    report=dict(complete=False,checks=checks);started=time.monotonic()
    try:report=main()
    finally:report.update(count=len(checks),seconds=time.monotonic()-started);print(json.dumps(report,sort_keys=True,separators=(',',':')),flush=True)
