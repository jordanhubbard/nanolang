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

def producer_failure_models(setup):
    def fresh(route):
        world,p,value=setup(route);storage={};p.publish(value,world.Path(world.path),storage);return world,p,value,storage
    for route in ('forced','held-writer'):
        def extra_link(w,storage):w.files[w.parent+'/extra-link']=w.files[w.path]
        def temp_exact(w,storage):w.files[storage['temporary_path']]=w.blob()
        def temp_other(w,storage):w.files[w.parent+'/.owned-capture-leftover']=w.blob()
        changes=[('bytes',lambda w,s:w.files[w.path].update(raw=w.files[w.path]['raw'][:-1]+b'!'),True),('size',lambda w,s:w.files[w.path].update(raw=w.files[w.path]['raw']+b'!'),True),('links',extra_link,True),('nonregular',lambda w,s:w.files[w.path].update(mode=0o040600),True),('device',lambda w,s:w.files[w.path].update(device=99),True),('inode',lambda w,s:w.files[w.path].update(inode=999),True),('lexists temporary',temp_exact,False),('glob temporary',temp_other,False),('gid during read',lambda w,s:setattr(w,'after_read',lambda blob:blob.update(gid=3333)),True)]
        for label,change,opened in changes:
            w,p,value,storage=fresh(route);change(w,storage);before=(w.calls.count('open'),w.calls.count('close'));raised('strict disk refusal '+route+label,lambda:p.retained_readback(value,w.Path(w.path),storage),expected=RuntimeError);need('strict refusal closes exactly when opened '+route+label,(w.calls.count('open'),w.calls.count('close'))==(before[0]+int(opened),before[1]+int(opened)))
        for key,replacement in [('bytes',32*1024**2+1),('nlink',2),('sha256','bad'),('temporary_path','/wrong'),('published',False),('error','postlink error'),('temporary_removed',False),('path','/wrong'),('device',True),('inode',0)]:
            w,p,value,storage=fresh(route);storage[key]=replacement;before=len(w.calls);raised('retained precondition '+route+key,lambda:p.retained_readback(value,w.Path(w.path),storage),expected=RuntimeError);need('retained precondition performs no IO '+route+key,len(w.calls)==before)
        w,p,value,storage=fresh(route);storage=dict(reversed(list(storage.items())));before=len(w.calls);raised('retained key order '+route,lambda:p.retained_readback(value,w.Path(w.path),storage),expected=RuntimeError);need('retained key order no IO '+route,len(w.calls)==before)
        w,p,value,storage=fresh(route);_,receipt=p.retained_readback(value,w.Path(w.path),storage)
        def mutating(value,path,record,**kw):record['device']+=1;return receipt
        with patch.object(p,'_readback_strict',side_effect=mutating):raised('retention detects callee mutation '+route,lambda:p.retained_readback(value,w.Path(w.path),storage),expected=RuntimeError)
        # Every combination is explicit: pending body failures retain priority
        # even over a secondary KeyboardInterrupt/SystemExit; success never does.
        for ambient in (False,True):
            for primary_kind in (None,ValueError,KeyboardInterrupt,SystemExit):
                for secondary_kind in (OSError,KeyboardInterrupt,SystemExit):
                    w,p,value,storage=fresh(route);secondary=secondary_kind('secondary close');w.fail['close']=secondary;primary=None if primary_kind is None else primary_kind('primary body')
                    if primary is not None:w.fail['read']=primary
                    label=route+str(ambient)+str(primary_kind)+str(secondary_kind)
                    def exercise():
                        error=raised('explicit close matrix '+label,lambda:p.retained_readback(value,w.Path(w.path),storage),identity=secondary if primary is None else primary)
                        need('explicit close attempted '+label,w.calls.count('close')==1)
                        if primary is not None:need('secondary BaseException retained on primary '+label,error.publication_readback_close_error==repr(secondary))
                    if ambient:
                        try:raise RuntimeError('foreign handled error')
                        except RuntimeError:exercise()
                    else:exercise()

def reader_reason_models(case,reader,args):
    base=list(args(case));route=case[0]
    def refuse(reason,values,label):
        error=raised('private gate '+route+label,lambda:reader._verify(*values),expected=reader._Invalid);need('attributed reason '+route+label,error.reason==reason)
        error=raised('public refusal '+route+label,lambda:reader.verify(*values),expected=reader.PublicationRefusal);need('public reason remains redacted '+route+label,str(error)=='I refuse my reported publication evidence.' and error.__cause__ is None and error.__context__ is None)
    def field(which,key,value,reason):
        data=copy.deepcopy(case[which]);data[key]=value;values=list(base);values[which]=encode(data);refuse(reason,values,str(which)+key+repr(value))
    for which,prefix in [(2,'storage'),(3,'receipt')]:
        for key in ['path','sha256']:
            field(which,key,'/wrong' if key=='path' else '0'*64,prefix+'_'+key)
        for key,low,high in [('bytes',0,len(base[1])+1),('nlink',0,2),('device',-1,2**127),('inode',0,2**127)]:
            for value in [True,low,high]:field(which,key,value,'json_integer' if value==2**127 else prefix+'_'+key)
        for key in ['device','inode']:field(which,key,case[which][key]+1,'source_identity')
        values=list(base);values[which]=encode(dict(reversed(list(case[which].items()))));refuse(prefix+'_keys',values,str(which)+'key order')
        for label,raw in [('compact',(json.dumps(case[which],separators=(',',':'))+'\n').encode()),('missing LF',base[which][:-1]),('CRLF',base[which].replace(b'\n',b'\r\n'))]:
            values=list(base);values[which]=raw;refuse(prefix+'_canonical',values,str(which)+label)
        for key in case[which]:
            values=list(base);data=copy.deepcopy(case[which]);del data[key];values[which]=encode(data);refuse(prefix+'_keys',values,str(which)+'missing'+key)
    for key,value in [('published',False),('error','error'),('temporary_removed',False)]:field(2,key,value,'storage_state')
    field(2,'temporary_path','/wrong','storage_temporary_path')
    for key in ['schema','mode','uid','effective_uid','gid']:
        for value in [True,-1,2**32]:field(3,key,value,'receipt_'+key)
    for key in ['source_host_identity_checked','caller_bytes_checked','zip_readback_checked']:field(3,key,not case[3][key],'receipt_flags')
    values=list(base);data=copy.deepcopy(case[2]);data['bytes']=1.0;values[2]=encode(data);refuse('json_nonnumber',values,'localized float')
    values=list(base);values[2]=b'{"path":"duplicate",'+base[2][1:];refuse('json_duplicate',values,'duplicate real field')
    row=base[4][0];digest='a'*64
    bad_indexes=[('list',list(base[4]),'index_type'),('row list',([*row],),'index_row'),('over count',(row,)*16385,'index_type'),('unsorted',(row,('aaa',0,digest)),'index_order'),('duplicate',(row,row),'index_order'),('missing',(('elsewhere',0,digest),),'index_manifest'),('size limit',((row[0],1024**3+1,digest),),'index_size'),('negative size',((row[0],-1,digest),),'index_size'),('bool size',((row[0],True,digest),),'index_size'),('digest',((row[0],row[1],'bad'),),'index_digest'),('total',tuple(('data/'+str(i),1024**3,digest) for i in range(9)),'index_total')]
    for path in ['/absolute','a/../b','a/./b','a//b','nonascii-\u00e9','/','']:
        bad_indexes.append((path,((path,0,digest),),'index_path'))
    for label,rows,reason in bad_indexes:values=list(base);values[4]=rows;refuse(reason,values,'index '+label)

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
    publication_loads=[]
    for filename in manifest['python_files']:
        for node in ast.walk(ast.parse(sources['successor/'+filename])):
            if isinstance(node,ast.Call) and isinstance(node.func,(ast.Name,ast.Attribute)) and (node.func.id if isinstance(node.func,ast.Name) else node.func.attr)=='_load' and any(isinstance(arg,ast.Constant) and arg.value=='publication.py' for arg in node.args):publication_loads.append((filename,node))
    need('one package publication load',len(publication_loads)==1 and publication_loads[0][0]=='controller_owner.py' and ast.unparse(publication_loads[0][1])=="io._load('owned_capture_publication', 'publication.py')")
    load_node=next(n for n in io_tree.body if isinstance(n,ast.FunctionDef) and n.name=='_load');owner_binding=[n for n in owner_tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='publication' for t in n.targets)];need('one actual owner publication binding',len(owner_binding)==1)
    cases=[]
    def setup(route):
        path=reader.OUTPUT+'/controls/'+route+'/manifest.json';world=model.World(path);p=selected('actual_publication_'+route,raw,{'publish','readback','_readback_strict','retained_readback'},dict(copy=copy,re=re,json=json,hashlib=hashlib,stat=stat,sys=sys,os=world.os,Path=world.Path,tempfile=world.tempfile));value=dict(kind='reported publication model',acceptance=False);return world,p,value
    def args(case):
        route,value,storage,receipt=case;payload=encode(value);relative='controls/'+route+'/manifest.json';return route,payload,encode(storage),encode(receipt),((relative,len(payload),sha(payload)),),1001
    def refuse(name,call,target=reader):
        error=raised(name,call,expected=target.PublicationRefusal);need(name+' privacy',str(error)=='I refuse my reported publication evidence.' and error.__cause__ is None and error.__context__ is None and error.__suppress_context__ is True)
    with fence() as hits:
        producer_failure_models(setup)
        for route in ('forced','held-writer'):
            world,p,value=setup(route);loads=[]
            def fake_exec(loaded):need('loader exact selected module '+route,loaded is p and p.retained_readback.__globals__ is p.__dict__);loads.append('exec')
            def fake_spec(name,location):
                need('real loader resolves candidate publication '+route,name=='owned_capture_publication' and str(location)==str(D/'successor'/'publication.py') and sha(raw)==manifest['files']['publication.py']['sha256']);loads.append('spec');return types.SimpleNamespace(loader=types.SimpleNamespace(exec_module=fake_exec))
            def fake_module(spec):loads.append('module');return p
            loader_globals={'BASE':D/'successor','importlib':types.SimpleNamespace(util=types.SimpleNamespace(spec_from_file_location=fake_spec,module_from_spec=fake_module))};exec(compile(ast.Module(body=[load_node],type_ignores=[]),'<actual _load>','exec',dont_inherit=True,optimize=sys.flags.optimize),loader_globals)
            owner_module=types.ModuleType('publication_model_owner_'+route);owner_module.__dict__.update(copy=copy,io=types.SimpleNamespace(_load=loader_globals['_load']));klass=ast.ClassDef(name='ModelOwner',bases=[],keywords=[],body=owner_nodes,decorator_list=[],type_params=[]);ast.fix_missing_locations(klass);exec(compile(ast.Module(body=owner_binding+[klass],type_ignores=[]),'<actual owner binding/methods>','exec',dont_inherit=True,optimize=sys.flags.optimize),owner_module.__dict__);owner=owner_module.ModelOwner();owner._manifest=value;owner._publish(world.Path(world.path));alias={'owner':owner_module};exec(compile(ast.Module(body=aliases,type_ignores=[]),'<actual controller alias>','exec',dont_inherit=True,optimize=sys.flags.optimize),alias);need('same publishing/retention module '+route,loads==['spec','module','exec'] and alias['publication'] is owner_module.publication is p and p.retained_readback.__globals__ is p.__dict__)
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
            reader_reason_models(case,reader,args)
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
    index=variant('index',[("_need(index.get(relative)==(length,digest),'index_manifest')",'_need(True)')]);values=list(args(cases[0]));values[4]=((values[4][0][0],1,'0'*64),)
    with fence() as hits:need('index guard disabled accepts counterexample',index.verify(*values).reported_publication_relations_match);need('disabled index no IO',hits==[])
    uid=variant('UID',[("_int(receipt['uid'],expected_effective_uid,expected_effective_uid,'receipt_uid')","_int(receipt['uid'],0,2**32-1,'receipt_uid')"),("_int(receipt['effective_uid'],expected_effective_uid,expected_effective_uid,'receipt_effective_uid')","_int(receipt['effective_uid'],0,2**32-1,'receipt_effective_uid')")]);bad=list(copy.deepcopy(cases[0]));bad[3]['uid']=1002;bad[3]['effective_uid']=1002
    with fence() as hits:need('UID guard disabled accepts counterexample',uid.verify(*args(bad)).reported_publication_relations_match);need('disabled UID no IO',hits==[])
    canonical=variant('canonical',[("_need(_encode(value)==raw,prefix+'_canonical')","_need(True)")]);values=list(args(cases[0]));values[2]=(json.dumps(cases[0][2],separators=(',',':'))+'\n').encode()
    with fence() as hits:need('canonical guard disabled accepts counterexample',canonical.verify(*values).reported_publication_relations_match);need('disabled canonical no IO',hits==[])
    binding=variant('source_identity',[("_need((receipt['device'],receipt['inode'])==(storage['device'],storage['inode']),'source_identity')","_need(True)")]);bad=list(copy.deepcopy(cases[0]));bad[3]['device']+=1
    with fence() as hits:need('source binding guard disabled accepts counterexample',binding.verify(*args(bad)).reported_publication_relations_match);need('disabled source binding no IO',hits==[])
    ordering=variant('index_order',[("_need(previous<path,'index_order')","_need(True)")]);values=list(args(cases[0]));values[4]=values[4]*2
    with fence() as hits:need('index structure guard disabled accepts counterexample',ordering.verify(*values).reported_publication_relations_match);need('disabled index structure no IO',hits==[])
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
