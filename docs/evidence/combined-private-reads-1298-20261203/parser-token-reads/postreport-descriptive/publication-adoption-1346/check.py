"""I qualify one adopted trusted-reader entry; artifact inputs remain bytes."""
import ast,copy,dataclasses,hashlib,importlib.util,io,json,os,signal,socket,stat,subprocess,sys,threading,time,types,_thread,builtins
from pathlib import Path
from contextlib import ExitStack,contextmanager
from unittest.mock import patch
D=Path(__file__).resolve().parent;R=Path.cwd();B=D.parent;H=B/'publication-control-1346-v4'
checks=[];requests=[];graphs=[];probes=[];executions=[];stat_probes=[];stat_events=[];call_profiles=[];serial=0
KEYS=('control','ready_raw','run_raw','manifest_raw','inventory_raw','policy_raw','prepared_raw','control_raw','owner_raw','streams','index_rows')
ROOT='/__nanolang_trusted_reader_1346__';BASE=ROOT+'/readers'
ALLOWED={ROOT,BASE,*[BASE+'/'+n for n in ('held_writer.py','detached_identity.py','sample_status.py')]}
REAL_EXEC=builtins.exec;REAL_LSTAT=os.lstat;REAL_STAT=os.stat
STAT_FILES=tuple(BASE+'/'+n for n in ('held_writer.py','detached_identity.py','sample_status.py'))
STATIC=('reader_git_tree','reader_source','reader_roots','fixture_protocol','held_writer','reader_fixture_protocol','reader_control_capture','reader_publication','reader_epoch','reader_control_document')
DYNAMIC=('protocol_fixture_checks','fixture_identity','identity_phase_boundary','held_detached_queries','held_detached_identity','held_status_binding')
def need(label,ok):
    if not ok:raise AssertionError(label)
    checks.append(label)
def sha(raw):return hashlib.sha256(raw).hexdigest()
def encode(v):return (json.dumps(v,sort_keys=True,ensure_ascii=True,allow_nan=False)+'\n').encode()
def semantic(v):return sha(encode(dataclasses.asdict(v)))
def token(v):
    if type(v) is bytes:return ('bytes',len(v),sha(v))
    if type(v) is tuple:return tuple(token(x) for x in v)
    return v
def load(raw,label,file_path=None):
    global serial
    serial+=1;m=types.ModuleType(label+str(serial));m.__file__=str(D/(label+'.py') if file_path is None else file_path);sys.modules[m.__name__]=m
    REAL_EXEC(compile(raw,m.__file__,'exec',dont_inherit=True,optimize=sys.flags.optimize),m.__dict__);return m

def direct_phase():
    old=load((H/'check.py').read_bytes(),'trusted_direct_harness',H/'check.py');factory=old.module;installed={};owner=[]
    need('direct old harness physical base preserved',old.E==H)
    def module(name,raw):
        m=factory(name,raw)
        if name=='control_publication_pinned_loader':
            original=m.Pinned.load
            def capture(pinned):
                document=original(pinned);owner.append(pinned)
                for alias in STATIC:installed[alias]=sys.modules[alias]
                verify=document.verify
                def observe(*values):
                    try:value=verify(*values)
                    except BaseException as error:
                        if type(error) is document.DocumentRefusal:requests.append((values,'document',None))
                        raise
                    else:requests.append((values,'success',semantic(value)));return value
                document.verify=observe;return document
            m.Pinned.load=capture
        return m
    old.module=module;previous=sys.argv
    ownership=[];primary=None
    try:
        sys.argv=[str(H/'check.py'),str(H/'reader-pins.json')];report=old.main()
    except BaseException as error:primary=error
    finally:
        sys.argv=previous
        for alias,module in installed.items():
            owned=sys.modules.get(alias) is module;ownership.append((alias,owned))
            if owned:del sys.modules[alias]
    if primary is not None:raise primary
    for alias,owned in ownership:need('direct exact alias ownership '+alias,owned)
    need('direct prior source/data controls pass',report['complete'] and report['count']==4358)
    need('direct unchanged source epoch reproduced',report['static_epoch_reproduced'] is True)
    need('direct aliases removed',all(n not in sys.modules for n in STATIC+DYNAMIC))
    need('bounded nonvacuous captured public requests',0<len(requests)<=512)
    captured=len(requests);unique={}
    for values,kind,digest in requests:
        key=sha(encode(token(values)))
        need('duplicate public request has consistent outcome',key not in unique or unique[key]==(values,kind,digest))
        unique[key]=(values,kind,digest)
    requests[:]=unique.values();report['captured_public_calls']=captured
    return report

@contextmanager
def monitored(*,exec_hook=None,lstat_hook=None,stat_provider=None):
    hits=[];before=set(sys.modules)
    def forbidden(name):
        def fail(*a,**kw):hits.append(name);raise AssertionError('I refuse actual API IO.')
        return fail
    def lstat(path,*a,**kw):
        name=os.fspath(path);probes.append(name)
        if name not in ALLOWED or a or kw:hits.append('unadmitted lstat');raise AssertionError('I refuse unadmitted path metadata.')
        if lstat_hook is not None:
            handled,value=lstat_hook(name)
            if handled:return value
        return REAL_LSTAT(path)
    def probe_stat(path,*a,**kw):
        name=os.fspath(path);event=dict(path=name if type(name) is str else ['bytes',name.hex()],outcome='attempt');stat_events.append(event)
        if type(name) is not str or name not in STAT_FILES or a or not (not kw or set(kw)=={'follow_symlinks'} and kw['follow_symlinks'] is True):
            event['outcome']='forbidden_arguments';hits.append('unadmitted stat');raise AssertionError('I refuse unadmitted stat.')
        try:
            if stat_provider is None:value=REAL_STAT(path,*a,**kw)
            else:value=stat_provider(path,*a,**kw)
        except BaseException as error:
            if type(error) is FileNotFoundError and error.errno==2:
                event['outcome']='ENOENT';stat_probes.append((name,'ENOENT'));raise
            event['outcome']='forbidden_error';hits.append('non-ENOENT stat');raise
        event['outcome']='forbidden_success';hits.append('successful stat');raise AssertionError('I refuse an existing synthetic file.')
    def execute(code,*a,**kw):
        filename=getattr(code,'co_filename','')
        if filename.startswith(BASE+'/'):
            executions.append(filename)
            if exec_hook is not None:return exec_hook(code,a,kw)
        return REAL_EXEC(code,*a,**kw)
    fences=[(builtins,['open']),(io,['open']),(os,['open','read','write','fstat','listdir','scandir','readlink','close','fork','execv','execve','system','kill','killpg','mkdir','unlink','rename','replace','pipe','getpid','getppid','geteuid']),(subprocess,['Popen','run']),(socket,['socket']),(signal,['signal','raise_signal','alarm','pthread_sigmask']),(threading.Thread,['start']),(_thread,['start_new_thread']),(time,['time','time_ns','monotonic','monotonic_ns','perf_counter','perf_counter_ns','sleep','clock_gettime_ns'])]
    with ExitStack() as stack:
        for obj,names in fences:
            for name in names:
                if hasattr(obj,name):stack.enter_context(patch.object(obj,name,side_effect=forbidden(name)))
        stack.enter_context(patch.object(os,'stat',side_effect=probe_stat));stack.enter_context(patch.object(os,'lstat',side_effect=lstat));stack.enter_context(patch.object(builtins,'exec',side_effect=execute))
        yield hits
    need('API forbidden calls zero',hits==[])
    need('API no first stdlib imports',set(sys.modules)-set(STATIC+DYNAMIC)<=before)

def public_refusal(label,action,kind):
    error=None
    try:action()
    except Exception as caught:error=caught
    need(label+' exact kind',type(error) is kind)
    expected='I refuse my reported control document.' if kind.__name__=='DocumentRefusal' else 'I refuse my trusted publication reader entry.'
    need(label+' exact redacted diagnostic',error.args==(expected,) and error.__cause__ is None and error.__context__ is None and error.__suppress_context__ is True)

def main():
    config=json.loads((D/'pins.json').read_bytes());sources={n:(R/p).read_bytes() for n,p in config['paths'].items()}
    need('all trusted inputs prehashed',all(sha(sources[n])==v for n,v in config['files'].items()))
    need('actual isolated flags',sys.flags.isolated==sys.flags.no_site==sys.flags.dont_write_bytecode==sys.flags.ignore_environment==1 and sys.flags.safe_path)
    adoption=json.loads(sources['adoption.json']);manifest=json.loads(sources['candidate-manifest.json'])
    need('adopt exact96/31/15',len(adoption['producer'])==96 and len(adoption['code_roles'])==31 and len(adoption['readers'])==15 and adoption['code_roles']==manifest['python_files'])
    for name,row in adoption['producer'].items():need('actual adopted producer '+name,row==dict(path=config['paths']['producer/'+name],bytes=len(sources['producer/'+name]),sha256=sha(sources['producer/'+name])) and manifest['files'][name]==dict(bytes=row['bytes'],sha256=row['sha256']))
    for name,row in adoption['references'].items():need('actual adopted reference '+name,row==dict(path=config['paths'][name],bytes=len(sources[name]),sha256=sha(sources[name])))
    for name,row in adoption['readers'].items():need('actual adopted reader '+name,row==dict(path=config['paths']['reader/'+name],bytes=len(sources['reader/'+name]),sha256=sha(sources['reader/'+name])))
    prior=json.loads(sources['prior-seal.json']);changed=[n for n,v in prior['sha256'].items() if sha((R/n).read_bytes())!=v];need('prior1751 unchanged except roadmap',len(prior['sha256'])==1751 and changed==['docs/ROADMAP.md'])
    direct=direct_phase();raw=sources['trusted_reader.py'];loader_raw=sources['reader-loader.py.txt'];reader_raw={n:sources['reader/'+n] for n in adoption['readers']}
    expected=tuple((row['name'],row['file'],row['sha256']) for row in adoption['graph'])
    def wrapper():return load(raw,'adopted_trusted_reader')
    w=wrapper()
    def call(values,*,entry=None,adopt=None,loader=None,readers=None):
        target=w if entry is None else entry
        start=len(executions);stat_start=len(stat_probes)
        try:return target.verify_control(sources['adoption.json'] if adopt is None else adopt,loader_raw if loader is None else loader,reader_raw if readers is None else readers,**dict(zip(KEYS,values)))
        finally:
            expected_stats=[(name,'ENOENT') for name in executions[start:] if name in STAT_FILES] if sys.version_info[:2]==(3,12) else []
            need('exact versioned per-call stat profile',stat_probes[stat_start:]==expected_stats)
            call_profiles.append(dict(executions=len(executions)-start,stat_records=stat_probes[stat_start:]))
    def clean(entry):need('exact API cleanup state',entry._ACTIVE is None and entry._BROKEN is False and all(n not in sys.modules for n in STATIC+DYNAMIC))
    positive={}
    for values,kind,digest in requests:
        if kind=='success':positive.setdefault(values[0],(values,digest))
    need('both route positive controls captured',set(positive)=={'forced','held-writer'})
    def good(route='forced',entry=None):
        target=w if entry is None else entry;values,digest=positive[route];result=call(values,entry=target)
        need('same-wiring positive '+route,semantic(result)==digest and result.native_execution is False and result.independent_full_reader_checked is False)
        need('exact actual17record graph',target._LAST_GRAPH==expected);graphs.append(target._LAST_GRAPH)
        need('postcleanup dataclass attributes fields repr',len(dataclasses.fields(result))>0 and repr(result).startswith('Result(') and result.root.declared_bundle_files==96 and result.publication.reported_publication_relations_match is True)
        clean(target);return result
    replay=[]
    for values,kind,digest in requests:
        with monitored():
            if kind=='document':good(values[0]);public_refusal('attributed API document',lambda:call(values),w.DocumentRefusal)
            else:need('semantic API positive replay',semantic(call(values))==digest)
            need('API replay actual graph',w._LAST_GRAPH==expected);graphs.append(w._LAST_GRAPH);clean(w)
        replay.append(dict(request_sha256=sha(encode(token(values))),outcome=kind,semantic_sha256=digest))
    values=positive['forced'][0]
    class Bytes(bytes):pass
    class Mapping(dict):pass
    variants=[('descriptor wrong',dict(adopt=b'{}')),('descriptor subclass',dict(adopt=Bytes(sources['adoption.json']))),('loader wrong',dict(loader=b'pass')),('loader subclass',dict(loader=Bytes(loader_raw))),('mapping subclass',dict(readers=Mapping(reader_raw))),('missing source',dict(readers={n:v for n,v in reader_raw.items() if n!='reader_epoch.py'})),('extra source',dict(readers={**reader_raw,'foreign.py':b'pass'})),('nonbytes source',dict(readers={**reader_raw,'reader_epoch.py':'bad'})),('bytes subclass source',dict(readers={**reader_raw,'reader_epoch.py':Bytes(reader_raw['reader_epoch.py'])})),('bad source bytes',dict(readers={**reader_raw,'reader_epoch.py':b'pass'}))]
    for label,kw in variants:
        start=len(executions)
        with monitored():public_refusal(label,lambda:call(values,**kw),w.EntryRefusal);clean(w)
        need(label+' before any reader execution',len(executions)==start)
    mutated=dict(reader_raw)
    with monitored():
        need('same caller mapping initially passes',semantic(call(values,readers=mutated))==positive['forced'][1]);clean(w)
        mutated['reader_epoch.py']=b'changed';public_refusal('caller mutation between calls',lambda:call(values,readers=mutated),w.EntryRefusal);clean(w)
    for mode in ('directory','symlink'):
        start=len(executions)
        def occupied(name):return (True,types.SimpleNamespace(st_mode=stat.S_IFDIR if mode=='directory' else stat.S_IFLNK)) if name==ROOT else (False,None)
        with monitored(lstat_hook=occupied):public_refusal('occupied synthetic root '+mode,lambda:call(values),w.EntryRefusal);clean(w)
        need('occupied root before reader execution',len(executions)==start)
    foreign=types.ModuleType('foreign_owned_elsewhere');sys.modules[STATIC[0]]=foreign
    try:
        with monitored():public_refusal('occupied static alias',lambda:call(values),w.EntryRefusal);need('foreign preentry alias preserved',sys.modules[STATIC[0]] is foreign and w._ACTIVE is None and not w._BROKEN)
    finally:del sys.modules[STATIC[0]]
    for primary in (RuntimeError('partial'),KeyboardInterrupt('partial'),SystemExit(71)):
        count=[0];original=importlib.util.spec_from_file_location
        def interrupt(code,a,kw):
            count[0]+=1
            if count[0]==3:raise primary
            return REAL_EXEC(code,*a,**kw)
        with monitored(exec_hook=interrupt):
            if isinstance(primary,Exception):public_refusal('ordinary partial load',lambda:call(values),w.EntryRefusal)
            else:
                observed=None
                try:call(values)
                except BaseException as error:observed=error
                need('midload interrupt exact identity',observed is primary)
            need('midload exercised third reader exec',count[0]==3);clean(w);need('midload factory restored',importlib.util.spec_from_file_location is original)
        with monitored():good()
    outer_tokens=[];count=[0]
    def reentry(code,a,kw):
        count[0]+=1
        if count[0]==3:
            token=w._ACTIVE;public_refusal('recursive call',lambda:call(values),w.EntryRefusal);need('outer token survives recursive refusal',w._ACTIVE is token and token is not None and not w._BROKEN);outer_tokens.append(True)
        return REAL_EXEC(code,*a,**kw)
    with monitored(exec_hook=reentry):good()
    need('reentry injection exercised once',outer_tokens==[True])
    # I inject only trusted verification actions after the final reader exec.
    document_negative=next(v for v,k,d in requests if k=='document')
    for effect in ('foreign_none','foreign_alias','foreign_factory','post_root','post_baseexception','primary_interrupt_cleanup','ordinary_cleanup','document_cleanup','interrupt_teardown_cleanup'):
        target=wrapper();original=importlib.util.spec_from_file_location;foreign_factory=lambda *a,**kw:None;replacement=None if effect=='foreign_none' else types.ModuleType('trusted_injected_foreign');primary=KeyboardInterrupt('primary') if effect in ('primary_interrupt_cleanup','interrupt_teardown_cleanup') else RuntimeError('primary');teardown=SystemExit(72);root_calls=[0]
        def inject(code,a,kw):
            result=REAL_EXEC(code,*a,**kw)
            if code.co_filename==BASE+'/reader_control_document.py':
                namespace=a[0];verify=namespace['verify']
                def action(*args):
                    if effect in ('foreign_none','foreign_alias','primary_interrupt_cleanup','ordinary_cleanup','document_cleanup','interrupt_teardown_cleanup'):sys.modules[STATIC[0]]=replacement
                    if effect=='foreign_factory':importlib.util.spec_from_file_location=foreign_factory
                    if effect in ('primary_interrupt_cleanup','ordinary_cleanup','post_baseexception','interrupt_teardown_cleanup'):raise primary
                    return verify(*args)
                namespace['verify']=action
            return result
        def late_root(name):
            frame=sys._getframe(2)
            # unittest.mock frames sit between lstat and the wrapper; I walk boundedly.
            for _ in range(12):
                if frame is None:break
                if frame.f_code.co_name=='_absent_root' and frame.f_code.co_filename.endswith('/adopted_trusted_reader.py'):
                    root_calls[0]+=1
                    if root_calls[0]==2:
                        if effect=='post_root':return True,types.SimpleNamespace(st_mode=stat.S_IFDIR)
                        if effect in ('post_baseexception','interrupt_teardown_cleanup'):raise teardown
                    break
                frame=frame.f_back
            return False,None
        before=len(executions)
        try:
            with monitored(exec_hook=inject,lstat_hook=late_root):
                chosen=document_negative if effect=='document_cleanup' else values
                if effect in ('post_baseexception','interrupt_teardown_cleanup','primary_interrupt_cleanup'):
                    observed=None
                    try:call(chosen,entry=target)
                    except BaseException as error:observed=error
                    need('cleanup non-Exception priority '+effect,observed is (teardown if effect=='post_baseexception' else primary))
                else:public_refusal('unclean success/error '+effect,lambda:call(chosen,entry=target),target.EntryRefusal)
                need('unclean terminal latch '+effect,target._BROKEN is True and target._ACTIVE is None)
                need('other owned aliases removed '+effect,all(n not in sys.modules for n in STATIC[1:]+DYNAMIC))
                if effect in ('foreign_none','foreign_alias','primary_interrupt_cleanup','ordinary_cleanup','document_cleanup','interrupt_teardown_cleanup'):need('exact foreign alias preserved',sys.modules[STATIC[0]] is replacement)
                if effect=='foreign_factory':need('exact foreign factory preserved',importlib.util.spec_from_file_location is foreign_factory)
                stopped=(len(executions),len(probes));public_refusal('broken wrapper refuses before IO',lambda:call(values,entry=target),target.EntryRefusal);need('broken wrapper executes no reader or probe',(len(executions),len(probes))==stopped)
        finally:
            if STATIC[0] in sys.modules and sys.modules[STATIC[0]] is replacement:del sys.modules[STATIC[0]]
            if importlib.util.spec_from_file_location is foreign_factory:importlib.util.spec_from_file_location=original
        need('cleanup injection actually loaded graph',len(executions)>before)
        with monitored():good()
    # I test the monitor itself; these deliberate hits grant no artifact coverage.
    for fault in ('success','other_errno','bytes_path','dir_fd'):
        with monitored():good()
        observed=None;fault_hits=None
        def provider(*a,**kw):
            if fault=='other_errno':raise PermissionError(13,'my injected stat')
            return types.SimpleNamespace(st_mode=stat.S_IFREG)
        try:
            with monitored(stat_provider=provider) as hit_list:
                fault_hits=hit_list
                try:
                    if fault=='bytes_path':os.stat(STAT_FILES[0].encode())
                    elif fault=='dir_fd':os.stat(STAT_FILES[0],dir_fd=0)
                    else:os.stat(STAT_FILES[0],follow_symlinks=True)
                except (OSError,AssertionError):pass
        except AssertionError as error:observed=error
        need('stat monitor selftest detects '+fault,type(observed) is AssertionError and observed.args==('API forbidden calls zero',) and bool(fault_hits))
    need('version-specific permitted stat paths',set(n for n,o in stat_probes)==(set(STAT_FILES) if sys.version_info[:2]==(3,12) else set()))
    need('all captured requests replayed',len(replay)==len(requests))
    need('all observed probes within approved five paths',set(probes)<=ALLOWED and ROOT in probes)
    need('final1751 prior custody',all(n=='docs/ROADMAP.md' or sha((R/n).read_bytes())==v for n,v in prior['sha256'].items()))
    need('current input pins unchanged',all(sha((R/p).read_bytes())==config['files'][n] for n,p in config['paths'].items()))
    return dict(complete=True,count=len(checks),checks=checks,version=sys.version,executable=sys.executable,flags={n:getattr(sys.flags,n) for n in ('isolated','no_site','dont_write_bytecode','safe_path','ignore_environment','optimize')},optimized=bool(sys.flags.optimize),direct_controls=direct['count'],public_requests=replay,captured_public_calls=direct['captured_public_calls'],stat_records=stat_probes,stat_monitor_events=stat_events,per_call_profiles=call_profiles,api_reader_executions=len(executions),graph_records=[list(row) for row in expected],successful_graphs=len(graphs),observed_probe_paths=sorted(set(probes)),probe_count=len(probes),adoption_sha256=sha(sources['adoption.json']),actual_trusted_reader_entry_checked=True,static_epoch_reproduced=True,artifact_code_executed=False,actual_host_authenticated=False,independent_full_reader_checked=False,whole_main_approved=False,native_execution=False,release_accepted=False)
if __name__=='__main__':
    report=dict(complete=False,checks=checks);start=time.monotonic()
    try:report=main()
    finally:report.update(count=len(checks),seconds=time.monotonic()-start);print(json.dumps(report,sort_keys=True),flush=True)
