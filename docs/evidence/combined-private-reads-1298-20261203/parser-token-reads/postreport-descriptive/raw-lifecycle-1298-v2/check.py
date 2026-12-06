"""I qualify pure trusted raw-reader source/data models; I execute no native work."""
from pathlib import Path
import ast,copy,dataclasses,hashlib,importlib.util,io,json,os,signal,socket,subprocess,sys,threading,time,types,_thread
from contextlib import ExitStack,contextmanager
from unittest.mock import patch
D=Path(__file__).resolve().parent;checks=[];cases=[];variants=[];diagnostics=[];base_arguments={};old_context=None
def need(label,ok):
    if not ok:raise AssertionError(label)
    checks.append(label)
def sha(raw):return hashlib.sha256(raw).hexdigest()
def encode(value):return (json.dumps(value,indent=2,ensure_ascii=True,allow_nan=False)+'\n').encode()
def raised(label,fn,kind,*,exact=False):
    try:fn()
    except BaseException as error:need(label,type(error) is kind if exact else isinstance(error,kind));return error
    raise AssertionError('I expected refusal: '+label)
def module(name,raw,path):
    need('fresh trusted module '+name,name not in sys.modules);m=types.ModuleType(name);m.__file__=str(path);sys.modules[name]=m;exec(compile(raw,str(path),'exec',dont_inherit=True,optimize=sys.flags.optimize),m.__dict__);return m
FENCE=[(__import__('builtins'),['open']),(io,['open']),(os,['open','read','pread','write','pwrite','stat','lstat','fstat','listdir','scandir','readlink','close','fork','execv','execve','system','kill','killpg','pipe','getpid','getppid','getpgid','getsid','getuid','geteuid','getgid','getegid','mkdir','unlink','remove','rename','replace','rmdir','symlink','link','truncate','chmod','chdir','getcwd','access','dup','dup2','posix_spawn','popen','waitpid']),(subprocess,['Popen','run','call']),(socket,['socket','create_connection']),(signal,['signal','pthread_sigmask','raise_signal','alarm','setitimer']),(threading.Thread,['start']),(_thread,['start_new_thread']),(time,['time','time_ns','monotonic','monotonic_ns','perf_counter','perf_counter_ns','clock_gettime','clock_gettime_ns','sleep','process_time','process_time_ns','thread_time','thread_time_ns'])]
@contextmanager
def fence():
    hits=[]
    def blocked(label):
        def fail(*a,**kw):hits.append(label);raise AssertionError('I refuse an unexpected operation: '+label)
        return fail
    with ExitStack() as stack:
        for obj,names in FENCE:
            for name in names:
                if hasattr(obj,name):stack.enter_context(patch.object(obj,name,new=blocked(getattr(obj,'__name__',type(obj).__name__)+'.'+name)))
        yield hits

def preserved(sources,config):
    global old_context
    old_path=(D/config['paths']['old_check']).resolve(strict=True);old=module('rawlife_preserved_source_controls',sources['old_check'],old_path);need('correct physical old H path',old.E==old_path.parent)
    original_module=old.module;old_loaders=[]
    def capturing_module(name,raw):
        m=original_module(name,raw)
        if name=='control_publication_pinned_loader':
            original_load=m.Pinned.load
            def tracked_load(owner):
                old_loaders.append(owner);return original_load(owner)
            m.Pinned.load=tracked_load
        if name=='control_publication_document_models':
            run=m.run
            def wrapped(h):
                global old_context
                old_context=h;verify=h.document.verify
                def capture(*args,**kw):
                    result=verify(*args,**kw);base_arguments.setdefault(args[0],args);return result
                with patch.object(h.document,'verify',new=capture):return run(h)
            m.run=wrapped
        return m
    old.module=capturing_module;saved=sys.argv[:]
    aliases=('reader_git_tree','reader_source','reader_roots','fixture_protocol','held_writer','reader_fixture_protocol','reader_control_capture','reader_publication','reader_epoch','reader_control_document')
    need('old static aliases initially absent',all(n not in sys.modules for n in aliases))
    try:
        sys.argv=[str(old_path),str((D/config['paths']['old_config']).resolve(strict=True))];report=old.main()
        need('preserved4358checks and exact static epoch',report['complete'] is True and report['count']==len(report['checks'])==4358 and report['static_epoch_reproduced'] is True and set(base_arguments)=={'forced','held-writer'})
        need('old source model context captured',old_context is not None)
        return report
    finally:
        sys.argv=saved
        for n in aliases:
            value=sys.modules.get(n)
            if any(getattr(getattr(value,'__loader__',None),'owner',None) is owner for owner in old_loaders):sys.modules.pop(n)

def selected_death(raw,status,path):
    tree=ast.parse(raw);nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('_raw_record','record_from_row')]
    need('two exact trusted death oracle functions',len(nodes)==2);m=types.ModuleType('rawlife_death_source_oracle');m.__file__=str(path);m.__dict__.update(status=status,require=status.require,integer=status.integer,sha=status.sha,copy=copy,FIELDS=(status.FIELDS-{'expected_stderr_sha256'})|{'strict_attempt'})
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path)+'::trusted-oracle','exec',dont_inherit=True,optimize=sys.flags.optimize),m.__dict__);return m

def helper_oracles(sources,k):
    admission=types.ModuleType('rawlife_source_admission_primitives')
    nodes=[n for n in ast.parse(sources['native_admission.py']).body if (isinstance(n,ast.ClassDef) and n.name=='AdmissionRefusal') or (isinstance(n,ast.FunctionDef) and n.name=='require')]
    need('exact admission class/require oracle source',len(nodes)==2)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'<trusted-native-admission-primitives>','exec',dont_inherit=True,optimize=sys.flags.optimize),admission.__dict__)
    result=types.ModuleType('rawlife_source_helpers');result.__dict__.update(product=types.SimpleNamespace(identity=k.identity),require=admission.require)
    nodes=[n for n in ast.parse(sources['native_controller.py']).body if isinstance(n,ast.FunctionDef) and n.name in ('default_alarm_policy','_nonfatal_fixture_policy','_identity_packet_facts')]
    need('three exact pure helper oracles',len(nodes)==3)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'<trusted-controller-pure-helpers>','exec',dont_inherit=True,optimize=sys.flags.optimize),result.__dict__)
    return result

def main():
    config=json.loads(Path(sys.argv[1]).read_bytes());sources={n:(D/p).read_bytes() for n,p in config['paths'].items()}
    for n,digest in config['files'].items():need('input pin '+n,sha(sources[n])==digest)
    version=sys.version.split()[0];e=config['interpreters'].get(version,{})
    need('exact interpreter identity',sys.executable==e.get('executable') and sys.version==e.get('sys_version') and sha(Path(sys.executable).read_bytes())==e.get('executable_sha256'))
    need('genuine isolated flags',sys.flags.isolated==sys.flags.no_site==sys.flags.no_user_site==sys.flags.ignore_environment==sys.flags.dont_write_bytecode==sys.flags.safe_path==1 and sys.flags.optimize in (0,1) and 'site' not in sys.modules)
    old_report=preserved(sources,config)
    need('old ten static aliases restored before new graph',all(n not in sys.modules for n in ('reader_git_tree','reader_source','reader_roots','fixture_protocol','held_writer','reader_fixture_protocol','reader_control_capture','reader_publication','reader_epoch','reader_control_document')))
    loader=module('rawlife_trusted_snapshot_loader',sources['reader-loader.py.txt'],D/'reader-loader.py.txt');reader_sources={n:sources['reader/'+n] for n in config['readers']};pinned=loader.Pinned(D/'readers',reader_sources,config['readers']);doc=None;graph=None;primary=None
    try:
        doc=pinned.load();graph=pinned.graph(doc);plan=json.loads(sources['loader-plan.json'])
        need('exact25ordered module instances',[(r['alias'],r['file']) for r in pinned.executed]==[(r['alias'],r['file']) for r in plan['expected_execution_order']] and len(pinned.executed)==25)
        need('exact19file25instance graph',len(graph)==25 and {n for m,n in graph.values()}==set(config['readers']) and len(config['readers'])==19)
        need('every graph instance actual trusted buffer',all(type(m.__loader__) is loader.Buffer and m.__loader__.owner is pinned and sha(reader_sources[n])==config['readers'][n] and Path(m.__file__)==D/'readers'/n for m,n in graph.values()))
        cases_module=module('rawlife_model_cases',sources['model_cases.py.txt'],D/'model_cases.py.txt');test_module=module('rawlife_test_cases',sources['test_cases.py.txt'],D/'test_cases.py.txt');death=selected_death(sources['death_sampler.py'],doc.capture.protocols.held.status,(D/config['paths']['death_sampler.py']).resolve(strict=True))
        h=types.SimpleNamespace(need=need,raised=raised,module=module,sha=sha,encode=encode,sources=sources,document=doc,owner_model=old_context.owner_model,old_document=old_context.document,base_arguments=base_arguments,death=death,helpers=helper_oracles(sources,doc.raw_lifecycle),cases=cases,variants=variants,diagnostics=diagnostics,config=config,loader=loader,pinned=pinned)
        # Model-only source record oracles are allowed here; runtime binding/IO functions are banned.
        banned=[];targets=[(doc.raw_lifecycle.forced,['verify_binding','bind_finalized']),(doc.raw_lifecycle.forced.custody,['bind_streams']),(doc.raw_lifecycle.held,['verify_binding','bind_finalized']),(doc.raw_lifecycle.held.status,['verify_binding']),(doc.raw_lifecycle.forced.status,['verify_binding'])]
        with fence() as hits,ExitStack() as stack:
            for obj,names in targets:
                for name in names:
                    def fail(*a,_name=name,**kw):banned.append(_name);raise AssertionError('I refuse a producer binding call.')
                    stack.enter_context(patch.object(obj,name,new=fail))
            test_module.run(h,cases_module.Models(h))
            need('finite IO/process/network/signal/thread/clock fence zero hits outside catches',hits==[])
            need('forbidden producer binding calls zero outside catches',banned==[])
        need('trusted graph unchanged after semantic cases',pinned.graph(doc)==graph)
        for n,digest in config['files'].items():need('final input pin '+n,sha((D/config['paths'][n]).read_bytes())==digest)
        return dict(complete=True,count=len(checks),checks=checks,preserved_source_data_count=4358,preserved_source_data_checks=old_report['checks'],version=sys.version,executable=sys.executable,flags={n:getattr(sys.flags,n) for n in ('isolated','no_site','dont_write_bytecode','safe_path','ignore_environment','optimize')},optimized=bool(sys.flags.optimize),cases=cases,variants=variants,diagnostics=diagnostics,source_records=pinned.executed,graph_instances=25,graph_files=19,all_six_raw_routes_checked=True,strict_forced_held_document_composed=True,other_four_whole_documents_checked=False,original_finish_request_clock_observed=False,original_finish_request_ordering_bound=False,whole_control_executed=False,actual_owner_custody_checked=False,native_execution=False,source_host_authenticated=False,clock_authenticated=False,independent_full_reader_checked=False,whole_main_approved=False,release_accepted=False)
    except BaseException as error:primary=error;raise
    finally:
        # I clear only aliases still owned by this fresh graph; foreign replacements survive.
        try:pinned.close()
        except BaseException:
            if primary is None:raise

if __name__=='__main__':
    report=dict(complete=False,checks=checks,cases=cases,variants=variants,diagnostics=diagnostics);started=time.monotonic()
    try:report=main()
    finally:report.update(count=len(checks),seconds=time.monotonic()-started);print(json.dumps(report,sort_keys=True,separators=(',',':')),flush=True)
