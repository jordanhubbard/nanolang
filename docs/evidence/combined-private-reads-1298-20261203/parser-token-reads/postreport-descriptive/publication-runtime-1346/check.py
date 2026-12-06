"""I qualify actual pinned Python initialization/FDs, not native controller bodies."""
from pathlib import Path
from contextlib import contextmanager,ExitStack
from unittest.mock import patch
import ast,hashlib,importlib.util,io,json,os,signal,socket,subprocess,sys,threading,time,types,_thread
J=Path(__file__).resolve().parent;checks=[];phases={};phase='setup';runtime_reports=[]
def need(label,value):
    if not value:raise AssertionError(label)
    checks.append(label);phases.setdefault(phase,[]).append(label)
def sha(raw):return hashlib.sha256(raw).hexdigest()
def encode(value):return (json.dumps(value,indent=2,ensure_ascii=True,allow_nan=False)+'\n').encode()
def raised(label,action,expected=None,identity=None):
    try:action()
    except BaseException as error:need(label,error is identity if identity is not None else isinstance(error,expected));return error
    raise AssertionError('I expected refusal: '+label)
def module(name,raw,path,*,optimize=None):
    need('fresh trusted snapshot '+name,name not in sys.modules);m=types.ModuleType(name);m.__file__=str(path);sys.modules[name]=m;exec(compile(raw,str(path),'exec',dont_inherit=True,optimize=sys.flags.optimize if optimize is None else optimize),m.__dict__);return m

@contextmanager
def safety():
    hits=[]
    def forbidden(label):
        def fail(*a,**kw):hits.append(label);raise AssertionError('I refuse an unexpected producer operation: '+label)
        return fail
    pairs=[(subprocess.Popen,['__init__']),(os,['_exit','fork','forkpty','execv','execve','execvp','execvpe','execl','execlp','execlpe','system','popen','posix_spawn','posix_spawnp','kill','killpg']),(signal,['signal','pthread_sigmask','raise_signal','alarm','setitimer']),(threading.Thread,['start']),(_thread,['start_new_thread']),(socket,['socket','create_connection'])]
    with ExitStack() as stack:
        for obj,names in pairs:
            for name in names:
                if hasattr(obj,name):stack.enter_context(patch.object(obj,name,new=forbidden(getattr(obj,'__name__',type(obj).__name__)+'.'+name)))
        yield hits

@contextmanager
def reader_fence():
    hits=[]
    def forbidden(label):
        def fail(*a,**kw):hits.append(label);raise AssertionError('I refuse reader IO: '+label)
        return fail
    pairs=[(__import__('builtins'),['open']),(io,['open']),(os,['open','read','write','stat','lstat','fstat','listdir','scandir','readlink','close','geteuid']),(time,['time','time_ns','monotonic','monotonic_ns','perf_counter','perf_counter_ns','sleep'])]
    with ExitStack() as stack:
        for obj,names in pairs:
            for name in names:
                if hasattr(obj,name):stack.enter_context(patch.object(obj,name,new=forbidden(name)))
        yield hits

def optimized_refusal(h):
    boot=h.bootstrap;bundle=boot.VerifiedBundle(h.source_root,h.manifest_path,h.manifest_sha);real_open=os.open;calls=[]
    def count_open(*a,**kw):calls.append(a);return real_open(*a,**kw)
    with patch.object(os,'open',new=count_open):error=raised('actual optimized bootstrap refusal',bundle.__enter__,expected=boot.BootstrapRefusal)
    need('exact optimized isolation cause and zero source opens',error.args==('I refuse a bootstrap without real isolated no-site no-bytecode unoptimized startup.',) and calls==[])
    need('optimized bootstrap leaves pre-entry state',bundle._root_fd is None and bundle._raw=={} and bundle._ever_entered is False and bundle._entered is False and bundle._closed is False and boot._ACTIVE is None and importlib.util.spec_from_file_location is boot.ORIGINAL_SPEC)
    return dict(contexts=1,executed_module_instances=0,graph=[],real_publication_fd_operations=False,actual_owner_lifecycle_checked=False,expected_optimized_refusal=True)

def main():
    global phase
    config=json.loads(Path(sys.argv[1]).read_bytes());sources={name:(J/path).read_bytes() for name,path in config['paths'].items()}
    for name,digest in config['files'].items():need('trusted current input '+name,sha(sources[name])==digest)
    version=sys.version.split()[0];need('exact supported interpreter and version',version in config['interpreters'] and sys.executable==config['interpreters'][version]['executable'] and sys.version==config['interpreters'][version]['sys_version'] and sha(Path(sys.executable).read_bytes())==config['interpreters'][version]['executable_sha256'])
    need('genuine isolated startup flags',sys.flags.isolated==sys.flags.no_site==sys.flags.no_user_site==sys.flags.ignore_environment==sys.flags.dont_write_bytecode==sys.flags.safe_path==1 and sys.flags.optimize in (0,1) and 'site' not in sys.modules)
    root=(J/config['source_root']).resolve(strict=True);manifest=(J/config['manifest']).resolve(strict=True);manifest_sha=config['manifest_sha256'];need('external current manifest pin',sha(manifest.read_bytes())==manifest_sha=='7cb3552e73fc57f3afc3f507db64122313461d0f52feafe5e8faec372df22d57')
    census=json.loads(sources['import-census.json']);need('static44instance29file prediction',census['instance_count']==44 and census['file_count']==29 and census['producer_code_executed'] is False)
    reader=module('publication_runtime_data_reader',sources['reader_publication.py'],(J/config['paths']['reader_publication.py']).resolve(strict=True));reader_cases=module('publication_runtime_reader_cases',sources['reader_cases.py.txt'],J/'reader_cases.py.txt');runtime_cases=module('publication_runtime_real_cases',sources['runtime_cases.py.txt'],J/'runtime_cases.py.txt')
    bootstrap=module('publication_runtime_bootstrap',sources['observer_bootstrap.py'],root/'observer_bootstrap.py',optimize=0)
    h=types.SimpleNamespace(need=need,raised=raised,encode=encode,sha=sha,bootstrap=bootstrap,source_root=root,manifest_path=manifest,manifest_sha=manifest_sha,census=census,schedule=json.loads(sources['runtime-schedule.json']),runtime_reports=runtime_reports,mode_root=J/'runs'/config['mode_labels'][version+('-opt' if sys.flags.optimize else '')])
    with safety() as hits:
        phase='reader'
        with reader_fence() as reader_hits:reader_cases.run(h,reader);need('pure reader fence zero calls outside caught errors',reader_hits==[])
        if sys.flags.optimize:
            phase='refusal';runtime=optimized_refusal(h)
        else:
            phase='runtime';runtime=runtime_cases.RuntimeCases(h).run();runtime['expected_optimized_refusal']=False
        phase='post';need('finite prohibited-operation guards zero calls',hits==[])
    for name,digest in config['files'].items():need('final trusted input '+name,sha((J/config['paths'][name]).read_bytes())==digest)
    return dict(complete=True,count=len(checks),checks=checks,phases=phases,version=sys.version,executable=sys.executable,flags={name:getattr(sys.flags,name) for name in ('isolated','no_site','no_user_site','ignore_environment','dont_write_bytecode','safe_path','optimize')},optimized=bool(sys.flags.optimize),runtime=runtime,runtime_reports=runtime_reports,trusted_bootstrap_compiled_optimize=0,controller_module_initialized=not bool(sys.flags.optimize),source_package_admitted=not bool(sys.flags.optimize),actual_observer_entry_executed=False,producer_prepare_or_main_executed=False,owner_constructed=False,owner_lifecycle_executed=False,native_helper_or_control_executed=False,workflow_or_build_executed=False,source_host_authenticated=False,independent_full_reader_checked=False,whole_main_approved=False,release_accepted=False)
if __name__=='__main__':
    report=dict(complete=False,checks=checks,phases=phases,runtime_reports=runtime_reports);started=time.monotonic()
    try:report=main()
    finally:report.update(count=len(checks),seconds=time.monotonic()-started);print(json.dumps(report,sort_keys=True,separators=(',',':')),flush=True)
