"""I isolate one sealed fake-process data harness; I grant no native authority."""
import ast
import contextlib
import errno
import hashlib
import importlib.machinery
import importlib.util
import io
import json
import os
from pathlib import Path
import signal
import sys
import sysconfig
import tempfile
import threading

B=Path(__file__).resolve().parent
ROOT=B.parents[4]
EVENTS=('subprocess.Popen','_posixsubprocess.fork_exec','os.fork','os.forkpty','os.exec','os.execve',
    'os.posix_spawn','os.posix_spawnp','os.spawn','os.spawnv','os.system','os.kill','os.killpg',
    'signal.pthread_kill','ctypes.dlopen','ctypes.call_function','sys.settrace','sys.setprofile','threading.settrace')


def need(value,message):
    if not value:raise RuntimeError('I refuse my preparation model: '+message)


def sha(raw):return hashlib.sha256(raw).hexdigest()


def snapshot_signals():
    return {int(number):signal.getsignal(number) for number in signal.valid_signals()},set(signal.pthread_sigmask(signal.SIG_BLOCK,[]))


def initial_signals(value):
    handlers,mask=value;ignores={int(getattr(signal,name)) for name in ('SIGPIPE','SIGXFZ','SIGXFSZ') if hasattr(signal,name)}
    return not mask and all(handler==signal.SIG_DFL or number==int(signal.SIGINT) and handler is signal.default_int_handler or number in ignores and handler==signal.SIG_IGN for number,handler in handlers.items()) and all(handlers[int(number)] is handler for number,handler in ((signal.SIGINT,signal.default_int_handler),(signal.SIGTERM,signal.SIG_DFL),(signal.SIGHUP,signal.SIG_DFL)))


def public_signals(value):
    handlers,mask=value
    return dict(mask=sorted(int(n) for n in mask),handlers={str(n):('SIG_DFL' if h==signal.SIG_DFL else 'SIG_IGN' if h==signal.SIG_IGN else 'default_int_handler' if h is signal.default_int_handler else getattr(h,'__qualname__',type(h).__name__)) for n,h in sorted(handlers.items())})


def unchanged_or_closed(before,after,initial):
    need(before[1]==after[1]==initial[1],'a changed signal mask')
    for number,handler in before[0].items():
        current=after[0][number]
        if current is handler or current==handler:continue
        owner=getattr(handler,'__self__',None)
        need(owner is not None and getattr(handler,'__name__',None)=='_receive' and
            getattr(owner,'_owner_closed',None) is True and getattr(owner,'_installed',None)==[] and
            current is initial[0][number],'a changed or unrestored case signal handler')


def main():
    need(len(sys.argv)==3,'missing audit/probe arguments');log=Path(sys.argv[1]);probe=sys.argv[2]
    pins=json.loads((B/'legacy-preparation-current-inputs.json').read_bytes())
    bodies={name:(B/name).read_bytes() for name in pins['files']}
    for name,row in pins['files'].items():need(sha(bodies[name])==row['sha256'] and len(bodies[name])==row['bytes'],'changed sealed '+name)
    executable=Path(sys.executable).resolve(strict=True);binary_bytes=executable.stat().st_size
    measured=sum(len(raw) for raw in bodies.values());synthetic=16*1024**2
    required_bytes=max(8192,4*(measured+binary_bytes+synthetic));required_inodes=max(1000,4*(len(bodies)+512+128))
    status=os.statvfs('/dev/shm');free=status.f_bavail*status.f_frsize
    need(free>=required_bytes and status.f_favail>required_inodes,'insufficient /dev/shm headroom')
    admission=dict(input_bytes=measured,executable=str(executable),executable_bytes=binary_bytes,synthetic_allowance=synthetic,
        safety_factor=4,required_bytes=required_bytes,observed_free_bytes=free,required_free_inodes=required_inodes,observed_free_inodes=status.f_favail)
    baseline=snapshot_signals()
    if not initial_signals(baseline):
        print(json.dumps(dict(kind='environment_prerequisite_refusal',signals=public_signals(baseline))));return 78
    fd=os.open(log,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_APPEND|os.O_CLOEXEC,0o600)
    write,terminate=os.write,os._exit
    def abort(event,code=86):
        try:write(fd,(event+'\n').encode('ascii',errors='backslashreplace'))
        except BaseException:pass
        terminate(code)
    roots={str(Path(sysconfig.get_path(key)).resolve()) for key in ('stdlib','platstdlib')}
    imported=set(pins['import_files']);allowed_paths={str((B/name).resolve()):name for name in imported}
    own=str(Path(__file__).resolve());execs=[];loads=[];selectors=[];selector_pins=set();trace_install=[True]
    def stdlib(path):
        return not any(part in ('site-packages','dist-packages') for part in Path(path).parts) and any(path==root or path.startswith(root+'/') for root in roots)
    def permitted(path,caller):
        if path.startswith('<frozen '):return 'trusted-frozen-interpreter'
        if path in allowed_paths:return 'sealed-local-source'
        if path==own:return 'sealed-launcher'
        if not path.startswith('<') and stdlib(str(Path(path).resolve())):return 'trusted-stdlib'
        if path.startswith('<') and not caller.startswith('<') and stdlib(str(Path(caller).resolve())):return 'trusted-stdlib-generated'
        if path in pins['capture_fragment_names'] and caller==str(B/'command-producer-capture-model.py.txt'):return 'sealed-capture-AST-fragment'
        if path=='admitted-ci_select_capture_clang.py' and caller==str(B/'native_controller.py'):return 'synthetic-fixture-selector'
        return None
    def audit(event,args):
        if event=='sys.settrace' and trace_install[0]:trace_install[0]=False;return
        if event in EVENTS or event.startswith(('os.exec','os.posix_spawn','os.spawn')):abort(event)
        if event=='exec':
            code=args[0];path=code.co_filename;caller=sys._getframe(1).f_code.co_filename
            category=permitted(path,caller)
            if category is None:abort('unsealed-exec')
            execs.append(dict(origin=path,category=category))
        elif event=='import' and len(args)>1 and args[1]:
            path=str(Path(args[1]).resolve())
            if path not in allowed_paths and not stdlib(path):abort('unsealed-import')
        elif event=='compile' and len(args)>1 and args[1]=='admitted-ci_select_capture_clang.py':
            value=args[0];need(type(value) in (str,bytes),'nonliteral fixture selector')
            digest=sha(value.encode() if type(value) is str else value)
            if digest not in selector_pins:abort('unbound-selector-compile')
            selectors.append(digest)
    sys.addaudithook(audit)
    def trace(frame,event,arg):
        if event=='exception' and isinstance(arg[1],OSError) and arg[1].errno==errno.ENOSPC:abort('ENOSPC',87)
        return trace
    def unraisable(arg):
        if isinstance(arg.exc_value,OSError) and arg.exc_value.errno==errno.ENOSPC:abort('ENOSPC',87)
        abort('unraisable-error',89)
    sys.settrace(trace);sys.unraisablehook=unraisable
    def forbidden_thread_trace(*args,**kwargs):abort('threading.settrace')
    threading.settrace=forbidden_thread_trace
    if hasattr(threading,'settrace_all_threads'):threading.settrace_all_threads=forbidden_thread_trace
    real_spec=importlib.util.spec_from_file_location
    class SealedLoader(importlib.machinery.SourceFileLoader):
        def get_code(self,fullname):
            name=allowed_paths[str(Path(self.path).resolve())]
            return compile(bodies[name],str(B/name),'exec',dont_inherit=True,optimize=sys.flags.optimize)
    def spec(name,location=None,*,loader=None,submodule_search_locations=None):
        path=str(Path(location).resolve()) if location is not None else ''
        if path in allowed_paths:
            loads.append(dict(alias=name,file=allowed_paths[path]));loader=SealedLoader(name,path)
        elif path and not stdlib(path):abort('unsealed-loader')
        return real_spec(name,location,loader=loader,submodule_search_locations=submodule_search_locations)
    importlib.util.spec_from_file_location=spec
    def load(name,file):
        value=spec(name,B/file);module=importlib.util.module_from_spec(value);value.loader.exec_module(module);return module
    if probe!='run':
        if probe in ('signal-pid','signal-group'):
            need(sys.platform.startswith('linux') and int(Path('/proc/sys/kernel/pid_max').read_text())<2147483647,'unsafe signal-probe PID')
            pump=load('audit_signal_wrapper_probe','process_pump.py')
            (pump.signal_pid if probe=='signal-pid' else pump.signal_group)(2147483647,0)
        elif probe=='enospc':
            def failure():raise OSError(errno.ENOSPC,'synthetic resource probe')
            try:failure()
            except OSError:pass
        elif probe=='trace-replacement':sys.settrace(None)
        elif probe=='profile-replacement':sys.setprofile(None)
        elif probe=='thread-trace-replacement':threading.settrace(None)
        elif probe=='unsealed-code':exec(compile('pass','<unsealed-probe-origin>','exec'),{})
        elif probe=='unsealed-loader':spec('unsealed_probe',B/'not-an-admitted-import.py')
        elif probe=='unsealed-import':sys.audit('import','unsealed_probe','/not-an-admitted-import.py',None,None,None)
        elif probe=='unraisable':
            class Failure:exc_value=ValueError('synthetic unraisable probe')
            sys.unraisablehook(Failure())
        else:sys.audit(probe)
        abort('probe-did-not-stop',90)
    scratch=tempfile.TemporaryDirectory(prefix='nanolang-current-preparation-',dir='/dev/shm');previous_temp=tempfile.tempdir
    tempfile.tempdir=scratch.name;cases=[];causes=[];target=None
    try:
        target=load('current_preparation_harness','check_native_controller.py')
        original_fixture=target.tool_fixture
        def fixture(*args,**kwargs):
            value=original_fixture(*args,**kwargs)
            digest=value.source.sources['scripts/ci_select_capture_clang.py']['sha256']
            need(sha((value.source.root/'scripts/ci_select_capture_clang.py').read_bytes())==digest,'unbound synthetic selector source')
            selector_pins.add(digest);return value
        target.tool_fixture=fixture
        original=target.check
        def checked(name,fn,error=False):
            before=snapshot_signals();caught=[]
            def observed():
                try:return fn()
                except BaseException as exc:caught.append(exc);raise
            original(name,observed,error)
            unchanged_or_closed(before,snapshot_signals(),baseline)
            need(sys.gettrace() is trace and importlib.util.spec_from_file_location is spec,'replaced harness instrumentation')
            if name in ('header changed between preprocessing and compile closure refuses','actual compiler version output mismatch blocks helper plans'):
                expected='I refuse '+('changed helper header/source closure.' if name.startswith('header') else 'a changed actual compiler version report.')
                need(len(caught)==1 and type(caught[0]) is target.n.admission.AdmissionRefusal and str(caught[0])==expected,'wrong corruption refusal cause')
                maps=target.LEDGER_HISTORY[-1];attempts=maps['command_attempts'];last=next(reversed(attempts))
                need(len({id(row) for row in maps.values()})==8 and attempts[last]['stage']=='complete','wrong corruption attempt stage')
                causes.append(dict(case=name,type=type(caught[0]).__name__,message=str(caught[0]),last_key=last,last_stage=attempts[last]['stage']))
            if name=='actual unadmitted local prepare refuses before any helper build':
                expected='I refuse '+('optimized native source admission.' if sys.flags.optimize else 'a non-Darwin-ARM64 controller host.')
                need(len(caught)==1 and type(caught[0]) is target.n.admission.AdmissionRefusal and str(caught[0])==expected,'wrong local prepare refusal cause')
                causes.append(dict(case=name,type=type(caught[0]).__name__,message=str(caught[0]),platform_guard_reached=not bool(sys.flags.optimize)))
            cases.append(name)
        target.check=checked
        def forbidden_git(*args,**kwargs):abort('unexpected-source-Git')
        target.n.admission.git=forbidden_git;target.n.admission.guard_commands.PinnedCommands.check_output=forbidden_git
        output=io.StringIO()
        with contextlib.redirect_stdout(output):target.main()
        result=json.loads(output.getvalue());expected=json.loads(bodies['control-tail-315-check_native_controller.stdout.json'])['controls']
        need(cases==[row['name'] for row in expected] and result['controls']==expected and result['count']==66,'missing or changed original case execution')
        need(snapshot_signals()==baseline,'unrestored final signals')
        for name,row in pins['files'].items():need(sha((B/name).read_bytes())==row['sha256'],'source changed during run '+name)
        need(os.fstat(fd).st_size==0,'unexpected audit event')
        print(json.dumps(dict(kind='isolated_current_preparation_data_model',runtime=dict(version='.'.join(map(str,sys.version_info[:3])),optimize=sys.flags.optimize,isolated=sys.flags.isolated),
            original=result,original_names=cases,adapter_checks=target.ADAPTER_CHECKS,case_causes=causes,storage_admission=admission,
            source_hashes_unchanged=True,audit_bytes=0,initial_signals=public_signals(baseline),final_signals_match=True,
            loaded_sources=loads,exec_origins=execs,synthetic_selector_compile_hashes=selectors,
            actual_native_tools=False,actual_product=False,whole_main_approved=False,release_accepted=False),sort_keys=True,indent=2))
    finally:
        tempfile.tempdir=previous_temp;scratch.cleanup()
    return 0


if __name__=='__main__':raise SystemExit(main())
