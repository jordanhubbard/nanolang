"""I model Git context/host/processes over real files and pipes; no native helper runs."""
import contextlib
import copy
import importlib.util
import json
import os
from pathlib import Path
import signal
import tempfile
import traceback
from types import SimpleNamespace
from unittest.mock import patch

BASE=Path(__file__).resolve().parent
SECRET=b'FIXTURE_PRIVATE_CONFIG_MARKER'
results=[]

def load(alias,name):
    spec=importlib.util.spec_from_file_location(alias,BASE/name);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

h=load('git_context_bootstrap_test','observer_bootstrap.py')
w=load('git_context_pipe_test','check_watched_pump.py')


def check(name,value):
    if not value:raise RuntimeError('I fail my Git-context control: '+name)
    results.append(dict(name=name,passed=True))


def refuse(name,action,kind,reason=None):
    try:action()
    except BaseException as error:
        check(name+' exact type',type(error) is kind)
        if reason is not None:check(name+' exact reason',reason in str(error))
        return error
    raise RuntimeError('I lose my Git-context refusal: '+name)


def throw(error):raise error


def raw_records(path,scope=b'global',value=SECRET):
    return scope+b'\0file:'+str(path).encode()+b'\0http.https://'+SECRET+b'.invalid/.extraheader\n'+value+b'\0'


class Runner:
    def __init__(self,core,raw):self.core=core;self.raw=raw;self.calls=[];self.paths=[];self.after=None;self.failure=None;self.last_model=None
    def __call__(self,directory,label,argv,*,cwd,environment,custody,seconds=60):
        core=self.core;self.calls.append((label,list(argv),cwd,dict(environment),seconds));self.paths.append(Path(directory))
        if self.failure is not None:raise self.failure
        body=self.raw(len(self.calls)) if callable(self.raw) else self.raw
        diagnostic=b''
        if type(body) is tuple:body,diagnostic=body
        original=w.p;w.p=core.capture;original_command=self.original
        try:
            with w.model(pump_type=core.owner.OwnedPump) as model:
                self.last_model=model
                class Process(w.legacy.SimulatedPopen):
                    def __init__(self,argv,**kwargs):
                        super().__init__(argv,**kwargs);self.pending=body;self.position=0
                        if diagnostic:self.write('stderr',diagnostic)
                        self.eof('stderr')
                def make(path,**kwargs):
                    model.pump.directory.rename(path);model.pump.directory=Path(path)
                    model.pump.memory_limit=kwargs['memory_limit'];return model.pump
                tick=model.pump.tick;selector=model.pump.selector.select
                def advance(timeout=.002):
                    for row in model.pump.children.values():
                        process=row['process']
                        if process.exit_status is None:
                            end=min(len(process.pending),process.position+4096)
                            if end>process.position:process.write('stdout',process.pending[process.position:end]);process.position=end
                            if process.position==len(process.pending):process.finish()
                    return tick(timeout)
                with patch.object(core.owner,'OwnedPump',make),patch.object(core.capture.subprocess,'Popen',Process),\
                     patch.object(model.pump,'tick',advance),patch.object(model.pump.selector,'select',lambda delay:selector(0)):
                    try:value=original_command(directory,label,argv,cwd=cwd,environment=environment,custody=custody,seconds=seconds)
                    finally:model.finalized=model.pump._owner_closed
                if self.after is not None:self.after(Path(directory),value,len(self.calls))
                return value
        finally:w.p=original


@contextlib.contextmanager
def fixture(*,code_role=True):
    with tempfile.TemporaryDirectory() as directory:
        parent=Path(directory).resolve();root=parent/'source';home=parent/'home';private=parent/'private'
        for path in (root,home,private):path.mkdir(mode=0o700)
        origin=home/(SECRET.decode()+'.cfg');origin.write_bytes(b'[fixture]\n token='+SECRET+b'\n')
        audit=json.loads((BASE/'bootstrap-entry-before-import-audit.json').read_bytes())
        files={name:dict(bytes=len((BASE/name).read_bytes()),sha256=h.sha((BASE/name).read_bytes())) for name in audit['files']}
        body=(BASE/'main_git_context.py').read_bytes()
        files['main_git_context.py']=dict(bytes=len(body),sha256=h.sha(body))
        code=sorted([*audit['aliases'],*(['main_git_context.py'] if code_role else [])])
        manifest=parent/'manifest.json';raw=json.dumps(dict(schema=1,entry=h.ENTRY,files=files,python_files=code),sort_keys=True).encode();manifest.write_bytes(raw)
        with h.VerifiedBundle(BASE,manifest,h.sha(raw)) as bundle:
            core=bundle.controller()
            if not code_role:
                yield SimpleNamespace(bundle=bundle,core=core)
                return
            with patch.object(os,'urandom',side_effect=AssertionError('I forbid random state at module import.')):
                g=bundle.load('verified_main_git_context','main_git_context.py')
            env=dict(HOME=str(home),RUNNER_TEMP=str(private),PATH='/fixture-only',GITHUB_ACTIONS='true',
                GITHUB_REPOSITORY='jordanhubbard/nanolang',GITHUB_RUN_ID='1',GITHUB_RUN_ATTEMPT='1',GITHUB_JOB='git_model',
                GITHUB_SHA='eacc8bb77329b488747594628046e2ada30a29f7',GITHUB_TOKEN=SECRET.decode())
            host=dict(system='Darwin',machine='arm64',kernel_release='fixture',kernel_version='fixture',macos_version='fixture')
            runner=Runner(core,raw_records(origin));runner.original=core.owned_command
            with patch.object(core.admission,'ROOT',root),patch.object(core.admission,'host_identity',lambda:dict(host)),\
                 patch.object(g,'_environment',lambda:dict(env)),patch.object(core,'owned_command',runner):
                yield SimpleNamespace(bundle=bundle,core=core,g=g,env=env,host=host,runner=runner,root=root,home=home,private=private,origin=origin,parent=parent)


def make(f):
    context=f.g.GitContext.__new__(f.g.GitContext)
    f.g.GitContext.__init__(context,f.bundle,f.core)
    return context


def assert_private(name,value):
    text=json.dumps(value,sort_keys=True).encode()
    check(name+' exports no marker',SECRET not in text)
    check(name+' exports no path prefixes',str(BASE).encode() not in text and b'/home/' not in text and b'/Users/' not in text)
    expected={'kind','fingerprint_algorithm','root_fingerprint','home_fingerprint','environment_fingerprint','job_fingerprint','host_fingerprint','git_tool_fingerprint','query_fingerprint','origin_mapping_fingerprint','option_rows','origin_files','initial_double_query_checked','configuration_keys_exported','configuration_values_exported','private_captures_exported','collector_trusted','authenticated_host_attestation','git_transitive_tools_qualified','native_controls_qualified','whole_main_approved','release_accepted'}
    check(name+' exact public keys',set(value)==expected)
    check(name+' exact origin keys',all(set(row)=={'path_fingerprint','contents_fingerprint','scopes','metadata'} and set(row['metadata'])==set(('st_dev','st_ino','st_mode','st_nlink','st_uid','st_gid','st_size','st_mtime_ns','st_ctime_ns')) for row in value['origin_files']))
    def walk(item):
        if type(item) is dict:return all(type(k) is str and walk(v) for k,v in item.items())
        if type(item) is list:return all(walk(v) for v in item)
        return type(item) in (str,int,bool) or item is None
    check(name+' only closed JSON data',walk(value))


def parser_controls(g):
    good=b'global\0file:/fixture/config\0key\0local\0file:relative\0key\nfirst\nsecond\0'
    check('valueless and multiline triples stay opaque',g._records(good)==[('global','/fixture/config'),('local','relative')])
    check('empty effective config allowed',g._records(b'')==[])
    for name,raw in [('unterminated',good[:-1]),('wrong triplets',good+b'extra\0'),('command scope',good.replace(b'global',b'command',1)),
        ('stdin origin',good.replace(b'file:/fixture/config',b'standard input:')),('empty path',b'global\0file:\0key\0'),
        ('quoted path',b'global\0file:"a"\0key\0'),('empty opaque field',b'global\0file:/x\0\0'),
        ('non UTF8',b'global\0file:/\xff\0key\0'),('newline path',b'global\0file:/a\nb\0key\0')]:
        refuse('parser '+name,lambda:g._records(raw),g.GitContextRefusal)
    unit=b'global\0file:/x\0key\0'
    check('4096 rows admitted',len(g._records(unit*4096))==4096)
    refuse('4097 rows refuse',lambda:g._records(unit*4097),g.GitContextRefusal,'too many')
    prefix=b'global\0file:/x\0key\n';exact=prefix+b'x'*(g.MAX_RAW-len(prefix)-1)+b'\0'
    check('exact8MiB parser bound',len(exact)==g.MAX_RAW and len(g._records(exact))==1)
    refuse('8MiB all NULs refuses before split',lambda:g._records(b'\0'*g.MAX_RAW),g.GitContextRefusal,'too many')
    refuse('8MiB plus1 parser refuses',lambda:g._records(exact+b'\0'),g.GitContextRefusal,'oversized')


def success_controls():
    with fixture() as f:
        check('new module absent legacy inventory','main_git_context.py' not in {p.name for p in f.core.observer_paths()})
        check('new module passes verified AST scan',f.g.__file__==str(BASE/'main_git_context.py') and h.scan_python('main_git_context.py',(BASE/'main_git_context.py').read_bytes())==[])
        check('separate enlarged graph preserves legacy pins',len(f.bundle._modules)==41 and len({r['file'] for r in f.bundle._modules})==26)
        parser_controls(f.g);context=make(f);evidence=context.evidence();assert_private('initial evidence',evidence)
        check('initial two owned queries',len(f.runner.calls)==2)
        check('private captures cleared only on normal completion',all(not p.exists() for p in f.runner.paths) and not context._pending)
        check('context has no public attribute dictionary',not hasattr(context,'__dict__'))
        check('private key not exported',context._key.hex().encode() not in json.dumps(evidence).encode())
        check('verify retains exact baseline',context.verify()==evidence)
        check('verification consumes one fresh capture',len(f.runner.calls)==3 and len(set(f.runner.paths))==3)
        check('fixed argv cwd environment timeout',all(call==('git-config',list(f.g.ARGV),f.root,f.env,60) for call in f.runner.calls))
        check('all native claims remain false',not any(evidence[k] for k in ('authenticated_host_attestation','git_transitive_tools_qualified','native_controls_qualified','whole_main_approved','release_accepted')))
        f.runner.raw=b'';empty=refuse('changed effective config cannot advance',context.verify,f.g.GitContextRefusal)
        check('ordinary wrapper contains no private fields',vars(empty)=={})
        check('traceback contains no secret',SECRET.decode() not in ''.join(traceback.format_exception(empty)))
        count=len(f.runner.calls);refuse('failed context cannot query again',context.verify,f.g.GitContextRefusal)
        refuse('failed context cannot export evidence',context.evidence,f.g.GitContextRefusal)
        check('failure latch starts no later command',len(f.runner.calls)==count)
        check('late refusal capture retained privately',f.runner.paths[-1].exists())
    with fixture(code_role=False) as f:
        refuse('data-only module cannot execute',lambda:f.bundle.load('not_code','main_git_context.py'),h.BootstrapRefusal)
    with fixture() as f:
        f.bundle.controller()
        refuse('second core instance refused',lambda:make(f),f.g.GitContextRefusal)
        check('ambiguous core starts no command',f.runner.calls==[])


def failure_controls():
    for fault in ('stderr','divergence','unknown-file','symlink-stream','replace-capture','ordinary','cancel','unclosed','env-change','origin-change'):
        with fixture() as f:
            g=f.g;context=g.GitContext.__new__(g.GitContext);specific=None
            if fault=='stderr':f.runner.raw=(raw_records(f.origin),SECRET)
            if fault=='divergence':f.runner.raw=lambda count:raw_records(f.origin,value=SECRET+str(count).encode())
            if fault=='ordinary':specific=RuntimeError(SECRET.decode());f.runner.failure=specific
            if fault=='cancel':specific=f.core.owner.ControllerInterrupted(signal.SIGTERM);f.runner.failure=specific
            if fault=='unclosed':specific=f.core.owner.UnclosedOwnership(SimpleNamespace(final_manifest={}),RuntimeError(SECRET.decode()));f.runner.failure=specific
            def after(path,result,count):
                if count!=(2 if fault=='origin-change' else 1):return
                if fault=='unknown-file':(path/'unknown').write_bytes(SECRET)
                if fault=='symlink-stream':
                    target=path/'capture/git-config.stdout';target.unlink();target.symlink_to(f.origin)
                if fault=='replace-capture':path.rename(path.with_name(path.name+'-moved'));path.mkdir(mode=0o700)
                if fault=='env-change':f.env['XDG_CONFIG_HOME']=str(f.home/'changed')
                if fault=='origin-change':f.origin.write_bytes(b'changed '+SECRET)
            f.runner.after=after
            expected=type(specific) if fault in ('cancel','unclosed') else g.GitContextRefusal
            error=refuse('initial failure '+fault,lambda:g.GitContext.__init__(context,f.bundle,f.core),expected)
            check('failed operation latches '+fault,context._failed)
            check('failure deletes no capture '+fault,all(p.exists() for p in f.runner.paths))
            if fault in ('cancel','unclosed'):check('BaseException preserved exactly '+fault,error is specific)
            else:
                check('no private attributes on refusal '+fault,vars(error)=={})
                check('rendered refusal is private '+fault,SECRET.decode() not in ''.join(traceback.format_exception(error)))
            if fault=='unclosed':check('verified fatal walker finds owner',h.fatal_match(error,f.bundle.fatal_types()) is specific)
            if fault=='ordinary':check('ordinary original held in context only',context._failure_pair==(error,specific))
            if fault=='unknown-file':check('validation precedes first unlink',(f.runner.paths[0]/'manifest.json').exists())
    for fault in ('home','root','job','git-env','parent-symlink','parent-missing','parent-mode','parent-in-root','parent-in-bundle'):
        with fixture() as f:
            if fault=='home':f.home.chmod(0o777)
            if fault=='root':f.root.chmod(0o777)
            if fault=='job':f.env['GITHUB_ACTIONS']='false'
            if fault=='git-env':f.env['GIT_DIR']='fixture'
            if fault=='parent-symlink':
                link=f.parent/'alias';link.symlink_to(f.private,target_is_directory=True);f.env['RUNNER_TEMP']=str(link)
            if fault=='parent-missing':f.env['RUNNER_TEMP']=str(f.parent/'missing')
            if fault=='parent-mode':f.private.chmod(0o777)
            if fault=='parent-in-root':f.env['RUNNER_TEMP']=str(f.root)
            if fault=='parent-in-bundle':f.env['RUNNER_TEMP']=str(BASE)
            refuse('pre-command failure '+fault,lambda:make(f),f.g.GitContextRefusal)
            check('bad preflight starts no command '+fault,f.runner.calls==[])


def origin_controls():
    for fault in ('hardlink','symlink','directory','fifo','oversize','replace','comments','mode'):
        with fixture() as f:
            if fault in ('replace','comments','mode'):
                context=make(f)
                if fault=='replace':
                    raw=f.origin.read_bytes();f.origin.unlink();f.origin.write_bytes(raw)
                else:f.origin.write_bytes(f.origin.read_bytes()+b'# a new comment\n')
                refuse('changed origin '+fault,context.verify,f.g.GitContextRefusal)
            else:
                if fault=='hardlink':os.link(f.origin,f.home/'alias')
                elif fault=='mode':f.origin.chmod(0o666)
                elif fault=='oversize':
                    with f.origin.open('wb') as stream:stream.truncate(f.g.MAX_ORIGIN+1)
                else:
                    f.origin.unlink()
                    if fault=='symlink':f.origin.symlink_to(f.home/'missing')
                    elif fault=='directory':f.origin.mkdir()
                    elif fault=='fifo':os.mkfifo(f.origin)
                refuse('unsafe origin '+fault,lambda:make(f),f.g.GitContextRefusal)
    with fixture() as f:
        f.runner.raw=b'';context=make(f);check('empty effective config has no origins',context.evidence()['origin_files']==[])
        f.origin.write_bytes(b'');check('empty-capable origin read',context._origin('global',str(f.origin),{})['metadata'][6]==0)
    with fixture() as f:
        alias=f.home/'parent-alias';alias.symlink_to(f.home,target_is_directory=True)
        f.runner.raw=raw_records(alias/f.origin.name);context=make(f)
        check('parent alias mapping is bound',context.verify()==context.evidence())


def additional_controls():
    for count in (64,65):
        with fixture() as f:
            paths=[]
            for index in range(count):
                path=f.home/('origin-'+str(index));path.write_bytes(b'');paths.append(path)
            f.runner.raw=b''.join(raw_records(path) for path in paths)
            if count==64:
                context=make(f);check('64 canonical origins admitted',len(context.evidence()['origin_files'])==64)
            else:refuse('65 canonical origins refused',lambda:make(f),f.g.GitContextRefusal)
    with fixture() as f:
        prefix=b'global\0file:'+str(f.origin).encode()+b'\0key\n'
        f.runner.raw=prefix+b'x'*(f.g.MAX_RAW-len(prefix)-1)+b'\0'
        context=make(f);check('8MiB through owned pipe capture',context.evidence()['option_rows']==1)
    with fixture() as f:
        foreign=type(f.core)(f.core.__name__)
        refuse('foreign same-name controller refused',lambda:f.g.GitContext(f.bundle,foreign),f.g.GitContextRefusal)
        check('foreign controller starts no query',not f.runner.calls)
    with fixture() as f:
        fatal=f.core.owner.UnclosedOwnership(SimpleNamespace(final_manifest={}),RuntimeError('fixture'))
        def wrapped():
            try:raise fatal
            except BaseException:raise RuntimeError(SECRET.decode()) from None
        try:wrapped()
        except RuntimeError as error:f.runner.failure=error
        context=f.g.GitContext.__new__(f.g.GitContext)
        error=refuse('suppressed context wrapper stays private',lambda:f.g.GitContext.__init__(context,f.bundle,f.core),f.g.GitContextRefusal)
        check('fatal walker crosses suppressed private contexts',h.fatal_match(error,f.bundle.fatal_types()) is fatal)
        check('suppressed wrapper exports no original fields',vars(error)=={} and SECRET.decode() not in ''.join(traceback.format_exception(error)))
    for fact in ('home-mode','root-mode','tool'):
        with fixture() as f:
            context=make(f);calls=len(f.runner.calls)
            with contextlib.ExitStack() as stack:
                if fact=='home-mode':f.home.chmod(0o777)
                if fact=='root-mode':f.root.chmod(0o777)
                if fact=='tool':stack.enter_context(patch.object(f.core.product,'tool_snapshot',lambda path:{'changed':True}))
                refuse('changed facts '+fact,context.verify,f.g.GitContextRefusal)
            check('changed facts refuse before query '+fact,len(f.runner.calls)==calls)
    with fixture() as f:
        context=f.g.GitContext.__new__(f.g.GitContext);actual=f.g.os.unlink
        def unlink(name,*args,**kwargs):
            if name=='git-config.stderr':raise OSError(SECRET.decode())
            return actual(name,*args,**kwargs)
        with patch.object(f.g.os,'unlink',unlink):
            error=refuse('partial deletion refuses',lambda:f.g.GitContext.__init__(context,f.bundle,f.core),f.g.GitContextRefusal)
        check('partial deletion latches and retains pending',context._failed and len(context._pending)==2)
        check('partial deletion hides original',vars(error)=={} and SECRET.decode() not in ''.join(traceback.format_exception(error)))
    with fixture() as f:
        actual=os.close
        fatal=f.core.owner.UnclosedOwnership(SimpleNamespace(final_manifest={}),RuntimeError('fixture'))
        f.runner.failure=fatal
        def close(fd):
            actual(fd)
            if h.sys.exception() is fatal:raise OSError(SECRET.decode())
        with patch.object(f.core.files.os,'close',close):
            context=f.g.GitContext.__new__(f.g.GitContext)
            error=refuse('fatal survives descriptor close failure',lambda:f.g.GitContext.__init__(context,f.bundle,f.core),type(fatal))
        check('fatal identity survives descriptor close failure',error is fatal and h.fatal_match(error,f.bundle.fatal_types()) is fatal)



def advisory_controls():
    for phase in ('initialize','verify'):
        with fixture() as f:
            context=make(f) if phase=='verify' else f.g.GitContext.__new__(f.g.GitContext)
            original=f.g.GitContext._fresh_origins
            def fresh(context,observation):
                f.origin.write_bytes(f.origin.read_bytes()+b'# after census\n')
                return original(context,observation)
            with patch.object(f.g.GitContext,'_fresh_origins',fresh):
                action=context.verify if phase=='verify' else lambda:f.g.GitContext.__init__(context,f.bundle,f.core)
                refuse('isolated fresh census '+phase,action,f.g.GitContextRefusal)
            check('fresh census causal reason '+phase,'changed Git origin census after observation' in str(context._failure_pair[1]))
            check('fresh census refuses after queries '+phase,len(f.runner.calls)==(3 if phase=='verify' else 2))
            check('fresh census retains current capture '+phase,f.runner.paths[-1].exists())
    with fixture() as f:
        context=make(f);cache={};context._origin('global',str(f.origin),cache)
        alias=f.home/'parent-alias';alias.symlink_to(f.home,target_is_directory=True)
        f.origin.chmod(0o600)
        refuse('alias metadata mismatch isolated',lambda:context._origin('global',str(alias/f.origin.name),cache),f.g.GitContextRefusal,'changed Git aliases during census')
    with fixture() as f:
        context=make(f);actual=os.fstat;target=f.origin.stat();foreign=os.geteuid()+1
        def status(fd):
            value=actual(fd)
            if (value.st_dev,value.st_ino)!=(target.st_dev,target.st_ino):return value
            fields={key:getattr(value,key) for key in f.g.META_KEYS};fields['st_uid']=foreign
            return SimpleNamespace(**fields)
        with patch.object(f.g.os,'fstat',status):
            refuse('foreign origin UID exact inode',lambda:context._origin('global',str(f.origin),{}),f.g.GitContextRefusal,'unsafe Git configuration file custody')
    with fixture() as f:
        actual=os.stat;target=f.private.stat();foreign=os.geteuid()+1
        def status(path,*args,**kwargs):
            value=actual(path,*args,**kwargs)
            if (value.st_dev,value.st_ino)!=(target.st_dev,target.st_ino):return value
            fields={key:getattr(value,key) for key in f.g.META_KEYS};fields['st_uid']=foreign
            return SimpleNamespace(**fields)
        with patch.object(f.g.os,'stat',status):
            refuse('foreign private parent UID exact inode',lambda:make(f),f.g.GitContextRefusal)
        check('foreign private parent starts no command',not f.runner.calls)


def main():
    if os.environ.get('PYTHONOPTIMIZE'):raise RuntimeError('I require explicit test flags.')
    if h.sys.flags.optimize:
        refuse('optimized bootstrap prevents context',lambda:h.runtime(),h.BootstrapRefusal)
        mode='optimized-admission-refusal-only'
    else:
        success_controls();failure_controls();origin_controls();additional_controls();advisory_controls();mode='isolated-source-data-with-real-pipes-and-modeled-commands'
    print(json.dumps(dict(kind='main_git_context_source_data_controls',mode=mode,count=len(results),controls=results,
        host_job_environment_and_commands_modeled=True,real_pipe_IO=True,actual_Git_command=False,
        native_product_or_helper=False,whole_main_approved=False,release_accepted=False),indent=2))


if __name__=='__main__':main()
