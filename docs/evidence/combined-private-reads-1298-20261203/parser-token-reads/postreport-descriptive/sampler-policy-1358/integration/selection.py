"""I select one externally trusted publication epoch and probe snapshot startup.

I expose no native run. My Python/stdlib/module are trusted before execution.
My -c prefix does not qualify file-script startup or its importer-cache branch.
"""
import argparse,copy,dataclasses,hashlib,json,os,re,secrets,selectors,stat,subprocess,sys,time,types
from pathlib import Path
BASE='docs/evidence/combined-private-reads-1298-20261203/parser-token-reads/postreport-descriptive/'
LOCATION=BASE+'sampler-policy-1358/integration/selection.py'
CONTRACT=BASE+'sampler-policy-1358/integration/launch-contract.json'
MAX_FILE=1024**2
MAX_REPORT=16*1024**2
MAX_TOTAL=16*1024**2
MAX_PROGRAM=65536
MAX_PIPE=8192
PROBE_SECONDS=10
CLEANUP_SECONDS=2
OPTIONS=('--manifest','--manifest-sha256','--bootstrap-sha256','--entry-sha256','--provider-archive','--provider-metadata','--provider-job')
DESCRIPTION='I admit one fixed observer run pending trusted outer exit and readback.'
ENV={'PATH':'/usr/bin:/bin','LANG':'C.UTF-8','LC_ALL':'C.UTF-8','COLUMNS':'80','LINES':'24'}
COOKIE=object()
# I insert independently reviewed metadata literals here before COMPLETE review.
CONTRACT_SHA='0f39ee9c2a462c51e158b0b91cfc8244f7484f0dad7086a729f1e223a42d8cc5'
INVENTORY_SHA='a6158cd1df6bbdb8672c569cde36c5e4a05413c70e47504e7437422ba2c75f0a'
INTERPRETERS={'3.12.3': {'executable': '/usr/bin/python3.12', 'executable_sha256': 'c86f21d0da9290ece2d7d49a3f7ed52aed59cb029abdf0ea25c79634f6cbe960', 'sys_version': '3.12.3 (main, Aug 31 2026, 10:18:26) [GCC 13.3.0]'}, '3.15.2': {'executable': '/home/linuxbrew/.linuxbrew/Cellar/python@3.15/3.15.2/bin/python3.15', 'executable_sha256': 'c3c275111ff82b7513b8cd7fc113516ed60995a5d5dd85d8efef3eab86e31045', 'sys_version': '3.15.2 (main, Oct 25 2026, 16:57:51) [GCC 13.3.0]'}}
class SelectionRefusal(RuntimeError):pass
class _Invalid(Exception):
    def __init__(self,reason):self.reason=reason;super().__init__(reason)
def _need(ok,reason):
    if not ok:raise _Invalid(reason)
def _sha(raw):return hashlib.sha256(raw).hexdigest()
def _encode(value):return (json.dumps(value,indent=2,sort_keys=True)+'\n').encode()
def _refuse():
    try:raise SelectionRefusal('I refuse my trusted publication launch selection.') from None
    except SelectionRefusal as error:
        error.__cause__=None;error.__context__=None;error.__suppress_context__=True;raise

def _root():
    path=Path(__file__);_need(path.is_absolute() and path==path.resolve(strict=True),'selector_location')
    root=path.parents[7];_need(path==root/LOCATION,'selector_location');return root

def _path(root,relative):
    _need(type(relative) is str and 0<len(relative)<=4096 and all(re.fullmatch('[A-Za-z0-9_.-]{1,200}',p) and p not in ('.','..') for p in relative.split('/')),'selected_path')
    path=root/relative;_need(path==path.resolve(strict=True),'selected_path');return path

def _mark(status):
    values=tuple(getattr(status,n) for n in ('st_dev','st_ino','st_mode','st_uid','st_gid','st_nlink','st_size','st_mtime_ns','st_ctime_ns'))
    _need(all(type(v) is int for v in values),'selected_identity');return values

@dataclasses.dataclass(frozen=True,slots=True)
class Snapshot:
    path:str
    raw:bytes
    identity:tuple

def _snapshot(path,limit,*,allow_root=False):
    _need(type(limit) is int and 0<limit<=MAX_REPORT,'selected_limit');fd=None;primary=None
    try:
        fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK|os.O_CLOEXEC)
        status=os.fstat(fd);before=_mark(status)
        _need(stat.S_ISREG(status.st_mode) and status.st_uid in ((0,os.geteuid()) if allow_root else (os.geteuid(),)) and not status.st_mode&0o022 and status.st_nlink==1 and 0<=status.st_size<=limit,'selected_file')
        pieces=[];size=0
        while True:
            raw=os.read(fd,min(65536,limit+1-size))
            if not raw:break
            pieces.append(raw);size+=len(raw);_need(size<=limit,'selected_limit')
        raw=b''.join(pieces)
        _need(size==status.st_size and _mark(os.fstat(fd))==before and _mark(os.lstat(path))==before and path==path.resolve(strict=True),'selected_identity')
        return Snapshot(str(path),raw,before)
    except BaseException as error:primary=error;raise
    finally:
        if fd is not None:
            owned=fd;fd=None
            try:os.close(owned)
            except BaseException:
                if primary is None:raise
                try:primary.add_note('I also fail to close my selected source descriptor.')
                except BaseException:pass

def _inventory(contract,adoption,contract_raw):
    rows=[]
    def add(role,ref):
        _need(type(ref) is dict and set(ref)=={'path','bytes','sha256'} and type(ref['bytes']) is int and ref['bytes']>=0 and type(ref['sha256']) is str and re.fullmatch('[0-9a-f]{64}',ref['sha256']),'selected_reference')
        rows.append(dict(role=role,**ref,limit=MAX_REPORT if role=='reference:call-census.json' else MAX_FILE))
    add('contract',dict(path=CONTRACT,bytes=len(contract_raw),sha256=CONTRACT_SHA));add('adoption',contract['adoption']);add('reader-entry',contract['reader_entry'])
    _need(len(adoption['producer'])==97 and len(adoption['readers'])==20 and len(adoption['code_roles'])==32 and len(set(adoption['code_roles']))==32 and set(adoption['code_roles'])<=set(adoption['producer']),'selected_sets')
    _need(set(adoption['references'])=={'call-census.json','candidate-manifest.json','epoch-build-pins.json','execution-domain-pins.json','policy.json','static-inventory.json'},'selected_sets')
    for name,ref in adoption['producer'].items():add('producer:'+('code' if name in adoption['code_roles'] else 'data'),ref)
    for name,ref in adoption['readers'].items():add('reader',ref)
    add('reader-loader',adoption['loader'])
    for name,ref in adoption['references'].items():add('reference:'+name,ref)
    rows.sort(key=lambda row:row['path'])
    _need(len(rows)==len({r['path'] for r in rows})==len({(r['role'],r['path']) for r in rows})==127,'selected_sets')
    _need(sum(r['bytes'] for r in rows)==11488520<=MAX_TOTAL and all(r['bytes']<=r['limit'] for r in rows),'selected_total')
    _need(_sha(_encode(rows))==INVENTORY_SHA,'selected_inventory');return rows

class Selection:
    __slots__=('_cookie','_snapshots','_used','_summary','_last')
    def __init__(self,cookie,snapshots,summary):
        _need(cookie is COOKIE,'selection_owner');self._cookie=cookie;self._snapshots=snapshots;self._used=False;self._summary=summary;self._last=None
    @property
    def summary(self):return copy.deepcopy(self._summary)
    @property
    def evidence(self):return copy.deepcopy(self._last)

def _select():
    root=_root();cache={}
    def get(relative,limit):
        if relative not in cache:cache[relative]=_snapshot(_path(root,relative),limit)
        return cache[relative]
    raw=get(CONTRACT,MAX_FILE).raw;_need(_sha(raw)==CONTRACT_SHA,'contract_pin');contract=json.loads(raw)
    _need(contract['kind']=='trusted_publication_launch_selection_v1' and all(contract[n] is False for n in ('native_run_authorized','artifact_code_execution_authorized','independent_full_reader_accepted')),'contract_authority')
    adoption_raw=get(contract['adoption']['path'],MAX_FILE).raw
    _need(len(adoption_raw)==contract['adoption']['bytes'] and _sha(adoption_raw)==contract['adoption']['sha256'],'adoption_pin');adoption=json.loads(adoption_raw)
    rows=_inventory(contract,adoption,raw)
    for row in rows:
        snapshot=get(row['path'],row['limit']);_need(len(snapshot.raw)==row['bytes'] and _sha(snapshot.raw)==row['sha256'],'snapshot_pin')
    manifest=json.loads(cache[contract['manifest']['path']].raw)
    _need(contract['entry']==adoption['producer']['observer_entry.py'] and contract['bootstrap']==adoption['producer']['observer_bootstrap.py'] and contract['manifest']==adoption['references']['candidate-manifest.json'] and contract['policy']==adoption['references']['policy.json'],'selected_binding')
    _need(set(manifest['files'])==set(adoption['producer']) and manifest['python_files']==adoption['code_roles'] and all(manifest['files'][n]==dict(bytes=r['bytes'],sha256=r['sha256']) for n,r in adoption['producer'].items()),'manifest_binding')
    summary=dict(contract_sha256=CONTRACT_SHA,adoption_sha256=contract['adoption']['sha256'],reader_entry_sha256=contract['reader_entry']['sha256'],entry_sha256=contract['entry']['sha256'],bootstrap_sha256=contract['bootstrap']['sha256'],manifest_sha256=contract['manifest']['sha256'],policy_sha256=contract['policy']['sha256'],entry_path=str(root/contract['entry']['path']),selected_files=127,selected_bytes=sum(len(s.raw) for s in cache.values()),producer_files=97,code_roles=32,reader_files=20,selected_source_reader_pair_checked=True,entry_snapshot_prefix_only=True,file_script_importer_cache_branch_checked=False,native_run_authorized=False,independent_full_reader_checked=False,source_host_authenticated=False,whole_main_approved=False,release_accepted=False)
    _need(summary['selected_bytes']==11488520 and len(cache)==127,'selected_total')
    return Selection(COOKIE,tuple(cache[r['path']] for r in rows),summary)

def select():
    value=None;ok=False
    try:value=_select();ok=True
    except Exception:pass
    if not ok:_refuse()
    return value

def _recheck(selection):
    for old in selection._snapshots:
        current=_snapshot(Path(old.path),MAX_REPORT if old.path.endswith('/sampler-policy-1358/integration/call-census.json') else MAX_FILE)
        _need(current.raw==old.raw and current.identity==old.identity,'selected_continuity')

def _interpreter():
    matches=[(key,row) for key,row in INTERPRETERS.items() if row['executable']==sys.executable and row['sys_version']==sys.version]
    _need(len(matches)==1,'interpreter');version,row=matches[0]
    _need(_sha(_snapshot(Path(row['executable']),MAX_REPORT,allow_root=True).raw)==row['executable_sha256'],'interpreter')
    f=sys.flags;_need(f.isolated==f.no_site==f.dont_write_bytecode==f.ignore_environment==1 and f.safe_path and f.optimize in (0,1),'interpreter_flags');return version,row

def _expected_help():
    kwargs=dict(prog='observer_entry.py',add_help=False,allow_abbrev=False,description=DESCRIPTION,formatter_class=lambda prog:argparse.HelpFormatter(prog,width=78))
    if sys.version_info>=(3,14):kwargs['color']=False
    parser=argparse.ArgumentParser(**kwargs)
    for option in OPTIONS:parser.add_argument(option,required=True)
    return parser.format_help().encode('utf-8')

def _program(snapshot,nonce,action):
    arguments=['--help'] if action=='help' else ['--invalid-launcher-probe']
    prefix="import sys as _nl_sys\n__file__="+repr(snapshot.path)+"\n_nl_sys.argv=[__file__]+"+repr(arguments)+"\n_nl_nonce="+repr(nonce)+"\n"
    prefix+="_nl_fields=['NL-ENTRY-START',_nl_nonce,_nl_sys.executable,_nl_sys.version]+[str(getattr(_nl_sys.flags,n)) for n in ('isolated','no_site','dont_write_bytecode','safe_path','ignore_environment','optimize')]+[str(len(_nl_sys.path)),str(len(_nl_sys.meta_path)),str(len(_nl_sys.path_hooks)),','.join(p.encode('utf-8').hex() for p in _nl_sys.path)]\n"
    prefix+="_nl_sys.stdout.buffer.write(('\\t'.join(_nl_fields)+'\\n').encode('utf-8'));_nl_sys.stdout.buffer.flush()\ntry:\n exec(compile("+repr(snapshot.raw)+",__file__,'exec',dont_inherit=True,optimize=_nl_sys.flags.optimize),globals(),globals())\nexcept SystemExit:\n _nl_sys.stdout.flush()\n _nl_states=[str(globals().get('_STARTUP_OK','missing')),str(globals().get('_ATTEMPTED','missing')),'missing' if '_PREIMPORT_BASELINE' not in globals() else str(globals()['_PREIMPORT_BASELINE'] is not None)]\n _nl_sys.stdout.buffer.write(('\\nNL-ENTRY-END\\t'+_nl_nonce+'\\t'+'\\t'.join(_nl_states)+'\\n').encode('ascii'));_nl_sys.stdout.buffer.flush()\n raise\n"
    _need(len(prefix.encode('utf-8'))<=MAX_PROGRAM,'program_size');return prefix

def _collect(argv,record):
    process=None;selector=None;primary=None;buffers={'stdout':bytearray(),'stderr':bytearray()};pipes=[];started=time.monotonic();deadline=started+PROBE_SECONDS
    record.update(argv=argv,cwd='/',environment=dict(ENV),timeout_seconds=PROBE_SECONDS,timed_out=False,killed=False,reaped=False,pipe_closed=[],entry_snapshot_prefix_only=True,file_script_importer_cache_branch_checked=False,native_execution=False)
    try:
        process=subprocess.Popen(argv,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,cwd='/',env=dict(ENV),close_fds=True,start_new_session=False)
        record['pid']=process.pid;pipes=[('stdout',process.stdout),('stderr',process.stderr)];selector=selectors.DefaultSelector()
        for name,pipe in pipes:
            os.set_blocking(pipe.fileno(),False);selector.register(pipe,selectors.EVENT_READ,name)
        while selector.get_map():
            left=deadline-time.monotonic()
            if left<=0:record['timed_out']=True;raise _Invalid('probe_timeout')
            for key,mask in selector.select(min(left,0.02)):
                try:chunk=os.read(key.fileobj.fileno(),min(4096,MAX_PIPE+1-len(buffers[key.data])))
                except BlockingIOError:continue
                if not chunk:selector.unregister(key.fileobj)
                else:
                    buffers[key.data].extend(chunk);_need(len(buffers[key.data])<=MAX_PIPE,'probe_cap')
        left=deadline-time.monotonic()
        if left<=0:record['timed_out']=True;raise _Invalid('probe_timeout')
        try:record['returncode']=process.wait(timeout=left);record['reaped']=True
        except subprocess.TimeoutExpired:record['timed_out']=True;raise _Invalid('probe_timeout')
        if time.monotonic()>deadline:record['timed_out']=True;raise _Invalid('probe_timeout')
        return bytes(buffers['stdout']),bytes(buffers['stderr']),record['returncode']
    except BaseException as error:primary=error;raise
    finally:
        cleanup=None
        if selector is not None:
            try:selector.close()
            except BaseException as error:cleanup=error
        for name,pipe in pipes:
            try:pipe.close();record['pipe_closed'].append(name)
            except BaseException as error:
                if cleanup is None:cleanup=error
        if process is not None and not record['reaped']:
            try:
                if process.poll() is None:process.kill();record['killed']=True
                record['returncode']=process.wait(timeout=CLEANUP_SECONDS);record['reaped']=True
            except BaseException as error:
                if cleanup is None:cleanup=error
        record.update(seconds=time.monotonic()-started,stdout_hex=bytes(buffers['stdout']).hex(),stderr_hex=bytes(buffers['stderr']).hex(),stdout_sha256=_sha(bytes(buffers['stdout'])),stderr_sha256=_sha(bytes(buffers['stderr'])),cleanup_failed=cleanup is not None)
        if cleanup is not None:
            if primary is None:raise cleanup
            try:primary.add_note('I also fail to clean my owned startup probe.')
            except BaseException:pass

def _frames(stdout,stderr,code,nonce,version,interpreter,action,expected_help):
    _need(type(stdout) is bytes and type(stderr) is bytes and len(stdout)<=MAX_PIPE and len(stderr)<=MAX_PIPE,'probe_bytes')
    _need(type(nonce) is str and re.fullmatch('[0-9a-f]{32}',nonce),'probe_nonce')
    start=b'NL-ENTRY-START\t';end=b'\nNL-ENTRY-END\t'
    _need(stdout.startswith(start) and stdout.count(start)==1 and stdout.count(end)==1 and stdout.endswith(b'\n'),'probe_frames')
    first,rest=stdout.split(b'\n',1);body,last=rest.rsplit(end,1);fields=first.decode('utf-8').split('\t');terminal=last[:-1].decode('ascii').split('\t')
    _need(len(fields)==14 and fields[1]==nonce and len(terminal)==4 and terminal[0]==nonce,'probe_frames')
    optimized=bool(sys.flags.optimize);wanted=[interpreter['executable'],interpreter['sys_version'],'1','1','1','True','1',str(int(optimized)),'3','3','2']
    _need(fields[2:13]==wanted,'probe_runtime')
    paths=[bytes.fromhex(p).decode('utf-8') for p in fields[13].split(',')];_need(paths==sys.path,'probe_runtime')
    states=['False','missing','missing'] if optimized else ['True','False','True'];_need(terminal[1:]==states,'probe_entry_state')
    expected_code=70 if optimized else (0 if action=='help' else 2)
    _need(type(code) is int and code==expected_code,'probe_outcome')
    _need(body==(b'' if optimized or action=='invalid_arguments' else expected_help),'probe_stdout')
    _need(stderr==(b'I refuse my entry arguments.\n' if not optimized and action=='invalid_arguments' else b''),'probe_stderr')
    return dict(version=version,optimized=optimized,actual_executable=fields[2],actual_version=fields[3],actual_sys_path=paths,actual_meta_path_length=3,actual_path_hooks_length=2,startup_ok=states[0],attempted=states[1],preimport_baseline=states[2],entry_stdout_sha256=_sha(body),entry_stdout_bytes=len(body),entry_stderr_sha256=_sha(stderr),entry_stderr_bytes=len(stderr),actual_entry_preimport_checked=not optimized,actual_help_checked=not optimized and action=='help',actual_parse_refusal_checked=not optimized and action=='invalid_arguments',actual_optimized_startup_refusal_checked=optimized)

def _probe(selection,action):
    _need(type(selection) is Selection and getattr(selection,'_cookie',None) is COOKIE and selection._used is False,'selection_owner');selection._used=True
    selection._last=dict(complete=False,action=action,selection=selection.summary)
    record=selection._last
    _need(type(action) is str and action in ('help','invalid_arguments'),'probe_action')
    version,interpreter=_interpreter();_recheck(selection)
    entry=next(s for s in selection._snapshots if s.path==selection._summary['entry_path']);nonce=secrets.token_hex(16);expected=_expected_help();program=_program(entry,nonce,action)
    record.update(nonce=nonce,program_sha256=_sha(program.encode('utf-8')),program_bytes=len(program.encode('utf-8')),expected_help_sha256=_sha(expected),expected_help_bytes=len(expected))
    argv=[interpreter['executable'],'-I','-S','-B','-P']+(['-O'] if sys.flags.optimize else [])+['-c',program]
    stdout,stderr,code=_collect(argv,record);parsed=_frames(stdout,stderr,code,nonce,version,interpreter,action,expected)
    _recheck(selection);_need(_sha(_snapshot(Path(interpreter['executable']),MAX_REPORT,allow_root=True).raw)==interpreter['executable_sha256'],'interpreter')
    record.update(parsed,complete=True,source_host_authenticated=False,caller_outcome_authenticated=False,independent_full_reader_checked=False,whole_main_approved=False,release_accepted=False)
    return copy.deepcopy(record)

def probe(selection,action):
    result=None;ok=False;previous=getattr(selection,'_last',None) if type(selection) is Selection else None
    try:result=_probe(selection,action);ok=True
    except BaseException as error:
        # I preserve private failure evidence only for THIS newly consumed attempt.
        try:
            if type(selection) is Selection and selection._last is not previous:
                selection._last['failure_kind']=type(error).__name__
                if type(error) is _Invalid:selection._last['failure_reason']=error.reason
        except BaseException:pass
        if not isinstance(error,Exception):raise
    if not ok:_refuse()
    return result

class BoundReader:
    __slots__=('_cookie','_entry','_adoption','_loader','_sources','_summary')
    def __init__(self,cookie,entry,adoption,loader,sources,summary):
        _need(cookie is COOKIE,'reader_owner');self._cookie=cookie;self._entry=entry;self._adoption=adoption;self._loader=loader;self._sources=dict(sources);self._summary=copy.deepcopy(summary)
    @property
    def summary(self):return copy.deepcopy(self._summary)
    def verify_control(self,**payload):
        _need(self._cookie is COOKIE,'reader_owner');return self._entry.verify_control(self._adoption,self._loader,dict(self._sources),**payload)
    def verify_policy_document(self,**payload):
        _need(self._cookie is COOKIE,'reader_owner');return self._entry.verify_policy_document(self._adoption,self._loader,dict(self._sources),**payload)
    def verify_raw_control(self,**payload):
        _need(self._cookie is COOKIE,'reader_owner');return self._entry.verify_raw_control(self._adoption,self._loader,dict(self._sources),**payload)

def reader(selection):
    _need(type(selection) is Selection and selection._cookie is COOKIE and selection._used is False,'selection_owner')
    _recheck(selection);snapshots={str(Path(s.path).relative_to(_root())):s.raw for s in selection._snapshots}
    contract=json.loads(snapshots[CONTRACT]);adoption_raw=snapshots[contract['adoption']['path']];adoption=json.loads(adoption_raw)
    raw=snapshots[contract['reader_entry']['path']];entry=types.ModuleType('_trusted_current_clock_reader');entry.__file__=str(_root()/contract['reader_entry']['path'])
    exec(compile(raw,entry.__file__,'exec',dont_inherit=True,optimize=sys.flags.optimize),entry.__dict__)
    return BoundReader(COOKIE,entry,adoption_raw,snapshots[adoption['loader']['path']],{n:snapshots[r['path']] for n,r in adoption['readers'].items()},selection.summary)
