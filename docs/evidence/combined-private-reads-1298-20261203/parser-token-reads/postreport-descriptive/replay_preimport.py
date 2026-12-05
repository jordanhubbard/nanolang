"""I supervise one reviewed fake-state batch and four disclosed tooling scripts."""
import ast,datetime,hashlib,json,os,signal,subprocess,sys,tempfile,time
from pathlib import Path
B=Path(__file__).resolve().parent;R=Path.cwd();OUT=B/'preimport-runs'
MODES=[('315','/home/linuxbrew/.linuxbrew/bin/python3.15',[]),('315-O','/home/linuxbrew/.linuxbrew/bin/python3.15',['-O']),('312','/usr/bin/python3.12',[]),('312-O','/usr/bin/python3.12',['-O'])]
def require(value,message):
    if not value:raise RuntimeError(message)
def sha(raw):return hashlib.sha256(raw).hexdigest()
def write(path,value):path.write_text(json.dumps(value,indent=2,sort_keys=True)+'\n')
def hashes(names):return {name:sha((R/name).read_bytes()) for name in names}
def run(argv,label,expected,timeout):
    start=time.monotonic();timed_out=False
    with (OUT/(label+'.stdout.txt')).open('wb') as out,(OUT/(label+'.stderr.txt')).open('wb') as err:
        child=subprocess.Popen(argv,stdout=out,stderr=err,start_new_session=True)
        try:code=child.wait(timeout=timeout)
        except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);code=child.wait();timed_out=True
    row=dict(label=label,argv=argv,pid=child.pid,seconds=time.monotonic()-start,exit_code=code,expected_exit=expected,timeout_seconds=timeout,timed_out=timed_out,retry=False)
    for stream in ('stdout','stderr'):
        raw=(OUT/(label+'.'+stream+'.txt')).read_bytes();row[stream+'_sha256']=sha(raw);row[stream+'_bytes']=len(raw)
    write(OUT/(label+'.status.json'),row)
    require(code==expected and not timed_out and row['stderr_bytes']==0,'I refuse my '+label+' child outcome.')
    return row

def main():
    names=json.loads((B/'preimport-refusal-implementation-inputs.json').read_bytes())
    invocation=json.loads((B/'preimport-refusal-implementation-invocation.json').read_bytes());review_raw=(B/'preimport-refusal-implementation-review.json').read_bytes();review=json.loads(review_raw)['structured_output'];started=json.loads((B/'preimport-refusal-implementation-started.json').read_bytes())
    require(review['verdict']=='approve' and 'preimport trust-ordering amendment' in review['scope'],'I lack actual complete implementation approval.')
    before=hashes(names)
    require(invocation['exit_code']==0 and invocation['timed_out'] is False and invocation['sources_unchanged'] is True and invocation['source_before_sha256']==invocation['source_after_sha256']==before,'I refuse changed implementation review inputs.')
    prompt_name=str((B/'preimport-refusal-implementation-prompt.txt').relative_to(R))
    require(invocation['kind']=='preimport-refusal-implementation' and invocation['prompt_sha256']==before[prompt_name]==started['prompt_sha256'],'I refuse an unbound review kind/prompt.')
    require(invocation['tools']==['Read','Glob','Grep'] and invocation['mcp_servers']==[] and invocation['nested_agents_allowed'] is False and invocation['source_edits_allowed'] is False and invocation['restricted'] is True,'I refuse unscoped review tools.')
    require(started['source_before_sha256']==invocation['source_before_sha256'],'I refuse an unsealed review start.')
    require(not any(row['severity'].lower() in ('blocker','high','medium') for row in review['findings']),'I refuse unresolved review findings.')
    volume=Path.home()/'.local/share/fleet-migration/puck-volume';require(os.path.ismount(volume),'I require my mounted fleet volume.')
    OUT.mkdir();status=dict(kind='reviewed_source_models_and_disclosed_local_tooling_only',started=datetime.datetime.now(datetime.timezone.utc).isoformat(),input_hashes=before,review_sha256=sha(review_raw),review_started_sha256=sha((B/'preimport-refusal-implementation-started.json').read_bytes()),model_rows=[],tooling_rows=[],retry=False,complete=False,native_accepted=False,whole_main_approved=False)
    write(OUT/'status.json',status)
    try:
        common=None
        for label,python,extra in MODES:
            row=run([python,'-I','-S','-B','-P',*extra,str(B/'check_preimport.py')],label,0,180)
            data=json.loads((OUT/(label+'.stdout.txt')).read_bytes())
            require(data['selected_source_optimize']==0 and data['outer_optimize']==bool(extra) and data['target_imported'] is False and data['native_execution'] is False,'I refuse altered model scope.')
            normalized={k:v for k,v in data.items() if k not in ('version','outer_optimize')}
            if common is None:common=normalized
            else:require(normalized==common,'I refuse divergent common model observations.')
            status['model_rows'].append(row);write(OUT/'status.json',status)
        tree=ast.parse((B/'observer_entry.py').read_bytes())
        nodes=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and (n.name.startswith('_preimport') or n.name in ('require','EntryRefusal','_stdlib'))]
        header='''import sys
_PRELOADED_POSIX=sys.modules['posix'];_PRELOADED_THREAD=sys.modules['_thread']
import posix
import _thread
_PREIMPORT_BASELINE=None
'''
        source=header+'\n\n'.join(ast.get_source_segment((B/'observer_entry.py').read_text(),n) for n in nodes)+'''
_before=tuple(sys.modules)
try:
    _stdlib()
except EntryRefusal:
    if sys.flags.optimize==1 and tuple(sys.modules)==_before:
        posix.write(1,b'refused-before-stdlib:70\\n')
        raise SystemExit(70)
    raise
_preimport()
posix.write(1,b'qualified-entry-stdlib-window\\n'+repr(tuple(sys.path_importer_cache)).encode('utf-8')+b'\\n')
'''
        # This is the exact future real-driver body; it is preserved before launch.
        (OUT/'tooling-driver.py.txt').write_text(source)
        status['tooling_driver_sha256']=sha(source.encode());write(OUT/'status.json',status)
        with tempfile.TemporaryDirectory(prefix='nanolang-preimport-reviewed-tooling-',dir=volume) as directory:
            driver=Path(directory)/'guard_probe.py';driver.write_text(source);driver.chmod(0o600)
            for label,python,extra in MODES:
                optimized=bool(extra);row=run([python,'-I','-S','-B','-P',*extra,str(driver)],'tooling-'+label,70 if optimized else 0,30)
                expected=b'refused-before-stdlib:70\n' if optimized else b'qualified-entry-stdlib-window\n'
                raw=(OUT/('tooling-'+label+'.stdout.txt')).read_bytes()
                if optimized:require(raw==expected,'I refuse my optimized tooling result text.')
                else:
                    lines=raw.decode('utf-8').splitlines();require(len(lines)==2 and lines[0]+'\n'==expected.decode(),'I refuse my tooling result text.')
                    keys=ast.literal_eval(lines[1]);require(type(keys) is tuple and all(type(k) is str for k in keys),'I refuse my post-import cache key report.')
                    row['postimport_cache_keys']=list(keys)
                status['tooling_rows'].append(row);write(OUT/'status.json',status)
        status['owned_tooling_directory_removed']=True
        require(hashes(names)==before,'I refuse changed source during my batch.')
        status.update(complete=True,checks_per_mode=common['checks'],cases_per_mode=common['cases'],inputs_unchanged=True)
    except BaseException as error:
        status.update(failure_type=type(error).__name__,complete=False)
        write(OUT/'status.json',status);raise
    write(OUT/'status.json',status)
    print(json.dumps(dict(complete=True,models=len(status['model_rows']),tooling=len(status['tooling_rows']),checks_per_mode=status['checks_per_mode'],cases_per_mode=status['cases_per_mode'],source_unchanged=True,target_module_imported=False,native_accepted=False),sort_keys=True))
if __name__=='__main__':main()
