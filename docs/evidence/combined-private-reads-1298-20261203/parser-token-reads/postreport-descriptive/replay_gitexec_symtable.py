"""I run one approved four-mode source/JSON model batch and preserve all failures."""
import datetime,hashlib,json,os,signal,subprocess,sys,time
from pathlib import Path
B=Path(__file__).resolve().parent;R=Path.cwd();OUT=B/'gitexec-symtable-runs';KIND='gitexec-symtable-implementation'
MODES=[('315','/home/linuxbrew/.linuxbrew/bin/python3.15',[]),('315-O','/home/linuxbrew/.linuxbrew/bin/python3.15',['-O']),('312','/usr/bin/python3.12',[]),('312-O','/usr/bin/python3.12',['-O'])]
def require(value,message):
    if not value:raise RuntimeError('I refuse '+message+'.')
def sha(raw):return hashlib.sha256(raw).hexdigest()
def write(path,value):path.write_text(json.dumps(value,indent=2,sort_keys=True)+'\n')
def main():
    names=json.loads((B/(KIND+'-inputs.json')).read_bytes())
    def pins():return {name:sha((R/name).read_bytes()) for name in names}
    before=pins();inv=json.loads((B/(KIND+'-invocation.json')).read_bytes());started=json.loads((B/(KIND+'-started.json')).read_bytes());review_raw=(B/(KIND+'-review.json')).read_bytes();review=json.loads(review_raw)['structured_output']
    require(review['verdict']=='approve' and 'Git execution declaration' in review['scope'],'missing scoped complete implementation approval')
    require(not any(r['severity'].lower() in ('blocker','high','medium') for r in review['findings']),'unresolved implementation findings')
    require(inv['kind']==KIND and inv['exit_code']==0 and inv['timed_out'] is False and inv['sources_unchanged'] is True and inv['source_before_sha256']==inv['source_after_sha256']==started['source_before_sha256']==before,'changed actual complete review inputs')
    prompt=str((B/(KIND+'-prompt.txt')).relative_to(R))
    require(inv['prompt_sha256']==started['prompt_sha256']==before[prompt] and inv['tools']==['Read','Glob','Grep'] and inv['mcp_servers']==[] and inv['nested_agents_allowed'] is False and inv['source_edits_allowed'] is False and inv['restricted'] is True,'unbound prompt or review restrictions')
    OUT.mkdir();status=dict(kind='reviewed_declared_Git_source_and_fake_JSON_only',started=datetime.datetime.now(datetime.timezone.utc).isoformat(),input_hashes=before,review_sha256=sha(review_raw),rows=[],complete=False,retry=False,native_accepted=False,whole_main_approved=False,release_accepted=False)
    write(OUT/'status.json',status);common=None
    try:
        for label,python,extra in MODES:
            argv=[python,'-I','-S','-B','-P',*extra,str(B/'check_gitexec_symtable.py')];begin=time.monotonic();timed_out=False
            with (OUT/(label+'.stdout.txt')).open('xb') as out,(OUT/(label+'.stderr.txt')).open('xb') as err:
                child=subprocess.Popen(argv,stdout=out,stderr=err,start_new_session=True)
                try:code=child.wait(timeout=180)
                except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);code=child.wait();timed_out=True
            row=dict(label=label,argv=argv,pid=child.pid,exit_code=code,seconds=time.monotonic()-begin,timeout_seconds=180,timed_out=timed_out,retry=False)
            for stream in ('stdout','stderr'):
                raw=(OUT/(label+'.'+stream+'.txt')).read_bytes();row[stream+'_bytes']=len(raw);row[stream+'_sha256']=sha(raw)
            status['rows'].append(row);write(OUT/(label+'.status.json'),row);write(OUT/'status.json',status)
            require(code==0 and not timed_out and row['stderr_bytes']==0,'failed '+label+' model child')
            data=json.loads((OUT/(label+'.stdout.txt')).read_bytes())
            require(data['version'].startswith('3.15.2' if label.startswith('315') else '3.12.3') and type(data['outer_optimize']) is int and data['outer_optimize']==int(bool(extra)) and data['selected_source_optimize']==0 and data['target_module_imported'] is False and data['native_accepted'] is False and data['child_spawned_by_checker'] is False,'different runtime or model scope')
            observations=data['symbol_table_observations']
            require(type(observations) is list and len(observations)==52 and all(type(o) is dict and set(o)=={'file','old','tables'} and type(o['old']) is bool and o['file'] in ('observer_run.py','observer_entry.py') and type(o['tables']) is list and o['tables'] and all(type(t) is dict and set(t)=={'name','kind','referenced_globals','all_globals_admitted'} and type(t['name']) is str and type(t['kind']) is str and type(t['referenced_globals']) is list and all(type(v) is str for v in t['referenced_globals']) and t['all_globals_admitted'] is True for t in o['tables']) for o in observations),'different declared symbol-table metadata')
            require(data['cases']==126,'different reviewed finite case count')
            row['symbol_table_observations_sha256']=sha(json.dumps(observations,sort_keys=True).encode());write(OUT/(label+'.status.json'),row);write(OUT/'status.json',status)
            normalized={k:v for k,v in data.items() if k not in ('version','outer_optimize','symbol_table_observations')}
            if common is None:common=normalized
            else:require(common==normalized,'different common model observations')
        require(pins()==before,'source changes during model batch')
        status.update(complete=True,inputs_unchanged=True,cases_per_mode=common['cases'],check_invocations_per_mode=common['check_invocations'])
    except BaseException as error:
        status.update(complete=False,failure_type=type(error).__name__);write(OUT/'status.json',status);raise
    write(OUT/'status.json',status)
    print(json.dumps(dict(complete=True,modes=4,cases_per_mode=common['cases'],check_invocations_per_mode=common['check_invocations'],source_unchanged=True,target_module_imported=False,native_accepted=False),sort_keys=True))
if __name__=='__main__':main()
