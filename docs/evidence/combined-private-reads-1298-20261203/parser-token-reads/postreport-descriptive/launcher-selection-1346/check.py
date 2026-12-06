"""I qualify selected entry snapshot startup; I run no native body."""
import ast,copy,dataclasses,hashlib,io,json,os,stat,subprocess,sys,time,types
from pathlib import Path
from contextlib import ExitStack
from unittest.mock import patch
D=Path(__file__).resolve().parent;R=Path.cwd();B=D.parent;checks=[];children=[];failures=[];serial=0
REAL_POPEN=subprocess.Popen

def need(label,ok):
    if not ok:raise AssertionError(label)
    checks.append(label)
def sha(raw):return hashlib.sha256(raw).hexdigest()
def load(raw,name,path):
    global serial
    serial+=1;m=types.ModuleType(name+str(serial));m.__file__=str(path);sys.modules[m.__name__]=m;exec(compile(raw,str(path),'exec',dont_inherit=True,optimize=sys.flags.optimize),m.__dict__);return m

def refusal(label,action,kind,reason=None,identity=None):
    caught=None
    try:action()
    except BaseException as error:caught=error
    need(label+' exact refusal',caught is identity if identity is not None else type(caught) is kind)
    if reason is not None:need(label+' attributed reason',caught.reason==reason)
    if kind.__name__=='SelectionRefusal':need(label+' public redaction',caught.args==('I refuse my trusted publication launch selection.',) and caught.__context__ is None and caught.__cause__ is None and caught.__suppress_context__ is True)
    return caught

def retain_failure(selection,action,primary,path,records):
    row=dict(action=action,evidence=selection.evidence,receipt_written=True)
    records.append(row)
    try:
        with path.open('x') as out:json.dump(row,out,indent=2,sort_keys=True);out.write('\n')
    except BaseException:
        row['receipt_written']=False
        try:primary.add_note('I also fail to persist my startup probe failure receipt.')
        except BaseException:pass
    return row

def fd_models(m):
    source=D/'launch-contract.json';baseline=m._snapshot(source,m.MAX_FILE);need('real bounded source snapshot baseline',baseline.raw==source.read_bytes())
    real_read=os.read;real_close=os.close;real_fstat=os.fstat
    for primary in (None,ValueError('my source read'),KeyboardInterrupt('my source read')):
        secondary=OSError('my source close');closed=[];seen=None;ebadf=False
        def close(fd):real_close(fd);closed.append(fd);raise secondary
        def read(fd,size):
            if primary is not None:raise primary
            return real_read(fd,size)
        with patch.object(m.os,'read',side_effect=read),patch.object(m.os,'close',side_effect=close):
            try:m._snapshot(source,m.MAX_FILE)
            except BaseException as error:
                # My first subsequent descriptor operation proves the real close.
                try:real_fstat(closed[0])
                except OSError as status:ebadf=status.errno==9
                seen=error
        need('real source close identity and one attempt',seen is (secondary if primary is None else primary) and len(closed)==1 and ebadf)
        if primary is not None:need('real source secondary diagnostic',primary.__notes__==['I also fail to close my selected source descriptor.'])
    for field,value,reason in [('st_mode',stat.S_IFIFO|0o600,'selected_file'),('st_nlink',2,'selected_file'),('st_uid',os.geteuid()+1,'selected_file'),('st_size',m.MAX_FILE+1,'selected_file'),('st_uid',True,'selected_identity')]:
        reads=[]
        def fstat(fd):
            actual=real_fstat(fd);names=('st_dev','st_ino','st_mode','st_uid','st_gid','st_nlink','st_size','st_mtime_ns','st_ctime_ns');values={n:getattr(actual,n) for n in names};values[field]=value;return types.SimpleNamespace(**values)
        def tracked(fd,size):reads.append(fd);return real_read(fd,size)
        with patch.object(m.os,'fstat',side_effect=fstat),patch.object(m.os,'read',side_effect=tracked):refusal('modeled source metadata '+field+str(value),lambda:m._snapshot(source,m.MAX_FILE),m._Invalid,reason)
        need('modeled source metadata before byte read',reads==[])

def main():
    config=json.loads((D/'pins.json').read_bytes());sources={n:(R/p).read_bytes() for n,p in config['paths'].items()}
    need('all source/input pins before target',all(sha(sources[n])==v for n,v in config['files'].items()))
    need('genuine isolated parent modes',sys.flags.isolated==sys.flags.no_site==sys.flags.dont_write_bytecode==sys.flags.ignore_environment==1 and sys.flags.safe_path is True)
    old=json.loads(sources['prior-seal.json']);need('previous1843seal only intended roadmap drift',len(old['sha256'])==1843 and [n for n,p in old['sha256'].items() if sha((R/n).read_bytes())!=p]==['docs/ROADMAP.md'])
    inventory=json.loads(sources['selection-inventory.json']);need('explicit121unique bounded inventory including contract',len(inventory)==len({r['path'] for r in inventory})==len({(r['role'],r['path']) for r in inventory})==121 and sum(r['bytes'] for r in inventory)==11379693 and all(r['bytes']<=r['limit'] for r in inventory))
    m=load(sources['selection.py'],'trusted_launch_selection',D/'selection.py');need('pinned inventory literal',m.INVENTORY_SHA==sha(sources['selection-inventory.json']));s=m.select();summary=s.summary
    records=[dict(path=str(Path(p.path).relative_to(R)),bytes=len(p.raw),sha256=sha(p.raw),identity=p.identity) for p in s._snapshots]
    need('actual121snapshots bind complete inventory',[(r['path'],r['bytes'],r['sha256']) for r in records]==[(r['path'],r['bytes'],r['sha256']) for r in inventory] and summary['selected_files']==121 and summary['selected_bytes']==11379693)
    need('actual exact96/31/15pair selected',summary['producer_files']==96 and summary['code_roles']==31 and summary['reader_files']==15 and summary['selected_source_reader_pair_checked'] is True)
    need('actual unchanged authority and snapshot-only scope',summary['entry_snapshot_prefix_only'] is True and all(summary[k] is False for k in ['file_script_importer_cache_branch_checked','native_run_authorized','independent_full_reader_checked','source_host_authenticated','whole_main_approved','release_accepted']))
    changed=s.summary;changed['native_run_authorized']=True;need('selection summary copy isolation',s.summary['native_run_authorized'] is False)
    entry=next(p.raw for p in s._snapshots if p.path==summary['entry_path']);tree=ast.parse(entry);options=[n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='OPTIONS' for t in n.targets)];need('independent literal option oracle matches source',len(options)==1 and tuple(ast.literal_eval(options[0].value))==m.OPTIONS)
    need('native gate source branch unchanged',b"if options is None:return 0" in entry and b"require(not _ATTEMPTED);_ATTEMPTED=True" in entry and b"return _execute(options,kinds)" in entry)
    fd_models(m)
    count=[]
    def spawn(*args,**kwargs):
        child=REAL_POPEN(*args,**kwargs);count.append(child.pid);return child
    with patch.object(m.subprocess,'Popen',side_effect=spawn):
        real_snapshot=m._snapshot;source_calls=[]
        def track(path,limit,**kwargs):source_calls.append(str(path));return real_snapshot(path,limit,**kwargs)
        with patch.object(m,'_snapshot',side_effect=track):
            before=(len(count),len(source_calls));refusal('forged selection rejects before action',lambda:m.probe(object(),'help'),m.SelectionRefusal);need('forged no snapshot or child',(len(count),len(source_calls))==before)
            before=(len(count),len(source_calls));refusal('native action never exposed',lambda:m.probe(s,'native_run'),m.SelectionRefusal);need('invalid action before source or child',(len(count),len(source_calls))==before)
            need('invalid action private reason retained',s.evidence['failure_kind']=='_Invalid' and s.evidence['failure_reason']=='probe_action')
            previous=s.evidence;before=(len(count),len(source_calls));refusal('consumed invalid action cannot resume',lambda:m.probe(s,'help'),m.SelectionRefusal);need('consumed no source child or receipt reset',(len(count),len(source_calls))==before and s.evidence==previous)
        for relative in [m.CONTRACT,config['adoption_path'],summary['entry_path'],config['bootstrap_path'],config['reader_path'],config['manifest_path'],config['policy_path']]:
            wanted=str(R/relative);seen=[]
            def bad(path,limit,**kwargs):
                original=real_snapshot(path,limit,**kwargs)
                if str(path)==wanted:seen.append(True);return dataclasses.replace(original,raw=original.raw+b' ')
                return original
            before=len(count)
            with patch.object(m,'_snapshot',side_effect=bad):refusal('changed trusted snapshot refuses '+Path(relative).name,m.select,m.SelectionRefusal)
            need('changed snapshot actually reached before zero spawn',seen==[True] and len(count)==before)
        for mutation in ('extra_source','missing_reader','duplicate_role','bad_path'):
            contract=json.loads(sources['launch-contract.json']);adoption=json.loads(sources['adoption.json'])
            if mutation=='extra_source':adoption['producer']['extra.py']=next(iter(adoption['producer'].values()))
            elif mutation=='missing_reader':del adoption['readers'][next(iter(adoption['readers']))]
            elif mutation=='duplicate_role':adoption['code_roles'][0]=adoption['code_roles'][1]
            else:contract['reader_entry']['path']='../untrusted.py'
            before=len(count);refusal('modeled trusted inventory guard '+mutation,lambda:m._inventory(contract,adoption,sources['launch-contract.json']),m._Invalid,'selected_inventory' if mutation=='bad_path' else 'selected_sets')
            need('modeled inventory guard zero spawn',len(count)==before)
        label=('315' if sys.version_info[:2]==(3,15) else '312')+('-opt' if sys.flags.optimize else '');run=D/'runs'/label;run.mkdir(parents=True,exist_ok=False)
        for action in ('help','invalid_arguments'):
            selected=m.select();before=len(count)
            try:
                result=m.probe(selected,action)
                with (run/(action+'.json')).open('x') as out:json.dump(result,out,indent=2,sort_keys=True);out.write('\n')
            except BaseException as primary:
                retain_failure(selected,action,primary,run/(action+'.failed.json'),failures)
                raise
            need('one actual owned entry child '+action,len(count)==before+1 and result['pid']==count[-1])
            need('actual terminal owned child and clean capture '+action,result['complete'] is True and result['reaped'] is True and result['timed_out'] is False and result['killed'] is False and result['cleanup_failed'] is False and sorted(result['pipe_closed'])==['stderr','stdout'] and result['seconds']<=10 and result['program_bytes']<=65536)
            need('actual snapshot-only no native '+action,result['entry_snapshot_prefix_only'] is True and all(result[k] is False for k in ['file_script_importer_cache_branch_checked','native_execution','source_host_authenticated','caller_outcome_authenticated','independent_full_reader_checked','whole_main_approved','release_accepted']))
            need('actual no run attempt '+action,result['attempted']==('missing' if sys.flags.optimize else 'False') and result['preimport_baseline']==('missing' if sys.flags.optimize else 'True') and result['returncode']==(70 if sys.flags.optimize else 0 if action=='help' else 2))
            children.append(dict(action=action,path=str((run/(action+'.json')).relative_to(R)),sha256=sha((run/(action+'.json')).read_bytes()),pid=result['pid'],returncode=result['returncode'],optimized=result['optimized'],program_sha256=result['program_sha256'],expected_help_sha256=result['expected_help_sha256'],entry_stdout_sha256=result['entry_stdout_sha256'],entry_stdout_bytes=result['entry_stdout_bytes'],entry_stderr_bytes=result['entry_stderr_bytes'],actual_entry_preimport_checked=result['actual_entry_preimport_checked'],actual_optimized_startup_refusal_checked=result['actual_optimized_startup_refusal_checked']))
            before=len(count);previous=selected.evidence;refusal('actual completed selection cannot rerun '+action,lambda:m.probe(selected,action),m.SelectionRefusal);need('actual reuse no extra spawn and original evidence preserved '+action,len(count)==before and selected.evidence==previous)
            before_private=len(count);stdout=bytes.fromhex(result['stdout_hex']);stderr=bytes.fromhex(result['stderr_hex']);nonce=result['nonce'];version='3.15.2' if sys.version_info[:2]==(3,15) else '3.12.3';interpreter=config['interpreters'][version];expected=m._expected_help()
            def parse(raw=stdout,err=stderr,code=result['returncode'],token=nonce):return m._frames(raw,err,code,token,version,interpreter,action,expected)
            need('actual packet paired parser baseline '+action,parse()['attempted']==result['attempted'])
            cases=[('missing_start',stdout[1:],stderr,result['returncode'],nonce,'probe_frames'),('extra_start',stdout+b'NL-ENTRY-START\t',stderr,result['returncode'],nonce,'probe_frames'),('wrong_nonce',stdout,stderr,result['returncode'],'0'*32 if nonce!='0'*32 else '1'*32,'probe_frames'),('wrong_exit',stdout,stderr,0 if sys.flags.optimize else 70,nonce,'probe_outcome'),('wrong_stderr',stdout,b'foreign diagnostic',result['returncode'],nonce,'probe_stderr'),('over_cap',b'x'*(m.MAX_PIPE+1),stderr,result['returncode'],nonce,'probe_bytes')]
            for case,raw,err,code,token,reason in cases:refusal('attributed frame mutation '+action+case,lambda:m._frames(raw,err,code,token,version,interpreter,action,expected),m._Invalid,reason)
            need('parser cases spawn no child '+action,len(count)==before_private)
        need('exact two actual children per lane',len(count)==2)
    model=load(sources['collector_models.py.txt'],'trusted_collector_models',D/'collector_models.py.txt');modeled=model.run(m,need)
    need('actual counted probe children remain two',len(count)==2)
    supervisor=load(sources['supervisor.py.txt'],'trusted_finalizer_models',D/'supervisor.py.txt');finalizer_cases=[]
    for effect in ('primary_rehash','rehash_only','write_only','interrupt_both'):
        before={'fixed':'pin'};body=KeyboardInterrupt('my primary') if effect=='interrupt_both' else ValueError('my primary') if effect=='primary_rehash' else None
        failure=OSError('my finalization');writes=[];report={'complete':True};stream=io.StringIO()
        def after():
            if effect in ('primary_rehash','rehash_only','interrupt_both'):raise failure
            return dict(before)
        def write(text):
            writes.append(text)
            if effect in ('write_only','interrupt_both'):raise failure
        receipt=types.SimpleNamespace(write_text=write);observed=None
        with patch.object(supervisor,'pins',side_effect=after),patch.object(supervisor.sys,'stderr',stream):
            try:supervisor.finalize(report,before,receipt,body)
            except BaseException as error:observed=error
        need('modeled finalization attempts receipt '+effect,len(writes)==1)
        need('modeled finalization marks failure '+effect,report['complete'] is False and bool(report['finalization_failures']))
        need('modeled finalization primary priority '+effect,observed is (None if body is not None else failure))
        if body is not None:need('modeled finalization primary note '+effect,bool(body.__notes__))
        if effect in ('write_only','interrupt_both'):need('modeled finalization stderr fallback '+effect,'qualification_final_report' in stream.getvalue())
        finalizer_cases.append(dict(effect=effect,modeled=True,primary_preserved=body is not None,receipt_attempts=len(writes),failures=report['finalization_failures']))
    need('selected source identities stable after probes',all(m._snapshot(Path(p.path),m.MAX_REPORT if p.path.endswith('/publication-control-1346-v4/call-census.json') else m.MAX_FILE)==p for p in s._snapshots))
    local_log=[];primary=RuntimeError('my modeled receipt');fixture=types.SimpleNamespace(evidence=dict(complete=False,modeled=True,stdout_hex='61',failure_reason='modeled'))
    path=run/'modeled-failure-receipt.json';row=retain_failure(fixture,'modeled_only',primary,path,local_log);need('modeled failure receipt persisted no-clobber',row['receipt_written'] is True and len(local_log)==1 and json.loads(path.read_bytes())['evidence']==fixture.evidence and json.loads(path.read_bytes())['receipt_written'] is True)
    row=retain_failure(fixture,'modeled_only',primary,path,local_log);need('modeled receipt collision keeps primary and memory evidence',row['receipt_written'] is False and len(local_log)==2 and primary.__notes__==['I also fail to persist my startup probe failure receipt.'])
    need('no actual failed probe receipts',failures==[])
    need('final input byte pins unchanged',all(sha((R/p).read_bytes())==config['files'][n] for n,p in config['paths'].items()))
    need('final1843sealed custody except roadmap',all(n=='docs/ROADMAP.md' or sha((R/n).read_bytes())==pin for n,pin in old['sha256'].items()))
    return dict(complete=True,count=len(checks),checks=checks,executable=sys.executable,version=sys.version,optimized=bool(sys.flags.optimize),flags={n:getattr(sys.flags,n) for n in ('isolated','no_site','dont_write_bytecode','safe_path','ignore_environment','optimize')},selection_summary=summary,selected_source_records=records,actual_children=children,failed_probe_receipts=failures,modeled_collector_cases=modeled,modeled_finalizer_cases=finalizer_cases,actual_child_count=2,actual_entry_snapshot_probed=True,file_script_importer_cache_branch_checked=False,native_execution=False,source_host_authenticated=False,independent_full_reader_checked=False,whole_main_approved=False,release_accepted=False)
if __name__=='__main__':
    report=dict(complete=False,checks=checks);start=time.monotonic()
    try:report=main()
    finally:report.update(count=len(checks),seconds=time.monotonic()-start,failed_probe_receipts=failures);print(json.dumps(report,sort_keys=True),flush=True)
