"""I independently read retained source and receipts without replaying a candidate."""
import ast,collections,hashlib,json,os,subprocess,sys
from pathlib import Path
B=Path(__file__).resolve().parent;R=Path.cwd();CHECKS=[]
def check(value,label):
    if not value:raise AssertionError(label)
    CHECKS.append(label)
def sha(raw):return hashlib.sha256(raw).hexdigest()
def load(name):return json.loads((B/name).read_bytes())
def canonical(n):
    if isinstance(n,ast.AST):return [type(n).__name__,[[k,canonical(v)] for k,v in ast.iter_fields(n) if v is not None]]
    if isinstance(n,list):return [canonical(v) for v in n]
    if type(n) is bytes:return ['bytes_hex',n.hex()]
    if type(n) is float:return ['float_hex',n.hex()]
    if type(n) is complex:return ['complex_hex',n.real.hex(),n.imag.hex()]
    if n is Ellipsis:return ['ellipsis']
    return n
def digest(n):return sha(json.dumps(canonical(n),ensure_ascii=True,separators=(',',':')).encode())
def tree(name):return ast.parse((B/name).read_bytes())
def equal(a,b):return canonical(a)==canonical(b)
def command(argv):return subprocess.check_output(argv,cwd=R)

def main():
    reviews=('preimport-design','preimport-revised-design','preimport-runtime','preimport-corrected-implementation','preimport-encoder-implementation','preimport-refusal-implementation')
    archived={
      'observer_entry.py':['preimport-before.observer_entry.py.txt'],
      'observer_bootstrap.py':['preimport-before.observer_bootstrap.py.txt'],
      'preimport-static-author.py.txt':['preimport-before-runtime-receipt-fix.preimport-static-author.py.txt.txt','preimport-before-encoder-correction.preimport-static-author.py.txt.txt'],
      'preimport-source-preservation.json':['preimport-before-runtime-receipt-fix.preimport-source-preservation.json.txt','preimport-before-encoder-correction.preimport-source-preservation.json.txt'],
      **{name:['preimport-before-encoder-correction.'+name+'.txt'] for name in ('check_preimport.py','replay_preimport.py','preimport-static-author-pins.json','preimport-successor-policy.json','preimport-successor-manifest.json','preimport-call-census.json','preimport-implementation-notes.md','preimport-design-conditions.md')},
    }
    for name in ('check_preimport.py','replay_preimport.py','preimport-implementation-notes.md'):
        archived[name].append('preimport-before-refusal-correction.'+name+'.txt')
    for kind in reviews:
        inv=load(kind+'-invocation.json');review=load(kind+'-review.json')['structured_output']
        check(inv['exit_code']==0 and inv['timed_out'] is False and inv['sources_unchanged'] is True,kind+' actual completed invocation')
        check(inv['source_before_sha256']==inv['source_after_sha256'],kind+' before/after hash identity')
        check(review['verdict']==('reject' if kind in ('preimport-design','preimport-corrected-implementation','preimport-encoder-implementation') else 'approve'),kind+' scoped verdict')
        check(inv['tools']==['Read','Glob','Grep'] and inv['mcp_servers']==[] and inv['nested_agents_allowed'] is False and inv['source_edits_allowed'] is False,kind+' tool restrictions')
        for name,expected in inv['source_before_sha256'].items():
            p=R/name;candidates=[p,*[B/n for n in archived.get(p.name,[])]]
            check(any(q.exists() and sha(q.read_bytes())==expected for q in candidates),kind+' retained input '+name)
    interrupted=load('preimport-interrupted-implementation-review.json')
    check(interrupted['controller_session_exit']==143 and interrupted['controller_invocation_receipt_written'] is False and interrupted['cause']=='unknown','interrupted review no approval')
    check((B/'preimport-implementation-review.json').stat().st_size==0,'interrupted review empty retained stream')
    probe=load('preimport-script-startup-probe.json')
    check(sha((B/'preimport-script-startup-probe-source.py.txt').read_bytes())==probe['source_sha256'],'actual script probe source SHA')
    for row in probe['rows']:
        check(row['exit_code']==0 and not row['stderr'] and row['argv'][1:5]==['-I','-S','-B','-P'],'script probe actual '+row['label'])
        snapshot=row['snapshot'];check(any(r['key']==snapshot['file'] and r['type']=='builtins.NoneType' for r in snapshot['cache']),'script launch None '+row['label'])
    for name in ('observer_entry.py','observer_bootstrap.py'):
        path=str((B/name).relative_to(R))
        old=(B/('preimport-before.'+name+'.txt')).read_bytes()
        check(command(['git','show','2238707d7604965d75d4864aea6b8e61ea655d47:'+path])==old,'Git exact before source '+name)
        original=ast.parse(old);current=tree(name)
        if name=='observer_entry.py':
            expected_names={'_preimport_parts','_preimport_mark','_preimport_record','_preimport_walk','_preimport_below','_preimport'}
            check({n.name for n in current.body if isinstance(n,ast.FunctionDef) and n.name.startswith('_preimport')}==expected_names,'exact added helper names')
            current.body=[n for n in current.body if not(isinstance(n,ast.FunctionDef) and n.name in expected_names) and not(isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id=='_PREIMPORT_BASELINE' for x in n.targets))]
            startup=next(n for n in current.body if isinstance(n,ast.Try));remove=[ast.parse(text).body[0] for text in [
                "if type(sys.modules) is not dict:raise SystemExit(70)",
                "_PRELOADED_POSIX=sys.modules.get('posix')",
                "_PRELOADED_THREAD=sys.modules.get('_thread')",
                "if _PRELOADED_POSIX is None or _PRELOADED_THREAD is None:raise SystemExit(70)",
                "if posix is not _PRELOADED_POSIX or _thread is not _PRELOADED_THREAD:raise SystemExit(70)"]]
            for statement in remove:
                indices=[i for i,n in enumerate(startup.body) if equal(n,statement)];check(len(indices)==1,'one exact startup addition '+ast.unparse(statement));startup.body.pop(indices[0])
            for n in current.body:
                if isinstance(n,ast.FunctionDef) and n.name in ('_stdlib','_runtime'):
                    check(equal(n.body[0],ast.parse('_preimport()').body[0]),'guard first '+n.name);n.body.pop(0)
        else:
            runtime=next(n for n in current.body if isinstance(n,ast.FunctionDef) and n.name=='runtime')
            comparisons=[n for n in ast.walk(runtime) if isinstance(n,ast.Compare) and any(isinstance(v,ast.Attribute) and v.attr=='safe_path' for v in n.comparators)]
            check(len(comparisons)==1,'one safe-path equality addition');comparison=comparisons[0]
            indices=[i for i,v in enumerate(comparison.comparators) if isinstance(v,ast.Attribute) and v.attr=='safe_path'];index=indices[0]
            check(all(isinstance(v,ast.Eq) for v in comparison.ops),'unchanged equality operators');comparison.comparators.pop(index);comparison.ops.pop(index)
        check(equal(current,original),'independent complete AST inverse '+name)
    previous=load('verified-read-successor-policy.json');policy=load('preimport-successor-policy.json');pins=load('preimport-static-author-pins.json');census=load('preimport-call-census.json')
    check(set(policy['files'])==set(previous['files']) and len(policy['files'])==96,'exact 96 file roles')
    check(policy['primitive_exclusions']==sorted(set(previous['primitive_exclusions'])|{'sys.modules.get','sys.path_importer_cache.items'}),'exact two new pure expressions')
    for name,row in policy['files'].items():
        raw=(B/name).read_bytes();check(row['role']==previous['files'][name]['role'] and row['bytes']==len(raw) and row['sha256']==sha(raw),'manifest role/bytes '+name)
        if name not in ('observer_entry.py','observer_bootstrap.py'):check(sha(raw)==previous['files'][name]['sha256'],'unchanged other package source/data '+name)
        if row['role'] in ('code','trusted-data'):
            actual=sorted([dict(line=n.lineno,column=n.col_offset,ast_sha256=digest(n)) for n in ast.walk(ast.parse(raw)) if isinstance(n,ast.Call)],key=lambda r:(r['line'],r['column'],r['ast_sha256']))
            check(actual==census[name] and len(actual)==len({(r['line'],r['column'],r['ast_sha256']) for r in actual}),'independent full census '+name)
    mapping=ast.literal_eval(next(n.value for n in tree('observer_bootstrap.py').body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='EXEC_NODES' for t in n.targets)))
    check(len(mapping)==6,'six unchanged execution pins')
    for (name,line,method),expected in mapping.items():
        nodes=[n for n in ast.walk(tree(name)) if isinstance(n,ast.Call) and n.lineno==line and isinstance(n.func,ast.Name) and n.func.id==method]
        check(len(nodes)==1 and digest(nodes[0])==expected,'execution AST '+str((name,line,method)))
    check(sha((B/'build_observer_inventory.py').read_bytes())==pins['scanner_sha256']==load('verified-read-static-pins.json')['developer_scanner_sha256'],'unchanged developer scanner SHA')
    check(sha((B/'preimport-successor-manifest.json').read_bytes())==pins['manifest_sha256'],'successor manifest SHA')
    expected_manifest=(json.dumps(dict(schema=1,entry='native_controller.py',python_files=sorted(n for n,r in policy['files'].items() if r['role']=='code'),files={n:dict(bytes=len((B/n).read_bytes()),sha256=sha((B/n).read_bytes())) for n in sorted(policy['files'])}),sort_keys=True,indent=2,ensure_ascii=True,allow_nan=False)+'\n').encode()
    check(expected_manifest==(B/'preimport-successor-manifest.json').read_bytes(),'independent exact manifest reconstruction')
    def site_identity(r):return (r['file'],r['method'],r['ast_sha256'],r['domain'],r['boundary'],tuple(r['targets']),r['dispatch'],tuple(r['literals']))
    old=collections.Counter(site_identity(r) for r in previous['sites']);new=collections.Counter(site_identity(r) for r in policy['sites']);reviewed=[r['site'] for r in load('preimport-new-io-review.json')['sites']]
    check(not(old-new) and new-old==collections.Counter(site_identity(r) for r in reviewed) and len(reviewed)==4,'independent exact reviewed four-site delta')
    for r in reviewed:
        key=(r['line'],r['column'],r['ast_sha256']);check(sum((v['line'],v['column'],v['ast_sha256'])==key for v in census[r['file']])==1,'independent reviewed IO census '+str(key))
    helpers=[n for n in tree('observer_entry.py').body if isinstance(n,ast.FunctionDef) and n.name.startswith('_preimport')]
    check(not any(isinstance(n,(ast.Import,ast.ImportFrom)) for fn in helpers for n in ast.walk(fn)),'helpers contain no import statement')
    supervisor=load('preimport-supervisor-invocation.json');check(supervisor['complete'] is True and supervisor['exit_code']==0 and supervisor['supervisor_sha256']==sha((B/'replay_preimport.py').read_bytes()),'actual supervisor exit/source')
    for stream in ('stdout','stderr'):
        name='preimport-supervisor.stdout.json' if stream=='stdout' else 'preimport-supervisor.stderr.txt';raw=(B/name).read_bytes();check(len(raw)==supervisor[stream+'_bytes'] and sha(raw)==supervisor[stream+'_sha256'],'supervisor actual stream '+stream)
    check(supervisor['stderr_bytes']==0,'supervisor empty stderr')
    run=load('preimport-runs/status.json');check(run['complete'] is True and run['retry'] is False and run['inputs_unchanged'] is True,'one complete no-retry batch')
    check(run['input_hashes']==load('preimport-refusal-implementation-invocation.json')['source_before_sha256'],'batch actual approved source seal')
    check(run['review_sha256']==sha((B/'preimport-refusal-implementation-review.json').read_bytes()) and run['review_started_sha256']==sha((B/'preimport-refusal-implementation-started.json').read_bytes()),'actual final review output/start hashes')
    check(len(run['model_rows'])==4 and len(run['tooling_rows'])==4,'four models plus four disclosed actual tooling children')
    common=None
    for row in [*run['model_rows'],*run['tooling_rows']]:
        label=row['label'];disk=load('preimport-runs/'+label+'.status.json')
        # The supervisor adds parsed cache keys to its normal-tooling row after the stream status is written.
        check({k:v for k,v in row.items() if k!='postimport_cache_keys'}==disk,'subprocess retained status '+label)
        for stream in ('stdout','stderr'):
            raw=(B/'preimport-runs'/(label+'.'+stream+'.txt')).read_bytes();check(len(raw)==row[stream+'_bytes'] and sha(raw)==row[stream+'_sha256'],'actual stream seal '+label+' '+stream)
        check(row['exit_code']==row['expected_exit'] and not row['timed_out'] and row['retry'] is False and row['stderr_bytes']==0,'actual child outcome '+label)
        check(row['argv'][1:5]==['-I','-S','-B','-P'],'isolated child flags '+label)
        expected_python='/home/linuxbrew/.linuxbrew/bin/python3.15' if '315' in label else '/usr/bin/python3.12'
        check(row['argv'][0]==expected_python and ('-O' in row['argv'])==label.endswith('-O'),'exact mode executable/optimization '+label)
        check(row['timeout_seconds']==(30 if label.startswith('tooling-') else 180),'unchanged disclosed tooling/model bound '+label)
        raw=(B/'preimport-runs'/(label+'.stdout.txt')).read_bytes()
        if not label.startswith('tooling-'):
            data=json.loads(raw);check(data['version'].startswith('3.15.2' if label.startswith('315') else '3.12.3') and data['outer_optimize']==label.endswith('-O') and row['exit_code']==0,'actual admitted model runtime '+label);check(data['selected_source_optimize']==0 and data['target_imported'] is False and data['native_execution'] is False,'model scope '+label)
            normalized={k:v for k,v in data.items() if k not in ('version','outer_optimize')}
            if common is None:common=normalized
            else:check(common==normalized,'common observations '+label)
        elif label.endswith('-O'):check(raw==b'refused-before-stdlib:70\n' and row['exit_code']==70,'actual optimized refusal '+label)
        else:
            lines=raw.decode().splitlines();check(row['exit_code']==0,'normal tooling exit '+label);check(lines[0]=='qualified-entry-stdlib-window' and list(ast.literal_eval(lines[1]))==row['postimport_cache_keys'],'actual postimport keys '+label)
    driver=(B/'preimport-runs/tooling-driver.py.txt').read_bytes();check(sha(driver)==run['tooling_driver_sha256'],'actual tooling driver source SHA')
    nodes=[n for n in tree('observer_entry.py').body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and (n.name.startswith('_preimport') or n.name in ('require','EntryRefusal','_stdlib'))]
    for node in nodes:check(ast.get_source_segment((B/'observer_entry.py').read_text(),node).encode() in driver,'verbatim tooling selected definition '+node.name)
    directories=set()
    for row in run['tooling_rows']:
        path=Path(row['argv'][-1]);directories.add(path.parent)
        try:os.lstat(path)
        except FileNotFoundError:check(True,'actual tooling source removed '+row['label'])
        else:raise AssertionError('tooling source remains')
    check(len(directories)==1,'one owned private tooling directory')
    for directory in directories:
        try:os.lstat(directory)
        except FileNotFoundError:check(True,'independent tooling directory removal')
        else:raise AssertionError('tooling directory remains')
    check(run['checks_per_mode']==common['checks'] and run['cases_per_mode']==common['cases'],'batch check/case counts')
    check(len(common['case_labels'])==len(set(common['case_labels']))==common['cases'],'unique finite cases')
    check(sha((R/'src/module_builder.c').read_bytes())=='bb1485f6d941ee5357b8cb76c249e4bd6cbfca4545d6934048915c703c3325cc','protected Puck C SHA')
    result=dict(kind='independent_retained_source_and_receipt_readback_not_model_replay',checks=len(CHECKS),check_labels=CHECKS,checks_per_mode=common['checks'],cases_per_mode=common['cases'],manifest_sha256=pins['manifest_sha256'],models=4,disclosed_tooling_children=4,target_module_imported=False,native_accepted=False,whole_main_approved=False,release_accepted=False)
    (B/'preimport-independent-readback.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='check_labels'},sort_keys=True))
if __name__=='__main__':main()
