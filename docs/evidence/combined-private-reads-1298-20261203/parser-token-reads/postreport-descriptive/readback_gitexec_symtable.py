"""I reconstruct retained Git declaration source and receipt facts without replay."""
import ast,collections,hashlib,json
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
def encode(value):return (json.dumps(value,sort_keys=True,indent=2,ensure_ascii=True,allow_nan=False)+'\n').encode()
def calls(raw):
    rows=[]
    def visit(n,owner=()):
        if isinstance(n,(ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef)):owner=(*owner,n.name)
        if isinstance(n,ast.Call):rows.append(dict(line=n.lineno,column=n.col_offset,owner='.'.join(owner),expression=ast.unparse(n.func),ast_sha256=digest(n)))
        for c in ast.iter_child_nodes(n):visit(c,owner)
    visit(ast.parse(raw));rows.sort(key=lambda r:(r['line'],r['column'],r['ast_sha256']));owners=collections.Counter();duplicates=collections.Counter()
    for r in rows:
        owners[r['owner']]+=1;duplicates[(r['owner'],r['ast_sha256'])]+=1;r['symbol_call_ordinal']=owners[r['owner']];r['same_expression_ordinal']=duplicates[(r['owner'],r['ast_sha256'])]
    return rows

def main():
    for kind in ('gitexec-design','gitexec-implementation','gitexec-binding-implementation','gitexec-symtable-implementation'):
        inv=load(kind+'-invocation.json');started=load(kind+'-started.json');review=load(kind+'-review.json')['structured_output']
        check(review['verdict']==('reject' if kind=='gitexec-implementation' else 'approve') and 'Git execution declaration' in review['scope'],kind+' scoped actual verdict')
        check(inv['exit_code']==0 and inv['timed_out'] is False and inv['sources_unchanged'] is True and inv['source_before_sha256']==inv['source_after_sha256']==started['source_before_sha256'],kind+' actual source seal')
        check(inv['tools']==['Read','Glob','Grep'] and inv['mcp_servers']==[] and inv['nested_agents_allowed'] is False and inv['source_edits_allowed'] is False and inv['restricted'] is True,kind+' tool restrictions')
        for name,d in inv['source_after_sha256'].items():
            actual=R/name
            if kind=='gitexec-design' and actual.name in ('observer_run.py','observer_entry.py'):actual=B/('gitexec-before.'+actual.name+'.txt')
            if kind=='gitexec-implementation' and sha(actual.read_bytes())!=d:actual=B/('gitexec-before-binding-correction.'+actual.name+'.txt')
            check(sha(actual.read_bytes())==d,kind+' input provenance '+name)
        prompt=str((B/(kind+'-prompt.txt')).relative_to(R));check(inv['prompt_sha256']==started['prompt_sha256']==inv['source_before_sha256'][prompt],kind+' exact sealed prompt')
    preserved=load('gitexec-source-preservation.json');census=load('gitexec-call-census.json')
    for name,expected in [('observer_run.py',(445,449,4)),('observer_entry.py',(530,553,23))]:
        old=(B/('gitexec-before.'+name+'.txt')).read_bytes();raw=(B/name).read_bytes();check(sha(old)==load('gitexec-design-invocation.json')['source_before_sha256'][str((B/name).relative_to(R))],'anchor before-image bound to actual design pin '+name)
        tree=ast.parse(raw)
        if name=='observer_run.py':
            method=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='execution_residuals');call=method.body[-1].value;amended=digest(call)
            keys=[k for k in call.keywords if k.arg=='git_configuration_execution'];check(len(keys)==1,'one added producer keyword');call.keywords.remove(keys[0]);original=digest(call)
        else:
            klass=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='_Entry');helpers=[n for n in klass.body if isinstance(n,ast.FunctionDef) and n.name=='_git_configuration_execution'];check(len(helpers)==1,'one added consumer helper');klass.body.remove(helpers[0]);method=next(n for n in klass.body if isinstance(n,ast.FunctionDef) and n.name=='_execution_residuals');call=method.body[0].value;amended=digest(call)
            keys=[n for n in ast.walk(call) if isinstance(n,ast.Set)];check(len(keys)==1,'one amended outer keyset');items=[n for n in keys[0].elts if isinstance(n,ast.Constant) and n.value=='git_configuration_execution'];check(len(items)==1,'one added consumer key');keys[0].elts.remove(items[0]);original=digest(call)
            extras=[n for n in method.body if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and ast.unparse(n.value.func)=='self._git_configuration_execution'];check(len(extras)==1 and method.body[-2] is extras[0] and ast.unparse(method.body[-1])=='require(value == self.run.execution_residuals())','new helper immediately before unchanged final agreement');method.body.remove(extras[0])
        check(canonical(tree)==canonical(ast.parse(old)),'independent complete structural inverse '+name)
        before=calls(old);after=calls(raw);left=collections.Counter((r['owner'],r['ast_sha256']) for r in before);right=collections.Counter((r['owner'],original if r['ast_sha256']==amended else r['ast_sha256']) for r in after)
        check(not(left-right) and (len(before),len(after),sum((right-left).values()))==expected,'all old calls except one reconstructed outer syntax '+name)
        report=preserved['files'][name];check(report['before_sha256']==sha(old) and report['after_sha256']==sha(raw) and len(report['new_only_calls'])==expected[2] and len(report['explicitly_amended_outer_calls'])==1,'author source report hashes/counts '+name)
        pair=report['explicitly_amended_outer_calls'][0];check(pair['before']['ast_sha256']==original and pair['after']['ast_sha256']==amended,'exact amended outer call '+name)
        check(collections.Counter(json.dumps(r,sort_keys=True) for r in before)==collections.Counter(json.dumps(p['before'],sort_keys=True) for p in report['unchanged_original_calls']+report['explicitly_amended_outer_calls']),'complete author old call coverage '+name)
        check(collections.Counter(json.dumps(r,sort_keys=True) for r in after)==collections.Counter(json.dumps(r,sort_keys=True) for r in [*[p['after'] for p in report['unchanged_original_calls']+report['explicitly_amended_outer_calls']],*report['new_only_calls']]),'complete author new call coverage '+name)
    previous=load('rawshape-successor-policy.json');policy=load('gitexec-successor-policy.json');pins=load('gitexec-static-pins.json');report=load('gitexec-successor-inventory.json')
    check(set(policy['files'])==set(previous['files']) and len(policy['files'])==96 and report['code_roles']==31,'same96files31code roles');check(policy['primitive_exclusions']==previous['primitive_exclusions'],'no new primitive exclusions')
    for name,row in policy['files'].items():
        raw=(B/name).read_bytes();check(row['role']==previous['files'][name]['role'] and row['bytes']==len(raw) and row['sha256']==pins['files'][name]==sha(raw),'source role/size/hash '+name)
        if name not in ('observer_run.py','observer_entry.py'):check(sha(raw)==previous['files'][name]['sha256'],'unchanged other role '+name)
        if row['role'] in ('code','trusted-data'):check(calls(raw)==census[name],'independent complete source call census '+name)
    manifest=encode(dict(schema=1,entry='native_controller.py',python_files=sorted(n for n,r in policy['files'].items() if r['role']=='code'),files={n:dict(bytes=len((B/n).read_bytes()),sha256=sha((B/n).read_bytes())) for n in sorted(policy['files'])}))
    check(manifest==(B/'gitexec-successor-manifest.json').read_bytes() and sha(manifest)==pins['manifest_sha256']==report['manifest_sha256'],'independent exact manifest bytes');check(len(policy['sites'])==362 and len(policy['excluded_sites'])==569 and all(r['closed'] is False for r in report['boundaries']),'retained site counts and open boundaries')
    check(sha(encode([[r['file'],r['line'],r['column'],r['domain'],r['boundary']] for r in policy['sites']]))==pins['classification_sha256'] and sha(encode(policy['excluded_sites']))==pins['exclusion_sha256'],'classification/exclusion authored data hash check only')
    check(sha((B/'build_observer_inventory.py').read_bytes())==pins['scanner_sha256']==load('rawshape-static-pins.json')['scanner_sha256'],'unchanged scanner source')
    boot=ast.parse((B/'observer_bootstrap.py').read_bytes());execution=ast.literal_eval(next(n.value for n in boot.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='EXEC_NODES' for t in n.targets)));check(len(execution)==6,'six execution pins')
    for (name,line,method),d in execution.items():
        nodes=[n for n in ast.walk(ast.parse((B/name).read_bytes())) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id==method and n.lineno==line];check(len(nodes)==1 and digest(nodes[0])==d,'original execution AST '+str((name,line,method)))
    audit=load('gitexec-source-audit.json');check(sha((B/'gitexec-frozen-guard.py.txt').read_bytes())==audit['frozen_guard']['sha256']=='889be5cbbe7fcbdfd05a40dac7076f6f88413f5c253c3f5e205d41972391259b','admitted frozen guard SHA');check(sha((B/'gitexec-frozen-guard.py.txt').read_bytes())==load('gitexec-symtable-implementation-invocation.json')['source_after_sha256'][str((B/'gitexec-frozen-guard.py.txt').relative_to(R))],'frozen guard byte hash bound to complete review')
    run=ast.parse((B/'observer_run.py').read_bytes());method=next(n for n in ast.walk(run) if isinstance(n,ast.FunctionDef) and n.name=='execution_residuals');returned=method.body[-1].value;bounds=next(k.value for k in returned.keywords if k.arg=='open_boundaries');check(ast.literal_eval(bounds)==['Git configuration-driven execution','transitive tools','stdlib and launcher trust'],'configuration execution boundary remains open')
    batch=load('gitexec-symtable-runs/status.json');check(batch['complete'] is True and batch['inputs_unchanged'] is True and batch['retry'] is False and len(batch['rows'])==4,'complete no-retry four-mode batch');check(batch['input_hashes']==load('gitexec-symtable-implementation-invocation.json')['source_after_sha256'] and batch['review_sha256']==sha((B/'gitexec-symtable-implementation-review.json').read_bytes()),'actual complete implementation approval bound')
    check([r['label'] for r in batch['rows']]==['315','315-O','312','312-O'],'exact planned mode order');common=None
    for row in batch['rows']:
        label=row['label'];check(row==load('gitexec-symtable-runs/'+label+'.status.json'),'actual child status '+label);check(row['exit_code']==0 and row['timed_out'] is False and row['stderr_bytes']==0 and row['retry'] is False and row['timeout_seconds']==180,'actual successful child '+label)
        executable='/home/linuxbrew/.linuxbrew/bin/python3.15' if label.startswith('315') else '/usr/bin/python3.12';check(row['argv'][0]==executable and row['argv'][1:5]==['-I','-S','-B','-P'] and ('-O' in row['argv'])==label.endswith('-O'),'exact child executable/flags '+label)
        for stream in ('stdout','stderr'):
            raw=(B/'gitexec-symtable-runs'/(label+'.'+stream+'.txt')).read_bytes();check(len(raw)==row[stream+'_bytes'] and sha(raw)==row[stream+'_sha256'],'actual child stream '+label+' '+stream)
        output=load('gitexec-symtable-runs/'+label+'.stdout.txt');check(output['version'].startswith('3.15.2' if label.startswith('315') else '3.12.3') and output['outer_optimize']==int(label.endswith('-O')) and output['selected_source_optimize']==0,'actual model runtime '+label)
        observations=output['symbol_table_observations'];check(row['symbol_table_observations_sha256']==sha(json.dumps(observations,sort_keys=True).encode()) and len(observations)==52 and all(t['all_globals_admitted'] is True for o in observations for t in o['tables']),'declared actual symbol-table metadata '+label)
        normalized={k:v for k,v in output.items() if k not in ('version','outer_optimize','symbol_table_observations')}
        if common is None:common=normalized
        else:check(common==normalized,'common model observations '+label)
    check(common['cases']==batch['cases_per_mode']==len(common['case_labels'])==len(set(common['case_labels'])) and common['check_invocations']==batch['check_invocations_per_mode']==len(common['check_labels']),'actual finite case/check accounting')
    check(all(common[k] is False for k in ('target_module_imported','native_accepted','child_spawned_by_checker','git_executed','configuration_policy_enforced','transitive_execution_qualified')),'declared finite model scope')
    supervisor=load('gitexec-symtable-supervisor-invocation.json');check(supervisor['complete'] is True and supervisor['exit_code']==0 and supervisor['stderr_bytes']==0 and supervisor['supervisor_sha256']==sha((B/'replay_gitexec_symtable.py').read_bytes()),'actual supervisor exit/source')
    check(supervisor['launcher_path']==str((B/'gitexec-symtable-batch-launcher.py.txt').resolve()) and supervisor['launcher_sha256']==sha((B/'gitexec-symtable-batch-launcher.py.txt').read_bytes()),'actual directly executed launcher path and byte SHA')
    for stream,suffix in [('stdout','stdout.json'),('stderr','stderr.txt')]:
        raw=(B/('gitexec-symtable-supervisor.'+suffix)).read_bytes();check(len(raw)==supervisor[stream+'_bytes'] and sha(raw)==supervisor[stream+'_sha256'],'actual supervisor stream '+stream)
    failed=load('gitexec-runs/status.json');failed_supervisor=load('gitexec-supervisor-invocation.json')
    check(failed['complete'] is False and failed['retry'] is False and failed['failure_type']=='RuntimeError' and [r['label'] for r in failed['rows']]==['315','315-O','312'],'preserved original stopped no-retry batch no fourth child')
    check(failed['input_hashes']==load('gitexec-binding-implementation-invocation.json')['source_after_sha256'] and failed['review_sha256']==sha((B/'gitexec-binding-implementation-review.json').read_bytes()),'original batch bound to actual binding approval')
    check(failed_supervisor['launcher_sha256']==sha((B/'gitexec-batch-launcher.py.txt').read_bytes()) and failed_supervisor['supervisor_sha256']==sha((B/'replay_gitexec.py').read_bytes()),'original failed launcher/supervisor source pins')
    check(failed_supervisor['complete'] is True and failed_supervisor['exit_code']==1 and failed_supervisor['stderr_bytes']>0,'actual original supervisor failure')
    for stream,suffix in [('stdout','stdout.json'),('stderr','stderr.txt')]:
        raw=(B/('gitexec-supervisor.'+suffix)).read_bytes();check(len(raw)==failed_supervisor[stream+'_bytes'] and sha(raw)==failed_supervisor[stream+'_sha256'],'original supervisor retained stream '+stream)
    prior_common=None
    for row in failed['rows']:
        label=row['label'];check(row['exit_code']==0 and row['stderr_bytes']==0 and row['timed_out'] is False and row['retry'] is False,'original successful child before supervisor refusal '+label)
        for stream in ('stdout','stderr'):
            raw=(B/'gitexec-runs'/(label+'.'+stream+'.txt')).read_bytes();check(len(raw)==row[stream+'_bytes'] and sha(raw)==row[stream+'_sha256'],'original retained child stream '+label+' '+stream)
        output=load('gitexec-runs/'+label+'.stdout.txt');core={k:v for k,v in output.items() if k not in ('version','outer_optimize','check_labels','check_invocations')};core['core_check_labels']=[v for v in output['check_labels'] if not v.startswith('selected globals ')]
        if prior_common is None:prior_common=core
        else:check(prior_common==core,'original mismatch confined to symbol-table check metadata '+label)
        check(output['cases']==126 and output['check_invocations']==len(output['check_labels'])== (1150 if label.startswith('315') else 1021),'original exact finite counts '+label)
    check(common['case_labels']==prior_common['case_labels'],'same126behavioral case labels original and corrected cohort')
    check(sha((R/'src/module_builder.c').read_bytes())=='bb1485f6d941ee5357b8cb76c249e4bd6cbfca4545d6934048915c703c3325cc','protected Puck C SHA')
    result=dict(kind='independent_retained_source_and_receipt_readback_not_candidate_replay',checks=len(CHECKS),check_labels=CHECKS,cases_per_mode=common['cases'],check_invocations_per_mode=common['check_invocations'],manifest_sha256=pins['manifest_sha256'],native_accepted=False,whole_main_approved=False,release_accepted=False)
    (B/'gitexec-symtable-independent-readback.json').write_bytes(encode(result));print(json.dumps({k:v for k,v in result.items() if k!='check_labels'},sort_keys=True))
if __name__=='__main__':main()
