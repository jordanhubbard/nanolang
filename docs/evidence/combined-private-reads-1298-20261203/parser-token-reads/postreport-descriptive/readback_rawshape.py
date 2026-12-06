"""I reconstruct source/receipt facts without replaying raw-shape candidate code."""
import ast,collections,hashlib,json,subprocess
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
    def visit(n,path=()):
        if isinstance(n,(ast.FunctionDef,ast.ClassDef,ast.AsyncFunctionDef)):path=(*path,n.name)
        if isinstance(n,ast.Call):rows.append(dict(line=n.lineno,column=n.col_offset,owner='.'.join(path),expression=ast.unparse(n.func),ast_sha256=digest(n)))
        for child in ast.iter_child_nodes(n):visit(child,path)
    visit(ast.parse(raw));return sorted(rows,key=lambda r:(r['line'],r['column'],r['ast_sha256']))

def main():
    for kind in ('rawshape-design','rawshape-implementation','rawshape-recursion-implementation','rawshape-spy-implementation'):
        inv=load(kind+'-invocation.json');started=load(kind+'-started.json')
        stopped=kind=='rawshape-recursion-implementation'
        if stopped:
            check(inv['exit_code']==143 and load('rawshape-recursion-review-stop.json')['candidate_executed'] is False,'preserved owned stopped review no approval')
        else:
            review=load(kind+'-review.json')['structured_output']
            check(review['verdict']==('reject' if kind=='rawshape-implementation' else 'approve') and 'rawshape exact-return amendment' in review['scope'],kind+' scoped actual verdict')
        check(inv['exit_code']==(143 if stopped else 0) and not inv['timed_out'] and inv['sources_unchanged'] is True and inv['source_before_sha256']==inv['source_after_sha256']==started['source_before_sha256'],kind+' actual source seal')
        check(inv['tools']==['Read','Glob','Grep'] and inv['mcp_servers']==[] and inv['nested_agents_allowed'] is False and inv['source_edits_allowed'] is False,kind+' restricted tools')
        for name,expected in inv['source_after_sha256'].items():
            actual=R/name
            if sha(actual.read_bytes())!=expected and kind=='rawshape-design' and actual.name=='observer_run.py':actual=B/'rawshape-before.observer_run.py.txt'
            if sha(actual.read_bytes())!=expected and kind=='rawshape-implementation' and actual.name in ('check_rawshape.py','replay_rawshape.py','rawshape-implementation-notes.md','rawshape-case-plan.json'):actual=B/('rawshape-before-recursion-correction.'+actual.name+'.txt')
            if sha(actual.read_bytes())!=expected and stopped and actual.name in ('check_rawshape.py','replay_rawshape.py','rawshape-implementation-notes.md'):actual=B/('rawshape-before-spy-reset.'+actual.name+'.txt')
            check(sha(actual.read_bytes())==expected,kind+' input provenance '+name)
        prompt=str((B/(kind+'-prompt.txt')).relative_to(R));check(inv['prompt_sha256']==started['prompt_sha256']==inv['source_before_sha256'][prompt],kind+' exact prompt')
    old=(B/'rawshape-before.observer_run.py.txt').read_bytes();current=(B/'observer_run.py').read_bytes();relative=str((B/'observer_run.py').relative_to(R))
    check(subprocess.check_output(['git','show','0743f3160a778881e65e14a74c27a577bd23fa65:'+relative],cwd=R)==old,'exact before source Git bytes')
    tree=ast.parse(current);helpers=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('_raw_shape','_equivalent_json')]
    check(len(helpers)==2,'exact two added module helpers');tree.body=[n for n in tree.body if n not in helpers]
    specifications=["_raw_shape(value)","require(type(value) is dict,'a non-dict raw control result')","require(type(packet) is dict,'a non-dict raw product result')","require(_equivalent_json(value['observer'],self._context['observer']) and _equivalent_json(value['helpers'],self._context['helpers']),'different exact prepared observer/helper types')","require(_equivalent_json(value,self._prepared),'changed exact prepared run types')","require(_equivalent_json(actual,value),'different exact original preparation types')","require(_equivalent_json(value['prepared_context'],self._prepared),'different exact control prepared types')"]
    wanted={digest(ast.parse(text).body[0]):text for text in specifications};removed=collections.Counter()
    class Inverse(ast.NodeTransformer):
        def visit_Expr(self,n):
            key=digest(n)
            if key in wanted:removed[key]+=1;return None
            return self.generic_visit(n)
    Inverse().visit(tree);check(set(removed)==set(wanted) and all(n==1 for n in removed.values()),'exact seven additions removed once')
    check(canonical(tree)==canonical(ast.parse(old)),'independent complete structural source inverse')
    old_calls=calls(old);new_calls=calls(current);preserved=load('rawshape-source-preservation.json')
    left=collections.Counter((r['owner'],r['ast_sha256']) for r in old_calls);right=collections.Counter((r['owner'],r['ast_sha256']) for r in new_calls)
    check(not(left-right) and len(old_calls)==392 and len(new_calls)==445 and sum((right-left).values())==53,'all392old calls/53new preserved')
    check(preserved['before_sha256']==sha(old) and preserved['after_sha256']==sha(current) and len(preserved['removed_additions'])==7,'source preservation measured bytes/count')
    previous=load('preimport-successor-policy.json');policy=load('rawshape-successor-policy.json');pins=load('rawshape-static-pins.json');report=load('rawshape-successor-inventory.json');census=load('rawshape-call-census.json')
    check(set(policy['files'])==set(previous['files']) and len(policy['files'])==96,'same96manifest files')
    check(policy['primitive_exclusions']==previous['primitive_exclusions'],'no new library primitive exclusions')
    for name,row in policy['files'].items():
        raw=(B/name).read_bytes();check(row['role']==previous['files'][name]['role'] and row['bytes']==len(raw) and row['sha256']==pins['files'][name]==sha(raw),'source role/size/hash '+name)
        if name!='observer_run.py':check(sha(raw)==previous['files'][name]['sha256'],'unchanged other role bytes '+name)
        if row['role'] in ('code','trusted-data'):check(calls(raw)==census[name],'independent full call census '+name)
    expected_manifest=encode(dict(schema=1,entry='native_controller.py',python_files=sorted(n for n,r in policy['files'].items() if r['role']=='code'),files={n:dict(bytes=len((B/n).read_bytes()),sha256=sha((B/n).read_bytes())) for n in sorted(policy['files'])}))
    check(expected_manifest==(B/'rawshape-successor-manifest.json').read_bytes() and sha(expected_manifest)==pins['manifest_sha256']==report['manifest_sha256'],'independent exact manifest bytes')
    check(len(policy['sites'])==362 and len(policy['excluded_sites'])==569 and report['code_roles']==31 and all(r['closed'] is False for r in report['boundaries']),'static inventory scope/counts')
    classification=[[r['file'],r['line'],r['column'],r['domain'],r['boundary']] for r in policy['sites']]
    check(sha(encode(classification))==pins['classification_sha256'] and sha(encode(policy['excluded_sites']))==pins['exclusion_sha256'],'exact developer encoder classification/exclusion hashes')
    check(sha((B/'build_observer_inventory.py').read_bytes())==pins['scanner_sha256']==load('preimport-static-author-pins.json')['scanner_sha256'],'unchanged developer scanner bytes')
    boot=ast.parse((B/'observer_bootstrap.py').read_bytes());execution=ast.literal_eval(next(n.value for n in boot.body if isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id=='EXEC_NODES' for x in n.targets)))
    check(len(execution)==6,'six execution digests')
    for (name,line,method),expected in execution.items():
        nodes=[n for n in ast.walk(ast.parse((B/name).read_bytes())) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id==method and n.lineno==line]
        check(len(nodes)==1 and digest(nodes[0])==expected,'unchanged execution AST '+str((name,line,method)))
    audit=load('rawshape-producer-audit.json');check(not audit['unresolved_symbol_requests'] and not audit['literal_nonstring_keys_across_31_code_roles'] and len(audit['dynamic_dict_comprehensions'])==37,'producer audit static declared limits')
    for row in audit['sources']:check(sha((B/row['file']).read_bytes())==row['sha256'],'audited producer source '+row['file'])
    check(load('rawshape-producer-audit-author-failure.json')['error_type']=='AttributeError' and load('rawshape-namespace-author-failure.json')['error_type']=='StopIteration','preserved pre-candidate author failures')
    status=load('rawshape-runs/status.json');check(status['complete'] is True and status['retry'] is False and status['inputs_unchanged'] is True and len(status['rows'])==4,'complete one-pass four-mode batch')
    check(status['input_hashes']==load('rawshape-spy-implementation-invocation.json')['source_after_sha256'] and status['review_sha256']==sha((B/'rawshape-spy-implementation-review.json').read_bytes()),'batch actual implementation approval seal')
    expected_modes=['315','315-O','312','312-O'];check([r['label'] for r in status['rows']]==expected_modes,'exact mode order')
    common=None
    for row in status['rows']:
        label=row['label'];check(row==load('rawshape-runs/'+label+'.status.json'),'actual child status '+label)
        check(row['exit_code']==0 and row['timed_out'] is False and row['stderr_bytes']==0 and row['retry'] is False and row['timeout_seconds']==180,'actual child outcome/bound '+label)
        expected='/home/linuxbrew/.linuxbrew/bin/python3.15' if label.startswith('315') else '/usr/bin/python3.12'
        check(row['argv'][0]==expected and row['argv'][1:5]==['-I','-S','-B','-P'] and ('-O' in row['argv'])==label.endswith('-O'),'exact child executable/flags '+label)
        for stream in ('stdout','stderr'):
            raw=(B/'rawshape-runs'/(label+'.'+stream+'.txt')).read_bytes();check(len(raw)==row[stream+'_bytes'] and sha(raw)==row[stream+'_sha256'],'actual retained child stream '+label+' '+stream)
        data=load('rawshape-runs/'+label+'.stdout.txt');check(data['version'].startswith('3.15.2' if label.startswith('315') else '3.12.3') and type(data['outer_optimize']) is int and data['outer_optimize']==int(label.endswith('-O')) and data['selected_source_optimize']==0,'actual model runtime '+label)
        observations=data['serializer_recursion_observations'];check(observations==row['serializer_recursion_observations'] and len(observations)==2 and [v['old'] for v in observations]==[False,True] and all(v['outcome'] in ('returned','RecursionError') for v in observations),'declared actual recursion observations '+label)
        normalized={k:v for k,v in data.items() if k not in ('version','outer_optimize','serializer_recursion_observations')}
        if common is None:common=normalized
        else:check(common==normalized,'common model observations '+label)
    check(common['cases']==131 and [r['cases'] for r in common['sections']]==[66,29,36] and len(common['case_labels'])==len(set(common['case_labels']))==131,'exact unique reviewed131cases and sections')
    check(common['check_invocations']==status['check_invocations_per_mode'] and common['cases']==status['cases_per_mode'],'actual observed invocation counts')
    check(common['target_module_imported'] is False and common['native_accepted'] is False and common['child_spawned_by_checker'] is False,'finite fake/source/JSON scope')
    supervisor=load('rawshape-supervisor-invocation.json');check(supervisor['complete'] is True and supervisor['exit_code']==0 and supervisor['stderr_bytes']==0 and supervisor['supervisor_sha256']==sha((B/'replay_rawshape.py').read_bytes()),'actual supervisor process exit/source')
    for stream,suffix in [('stdout','stdout.json'),('stderr','stderr.txt')]:
        raw=(B/('rawshape-supervisor.'+suffix)).read_bytes();check(len(raw)==supervisor[stream+'_bytes'] and sha(raw)==supervisor[stream+'_sha256'],'actual supervisor stream '+stream)
    check(sha((R/'src/module_builder.c').read_bytes())=='bb1485f6d941ee5357b8cb76c249e4bd6cbfca4545d6934048915c703c3325cc','protected Puck C SHA')
    result=dict(kind='independent_retained_source_and_receipt_readback_not_candidate_replay',checks=len(CHECKS),check_labels=CHECKS,cases_per_mode=131,check_invocations_per_mode=common['check_invocations'],manifest_sha256=pins['manifest_sha256'],native_accepted=False,whole_main_approved=False,release_accepted=False)
    (B/'rawshape-independent-readback.json').write_bytes(encode(result));print(json.dumps({k:v for k,v in result.items() if k!='check_labels'},sort_keys=True))
if __name__=='__main__':main()
