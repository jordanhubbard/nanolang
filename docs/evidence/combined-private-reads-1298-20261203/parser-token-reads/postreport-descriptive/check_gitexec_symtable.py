"""I check a declared Git residual with selected source and fake peers only."""
import ast,builtins,collections,copy,hashlib,json,re,symtable,sys,types
from pathlib import Path
B=Path(__file__).resolve().parent;CHECKS=[];CASES=[];PREFLIGHT=[]
def check(value,label):
    if not value:raise AssertionError(label)
    CHECKS.append(label)
def case(label):
    check(label not in CASES,'unique case '+label);CASES.append(label)
def sha(raw):return hashlib.sha256(raw).hexdigest()
def load(name):return json.loads((B/name).read_bytes())
EXPECTED=dict(kind='unqualified_git_configuration_execution',policy='record_only_no_key_policy',route_inventory='declared_source_routes_only',unowned_git_routes_present=True,configuration_policy_enforced=False,configuration_child_census_checked=False,transitive_execution_qualified=False,absence_of_configuration_execution_established=False,fingerprints_establish_execution_policy=False,configuration_keys_exported=False,configuration_values_exported=False,routes=[dict(file='native_admission.py',symbol='git',argv0='/usr/bin/git',root_process_owned=False),dict(file='guard_commands.py',symbol='PinnedCommands.check_output',argv0='/usr/bin/git',root_process_owned=False),dict(file='main_git_context.py',symbol='GitContext._query',argv0='/usr/bin/git',root_process_owned=True)])
SOURCE_PLANS=(('scripts/ci_select_capture_clang.py','whole_module','a'*64),('scripts/ci_selfhosted_compound_audit.py','whole_frozen_guard','b'*64),('scripts/ci_current_emitter_cpu.py','provider_bytes_ast_only','c'*64))
def selected(name,klass,methods,helpers,old=False):
    raw=(B/(('gitexec-before.'+name+'.txt') if old else name)).read_bytes();tree=ast.parse(raw)
    nodes=[copy.deepcopy(n) for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in helpers]
    check({n.name for n in nodes}==set(helpers),'exact selected helper set '+name+str(old))
    k=copy.deepcopy(next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==klass));k.body=[n for n in k.body if isinstance(n,ast.FunctionDef) and n.name in methods]
    check({n.name for n in k.body}==set(methods),'exact selected method set '+name+str(old));nodes.append(k)
    module=ast.Module(body=nodes,type_ignores=[]);source=ast.unparse(module);allowed=set(dir(builtins))|set(helpers)|{klass,'re'}
    tables=[symtable.symtable(source,'<selected-preflight>','exec')];observed=[];valid=True
    while tables:
        table=tables.pop();tables.extend(table.get_children())
        known=all(not s.is_referenced() or not s.is_global() or s.get_name() in allowed for s in table.get_symbols());valid=valid and known
        observed.append(dict(name=table.get_name(),kind=str(table.get_type()),referenced_globals=sorted(s.get_name() for s in table.get_symbols() if s.is_referenced() and s.is_global()),all_globals_admitted=known))
    check(valid,'all selected table global predicates '+name+str(old));PREFLIGHT.append(dict(file=name,old=old,tables=observed))
    check(all(not n.decorator_list and not n.bases and not n.keywords for n in nodes if isinstance(n,ast.ClassDef) and n.name==klass),'no selected class bases/defaults '+name)
    check(all(not n.decorator_list and not n.args.defaults and not any(n.args.kw_defaults) and not n.returns and all(a.annotation is None for a in [*n.args.posonlyargs,*n.args.args,*n.args.kwonlyargs]) for n in ast.walk(module) if isinstance(n,ast.FunctionDef)),'no selected callable defaults/annotations '+name)
    ns={'re':re};exec(compile(module,'<selected-git-declaration>','exec',dont_inherit=True,optimize=0),ns);return ns
class Model:
    def __init__(self,old=False):
        self.events=[];self.run_ns=selected('observer_run.py','FixedRun',{'execution_residuals'},{'RunRefusal','require'},old)
        self.entry_ns=selected('observer_entry.py','_Entry',{'_execution_residuals'} if old else {'_execution_residuals','_git_configuration_execution'},{'EntryRefusal','require'},old)
        self.run=self.run_ns['FixedRun']();provider=types.SimpleNamespace(GUARD_SHA='b'*64,CONTROLLER_SHA='c'*64)
        self.run._guard=lambda:self.events.append('guard');self.run._core=types.SimpleNamespace(admission=types.SimpleNamespace(provider=provider));self.run._context={'source':types.SimpleNamespace(sources={p:{'sha256':s} for p,f,s in SOURCE_PLANS})}
        self.entry=self.entry_ns['_Entry']();self.entry.core=self.run._core;self.entry.run=self.run
    def output(self):return self.run.execution_residuals()
    def reject(self,value,label,descriptor=True,agreement=False):
        case(label)
        if agreement:self.entry.run=types.SimpleNamespace(execution_residuals=lambda:copy.deepcopy(value))
        try:
            if descriptor:self.entry._git_configuration_execution(value)
            else:self.entry._execution_residuals(value)
        except BaseException as error:check(type(error) is self.entry_ns['EntryRefusal'],'exact independent refusal '+label)
        else:raise AssertionError('I accepted '+label)

def models():
    m=Model();out=m.output();check(m.events==['guard'],'producer guard first and once');check(out['git_configuration_execution']==EXPECTED,'producer exact independent contract');m.entry._execution_residuals(out);case('producer and consumer composition')
    transported=json.loads(json.dumps(out,allow_nan=False));m.entry._execution_residuals(transported);check(transported==out,'real JSON exact roundtrip');case('real in-memory JSON roundtrip')
    other=m.output();other['git_configuration_execution']['routes'][0]['file']='changed';check(out['git_configuration_execution']==EXPECTED,'producer fresh nested data per call');case('fresh declaration per call')
    old=Model(old=True);before=old.output();old.entry._execution_residuals(before);check('git_configuration_execution' not in before and before['open_boundaries']==out['open_boundaries'],'old broad label only');check({k:v for k,v in out.items() if k!='git_configuration_execution'}==before,'all original producer data unchanged');case('historical broad label countermodel')
    for key,value in EXPECTED.items():
        for tag,bad in [('wrong-value',(not value) if type(value) is bool else ('different' if type(value) is str else [])),('wrong-type',int(value) if type(value) is bool else (True if type(value) is str else ()))]:
            v=copy.deepcopy(EXPECTED);v[key]=bad;m.reject(v,'descriptor '+key+' '+tag)
        v=copy.deepcopy(EXPECTED);del v[key];m.reject(v,'descriptor missing '+key)
    for label,bad in [('extra',dict(EXPECTED,unexpected=False)),('list',[]),('null',None)]:m.reject(bad,'descriptor '+label)
    for index,row in enumerate(EXPECTED['routes']):
        for key,value in row.items():
            for tag,bad in [('wrong-value',not value if type(value) is bool else 'different'),('wrong-type',int(value) if type(value) is bool else False)]:
                v=copy.deepcopy(EXPECTED);v['routes'][index][key]=bad;m.reject(v,'route '+str(index)+' '+key+' '+tag)
            v=copy.deepcopy(EXPECTED);del v['routes'][index][key];m.reject(v,'route '+str(index)+' missing '+key)
        v=copy.deepcopy(EXPECTED);v['routes'][index]['unexpected']=False;m.reject(v,'route '+str(index)+' extra')
        v=copy.deepcopy(EXPECTED);v['routes'][index]=[];m.reject(v,'route '+str(index)+' wrong root')
    for label,rows in [('reordered',list(reversed(EXPECTED['routes']))),('missing',EXPECTED['routes'][:2]),('duplicated',[EXPECTED['routes'][0]]*3),('extra',EXPECTED['routes']+[EXPECTED['routes'][0]])]:
        v=copy.deepcopy(EXPECTED);v['routes']=copy.deepcopy(rows);m.reject(v,'routes '+label)
    callbacks=[]
    class Text(str):
        def __eq__(self,other):callbacks.append('text equality');raise AssertionError('foreign equality')
        __hash__=str.__hash__
    class Mapping(dict):
        def __iter__(self):callbacks.append('mapping iteration');raise AssertionError('foreign iteration')
    class Sequence(list):
        def __iter__(self):callbacks.append('sequence iteration');raise AssertionError('foreign iteration')
    tests=[('mapping subclass',Mapping(EXPECTED)),('string subclass',dict(EXPECTED,kind=Text(EXPECTED['kind']))),('list subclass',dict(EXPECTED,routes=Sequence(EXPECTED['routes'])))]
    for label,value in [('descriptor',copy.deepcopy(EXPECTED)),('row',copy.deepcopy(EXPECTED))]:
        target=value if label=='descriptor' else value['routes'][0];target[Text('unknown')]=False;tests.append((label+' foreign key',value))
    v=copy.deepcopy(EXPECTED);v['routes'][0]['file']=Text('native_admission.py');tests.append(('row string subclass',v))
    v=copy.deepcopy(EXPECTED);v['routes'][0]=Mapping(v['routes'][0]);tests.append(('row mapping subclass',v))
    v=copy.deepcopy(EXPECTED);v['routes'][0]=dict(reversed(list(v['routes'][0].items())));tests.append(('row equal content reordered keys',v))
    tests.append(('descriptor equal content reordered keys',dict(reversed(list(EXPECTED.items())))))
    for label,value in tests:
        callbacks.clear();m.reject(value,label);check(callbacks==[],'no callback '+label)
    v=copy.deepcopy(out);v['git_configuration_execution']['configuration_policy_enforced']=True;m.reject(v,'agreeing wrong policy still refuses',descriptor=False,agreement=True)
    v=copy.deepcopy(out);v['git_configuration_execution']['routes'][0]['root_process_owned']=True;m.reject(v,'agreeing wrong ownership still refuses',descriptor=False,agreement=True)
    v=copy.deepcopy(out);v['git_configuration_execution']['unknown']=False;Model().reject(v,'agreeing foreign descriptor key still refuses',descriptor=False,agreement=True)
    secrets=['FAKE_KEY_GITEXEC_1298','FAKE_VALUE_GITEXEC_1298','/fake/origin/GITEXEC_1298','/fake/home/GITEXEC_1298']
    private={'key':secrets[0],'value':secrets[1],'origin':secrets[2],'HOME':secrets[3]};m.run._context['private_configuration']=private
    envelope={'repo_tree_execution':m.output()};published=json.dumps(envelope,allow_nan=False)
    check(all(secret not in published for secret in secrets),'no injected configuration key/value/origin/HOME in model residual envelope');case('constant residual privacy with fake envelope only')
    collector_tree=ast.parse((B/'main_git_context.py').read_bytes());projection=next(n for n in ast.walk(collector_tree) if isinstance(n,ast.FunctionDef) and any(isinstance(c,ast.Call) and isinstance(c.func,ast.Name) and c.func.id=='dict' and any(k.arg=='configuration_keys_exported' for k in c.keywords) for c in ast.walk(n)))
    projection_call=next(n for n in ast.walk(projection) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='dict' and any(k.arg=='configuration_keys_exported' for k in n.keywords))
    fields={k.arg:ast.literal_eval(k.value) for k in projection_call.keywords if k.arg in ('configuration_keys_exported','configuration_values_exported')}
    check(fields=={k:EXPECTED[k] for k in fields} and len(fields)==2,'producer privacy flags agree with unchanged Git projection literal');case('projection literal privacy flags agree')
    for index in range(3):
        for field,bad in [('admitted_sha256','wrong'),('outside_verified_bundle',False),('bootstrap_ast_scan_checked',True),('executable_closure_qualified',True),('path','different'),('form','different')]:
            v=copy.deepcopy(out);v['sources'][index][field]=bad;Model().reject(v,'original source '+str(index)+' '+field,descriptor=False,agreement=True)
    v=copy.deepcopy(out);v['sources'][1]['admitted_sha256']='f'*64;Model().reject(v,'original frozen digest remains exact',descriptor=False,agreement=True)
    v=copy.deepcopy(out);v['open_boundaries']=[];Model().reject(v,'original open boundary remains required',descriptor=False,agreement=True)
    v=copy.deepcopy(out);del v['git_configuration_execution'];Model().reject(v,'new outer key required',descriptor=False,agreement=True)
    v=copy.deepcopy(out);v['unexpected']=False;Model().reject(v,'outer extra key refuses',descriptor=False,agreement=True)
    broken=Model();broken.run._context['source'].sources[SOURCE_PLANS[1][0]]['sha256']='d'*64
    try:broken.output()
    except BaseException as error:check(type(error) is broken.run_ns['RunRefusal'],'original producer digest refusal')
    else:raise AssertionError('I accepted a changed frozen source digest.')
    case('original producer digest refusal')

def static():
    pins=load('gitexec-static-pins.json');policy=load('gitexec-successor-policy.json');previous=load('rawshape-successor-policy.json');report=load('gitexec-successor-inventory.json');census=load('gitexec-call-census.json')
    for name,d in pins['files'].items():check(sha((B/name).read_bytes())==d,'source seal '+name)
    check(policy['primitive_exclusions']==previous['primitive_exclusions'],'no new primitive exclusions');check(len(policy['files'])==96 and report['code_roles']==31 and all(r['closed'] is False for r in report['boundaries']),'retained inventory and false boundaries')
    tree=ast.parse((B/'build_observer_inventory.py').read_bytes());ns=dict(ast=ast,hashlib=hashlib,json=json,Path=Path,re=re)
    exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.Assign) or isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name!='main'],type_ignores=[]),'<unchanged-static-scanner>','exec',dont_inherit=True,optimize=0),ns)
    for name,rows in census.items():check(sorted((n.lineno,n.col_offset,ns['ast_sha'](n)) for n in ast.walk(ast.parse((B/name).read_bytes())) if isinstance(n,ast.Call))==[(r['line'],r['column'],r['ast_sha256']) for r in rows],'full call census '+name)
    ns.update(PRIMITIVE_EXCLUSIONS=policy['primitive_exclusions'],CLASSIFICATION_SHA=pins['classification_sha256'],EXCLUSION_SITES_SHA=pins['exclusion_sha256'])
    manifest,actual=ns['build'](policy,{n:(B/n).read_bytes() for n in policy['files']});check(manifest==(B/'gitexec-successor-manifest.json').read_bytes() and actual==report,'exact unchanged scanner reproduction')
    audit=load('gitexec-source-audit.json')
    for row in audit['files']:
        raw=(B/(('gitexec-before.'+row['file']+'.txt') if row['file'] in ('observer_run.py','observer_entry.py') else row['file'])).read_bytes();check(sha(raw)==row['sha256'],'audited source '+row['file'])
    native=ast.parse((B/'native_admission.py').read_bytes());guard=ast.parse((B/'guard_commands.py').read_bytes());collector=ast.parse((B/'main_git_context.py').read_bytes())
    for tree,klass_name,method_name in ((guard,'PinnedCommands','check_output'),(collector,'GitContext','_query')):
        classes=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==klass_name]
        check(len(classes)==1,'unique declared route class '+klass_name)
        methods=[n for n in classes[0].body if isinstance(n,ast.FunctionDef) and n.name==method_name]
        all_named=[n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name==method_name]
        check(len(methods)==len(all_named)==1 and methods[0] is all_named[0],'unique direct declared route method '+klass_name+'.'+method_name)
    provider_tree=ast.parse((B/'provider_binding.py').read_bytes());pins_literal=[n.value for n in provider_tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='GUARD_SHA' for t in n.targets)]
    check(len(pins_literal)==1 and ast.literal_eval(pins_literal[0])==audit['frozen_guard']['sha256']==sha((B/'gitexec-frozen-guard.py.txt').read_bytes()),'actual provider GUARD_SHA literal binds frozen byte seal')
    source=lambda raw,name:ast.unparse(next(n for n in ast.walk(raw) if isinstance(n,ast.FunctionDef) and n.name==name))
    check("subprocess.check_output(['/usr/bin/git', *args], cwd=root, timeout=60)" in source(native,'git'),'declared unowned native Git source')
    installations=[n for n in ast.walk(native) if isinstance(n,ast.Assign) and any(ast.unparse(t)=='self.binding.guard.subprocess' for t in n.targets)]
    writes=[n for n in ast.walk(native) if isinstance(n,ast.Attribute) and isinstance(n.ctx,ast.Store) and ast.unparse(n)=='self.binding.guard.subprocess']
    frozen_calls=[n for n in ast.walk(native) if isinstance(n,ast.Call) and ast.unparse(n.func)=='self.binding.guard.source_guard']
    install=load('gitexec-installer-audit.json');check(len(installations)==len(writes)==1 and len(frozen_calls)==2,'unique lexical guard subprocess assignment and two bound calls')
    check(install['assignment']==[dict(line=n.lineno,source=ast.get_source_segment((B/'native_admission.py').read_text(),n)) for n in installations] and install['source_guard_calls']==[dict(line=n.lineno,source=ast.get_source_segment((B/'native_admission.py').read_text(),n)) for n in frozen_calls],'installer receipt binds actual source')
    check('self.binding.guard.subprocess = guard_commands.PinnedCommands()' in ast.unparse(native) and 'self.binding.guard.source_guard(self.root)' in ast.unparse(native),'actual frozen adapter binding')
    commands=ast.literal_eval(next(n.value for n in guard.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='COMMANDS' for t in n.targets)));check(commands['git']=='/usr/bin/git' and 'subprocess.check_output([COMMANDS[argv[0]], *argv[1:]], **options)' in source(guard,'check_output'),'declared adapter Git selector source')
    argv=ast.literal_eval(next(n.value for n in collector.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='ARGV' for t in n.targets)));check(argv==('/usr/bin/git','--no-pager','config','--null','--show-origin','--show-scope','--list') and "self._core.owned_command(capture.path, 'git-config', list(ARGV), cwd=self._root, environment=environment, custody=custody, seconds=60)" in source(collector,'_query'),'declared owned collector source')
    frozen=(B/'gitexec-frozen-guard.py.txt').read_bytes();check(sha(frozen)==audit['frozen_guard']['sha256'],'frozen guard admitted byte seal');check(source(ast.parse(frozen),'source_guard')==ast.unparse(ast.parse(audit['frozen_guard']['source_guard']).body[0]),'frozen source_guard source audit')
    frozen_method=next(n for n in ast.walk(ast.parse(frozen)) if isinstance(n,ast.FunctionDef) and n.name=='source_guard');git_calls=[n for n in ast.walk(frozen_method) if isinstance(n,ast.Call) and ast.unparse(n.func)=='subprocess.check_output']
    check(len(git_calls)==1 and ast.unparse(git_calls[0])=="subprocess.check_output(['git', 'ls-tree', '-r', '-z', PRODUCT], cwd=root)",'frozen bare git request resolved by bound adapter only')
    boot=ast.parse((B/'observer_bootstrap.py').read_bytes());constants={}
    for n in boot.body:
        if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name):
            if n.targets[0].id=='EXEC_NODES':constants['EXEC_NODES']=ast.literal_eval(n.value)
            if n.targets[0].id=='STDLIB_IMPORTS':constants['STDLIB_IMPORTS']=frozenset(ast.literal_eval(n.value.args[0]))
    defs=[n for n in boot.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in {'BootstrapRefusal','require','sha','ast_pin','reader_binding','scan_python'}];boot_ns=dict(ast=ast,json=json,hashlib=hashlib,**constants)
    exec(compile(ast.Module(body=defs,type_ignores=[]),'<selected-bootstrap-static-scanner>','exec',dont_inherit=True,optimize=0),boot_ns)
    check(boot_ns['scan_python']('observer_run.py',(B/'observer_run.py').read_bytes())==[],'actual bootstrap scan changed code-role run source')
    entry_helper=next(n for n in ast.walk(ast.parse((B/'observer_entry.py').read_bytes())) if isinstance(n,ast.FunctionDef) and n.name=='_git_configuration_execution')
    check(boot_ns['scan_python']('selected-entry-helper',ast.unparse(entry_helper).encode())==[],'bootstrap grammar scan new trusted-entry helper only')
    for (name,line,method),d in constants['EXEC_NODES'].items():
        found=[n for n in ast.walk(ast.parse((B/name).read_bytes())) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id==method and n.lineno==line];check(len(found)==1 and ns['ast_sha'](found[0])==d,'original execution AST '+str((name,line,method)))
    run=ast.parse((B/'observer_run.py').read_bytes());entry=ast.parse((B/'observer_entry.py').read_bytes())
    check("repo_tree_execution=self.execution_residuals()" in ast.unparse(run),'existing run envelope wiring');check("self._execution_residuals(e['repo_tree_execution'])" in ast.unparse(entry),'existing caller envelope wiring')
    method=next(n for n in ast.walk(entry) if isinstance(n,ast.FunctionDef) and n.name=='_execution_residuals');check("self._git_configuration_execution(value['git_configuration_execution'])" in ast.unparse(method),'new strict declaration wired')
    check(sha((Path.cwd()/'src/module_builder.c').read_bytes())=='bb1485f6d941ee5357b8cb76c249e4bd6cbfca4545d6934048915c703c3325cc','protected Puck C unchanged')
    return report

def main():
    report=static();models();check(len(CASES)==len(set(CASES))==126,'all126finite case labels unique')
    print(json.dumps(dict(kind='declared_Git_source_and_fake_JSON_models_only',version=sys.version,outer_optimize=sys.flags.optimize,selected_source_optimize=0,cases=len(CASES),check_invocations=len(CHECKS),case_labels=CASES,check_labels=CHECKS,inventory=report,symbol_table_observations=PREFLIGHT,target_module_imported=False,native_accepted=False,child_spawned_by_checker=False,git_executed=False,configuration_policy_enforced=False,transitive_execution_qualified=False),sort_keys=True))
if __name__=='__main__':main()
