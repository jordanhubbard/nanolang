"""I check declared source globals with AST only; I execute no model or target."""
import ast
import builtins
import hashlib
import json
from pathlib import Path
B=Path(__file__).resolve().parent
H=(B/'check_verified_reads.py').read_bytes();HT=ast.parse(H)
BUILTINS=set(dir(builtins))|{'__debug__'}

def symbol(source,name):return next(n for n in ast.walk(ast.parse(source))if isinstance(n,(ast.FunctionDef,ast.ClassDef))and n.name==name)
def harness(name):return symbol(H,name)
def nodes(scope,context):
    """I follow only literal file branches; I do not evaluate source code."""
    result=[]
    def known(n):
        if isinstance(n,ast.Name)and n.id in context:return context[n.id]
        if isinstance(n,ast.Constant):return n.value
        return None
    def visit(n):
        result.append(n)
        if isinstance(n,ast.If)and isinstance(n.test,ast.Compare)and len(n.test.ops)==1 and isinstance(n.test.ops[0],(ast.Eq,ast.NotEq)):
            left=known(n.test.left);right=known(n.test.comparators[0])
            if left is not None and right is not None:
                value=left==right
                if isinstance(n.test.ops[0],ast.NotEq):value=not value
                for c in(n.body if value else n.orelse):visit(c)
                return
        for c in ast.iter_child_nodes(n):visit(c)
    visit(scope);return result

def keys(scope,var,context=None):
    result=set();allnodes=nodes(scope,context or {})
    for n in allnodes:
        if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id==var for t in n.targets)and isinstance(n.value,ast.Call)and isinstance(n.value.func,ast.Name)and n.value.func.id=='dict':result.update(k.arg for k in n.value.keywords if k.arg)
        if isinstance(n,ast.Assign):
            for t in n.targets:
                if isinstance(t,ast.Subscript)and isinstance(t.value,ast.Name)and t.value.id==var and isinstance(t.slice,ast.Constant)and type(t.slice.value)is str:result.add(t.slice.value)
        if isinstance(n,ast.Call)and isinstance(n.func,ast.Attribute)and isinstance(n.func.value,ast.Name)and n.func.value.id==var and n.func.attr=='update':result.update(k.arg for k in n.keywords if k.arg)
        if isinstance(n,ast.For)and isinstance(n.target,ast.Name):
            try:values=ast.literal_eval(n.iter)
            except(ValueError,TypeError):continue
            if not isinstance(values,(tuple,list))or not all(type(v)is str for v in values):continue
            for child in ast.walk(n):
                if isinstance(child,ast.Assign)and any(isinstance(t,ast.Subscript)and isinstance(t.value,ast.Name)and t.value.id==var and isinstance(t.slice,ast.Name)and t.slice.id==n.target.id for t in child.targets):result.update(values)
        if isinstance(n,ast.Call)and isinstance(n.func,ast.Name)and n.func.id=='definitions'and len(n.args)>=3 and isinstance(n.args[2],ast.Name)and n.args[2].id==var:
            try:selection=ast.literal_eval(n.args[1])
            except(ValueError,TypeError):continue
            if type(selection)is set:result.update(selection)
    return result

def free(node):
    found=set()
    def scope(n,enclosing):
        locals_=set();declared=set()
        if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.Lambda)):
            a=n.args;locals_.update(x.arg for x in a.posonlyargs+a.args+a.kwonlyargs)
            if a.vararg:locals_.add(a.vararg.arg)
            if a.kwarg:locals_.add(a.kwarg.arg)
        body=n.body if isinstance(n.body,list)else[n.body]
        def bind(x):
            if isinstance(x,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)):
                locals_.add(x.name);return
            if isinstance(x,ast.Lambda):return
            if isinstance(x,ast.Name)and isinstance(x.ctx,(ast.Store,ast.Del)):locals_.add(x.id)
            if isinstance(x,ast.ExceptHandler)and x.name:locals_.add(x.name)
            if isinstance(x,(ast.Global,ast.Nonlocal)):declared.update(x.names)
            for c in ast.iter_child_nodes(x):bind(c)
        for x in body:bind(x)
        locals_-=declared;visible=enclosing|locals_
        def visit(x):
            if isinstance(x,(ast.FunctionDef,ast.AsyncFunctionDef,ast.Lambda)):
                defaults=x.args.defaults+[v for v in x.args.kw_defaults if v is not None]
                for d in defaults:visit(d)
                scope(x,enclosing if isinstance(n,ast.ClassDef)else visible);return
            if isinstance(x,ast.ClassDef):
                for d in x.bases+x.decorator_list:visit(d)
                scope(x,visible);return
            if isinstance(x,ast.Name)and isinstance(x.ctx,ast.Load)and x.id not in visible:found.add(x.id)
            for c in ast.iter_child_nodes(x):visit(c)
        for x in body:visit(x)
    if isinstance(node,(ast.FunctionDef,ast.ClassDef)):scope(node,set())
    else:
        for child in node:scope(ast.FunctionDef(name='model_block',args=ast.arguments(posonlyargs=[],args=[],kwonlyargs=[],kw_defaults=[],defaults=[]),body=[child],decorator_list=[]),set())
    return found-BUILTINS

base=set(k.arg for n in ast.walk(harness('source_namespace'))if isinstance(n,ast.Call)and isinstance(n.func,ast.Name)and n.func.id=='dict'for k in n.keywords if k.arg)|{'__doc__','__file__','__package__','__loader__','__spec__'}
rows=[]
def add(label,file,names,provided,old=False):
    path=B/(('verified-read-before.'+file+'.txt')if old else file);source=path.read_bytes();tree=ast.parse(source)
    definitions=[]
    for name in names:definitions.append(symbol(source,name))
    needed=set().union(*(free(n)for n in definitions));available=set(provided)|set(names)
    debug=[]
    for n in definitions:
        if file=='provider_binding.py'and n.name=='read':continue
        for c in ast.walk(n):
            if isinstance(c,ast.Assert)or isinstance(c,ast.Name)and c.id=='__debug__':debug.append(c.lineno)
    rows.append(dict(label=label,file=file,old=old,definitions=sorted(names),free_globals=sorted(needed),provided=sorted(available),missing=sorted(needed-available),unexpected_debug_or_assert=debug,source_sha256=hashlib.sha256(source).hexdigest()))
boot=keys(harness('__init__'),'ns') # First __init__ is Env.__init__ in this harness.
add('bootstrap definitions','observer_bootstrap.py',{'BootstrapRefusal','FatalBoundaryFailure','VerifiedData','VerifiedLoader','VerifiedBundle','require','sha','unique','local_name','reader_binding','scan_python','ast_pin','fatal_match','hard_exit','_ownership_boundary','call_owned_stage'},boot)
native=base|keys(harness('native'),'ns')
add('native reader and physical wrapper','native_controller.py',{'sha','verified_bytes','snapshot','snapshots','observer_paths'},native|{'RUNTIME_FILES','product'})
add('native admission refusal','native_admission.py',{'AdmissionRefusal','require'},native)
add('run class and selected methods','observer_run.py',{'RunRefusal','require','_sha','_nonfinite','FixedRun'},keys(harness('run_model'),'ns'))
add('provider normal/optimized read and byte wrapper','provider_binding.py',{'read','_ArchiveBytes','ProviderRefusal','require'},keys(harness('provider_model'),'ns'))
add('sample refusal defining namespace','phase_window.py',{'Refusal','require'},keys(harness('contract_module'),'identity'))
add('status refusal and JSON helpers','sample_status.py',{'StatusRefusal','require','unique','sha'},keys(harness('contract_module'),'status'))
contracts=ast.literal_eval(next(n.value for n in HT.body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='CONTRACTS'for t in n.targets)))
for file in contracts:
    definitions={'_contract','verified_bytes'}if file=='sample_report.py'else{'require','sha','file','document','unique','same','verify','verified_bytes'}if file=='verify-exit-origin-binding.py'else{'verify_binding','verified_bytes'}
    add('contract '+file,file,definitions,base|keys(harness('contract_module'),'ns',{'file':file,'old':False}))
add('source provider forwarding','native_admission.py',{'read_provider'},set())
add('entry input functions and class','observer_entry.py',{'_Entry','_json','_sha','_exact_json','_canonical_json'},keys(harness('forwarding_models'),'ens'))
# Module attributes assigned to the fake native core are namespace globals.
core=set()
for n in ast.walk(harness('forwarding_models')):
 if isinstance(n,ast.Assign):
  for t in n.targets:
   if isinstance(t,ast.Attribute)and isinstance(t.value,ast.Name)and t.value.id=='core':core.add(t.attr)
 if isinstance(n,ast.For)and isinstance(n.target,ast.Name):
  try:items=ast.literal_eval(n.iter)
  except(ValueError,TypeError):continue
  if isinstance(items,tuple)and all(type(v)is str for v in items):core.update(items)
add('native preparation forwarding','native_controller.py',{'prepare'},native|core|{'observer_paths'})
add('entry execution residual method','observer_entry.py',{'_execution_residuals'},keys(harness('residual_models'),'entryns'))
add('control error routing','native_controller.py',{'_control_error_text','_retain_control_error','_sampler_control_error','_raise_control_error'},keys(harness('closure_and_routing_models'),'ns'))
add('old prepared countermodel','observer_run.py',{'_prepared_check'},{'require'},True)
add('old pathname countermodel','sample_report.py',{'_contract'},base|{'require'},True)
add('old archive countermodel','provider_binding.py',{'read','_ArchiveBytes','ProviderRefusal','require'},keys(harness('provider_model'),'ns'),True)
compile_calls=[n for n in ast.walk(HT)if isinstance(n,ast.Call)and isinstance(n.func,ast.Name)and n.func.id=='REAL_COMPILE']
missing_opt=[n.lineno for n in compile_calls if not any(k.arg=='optimize'for k in n.keywords)]
result=dict(kind='AST_only_declared_model_namespace_check',harness_sha256=hashlib.sha256(H).hexdigest(),driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),rows=rows,compile_sites=len(compile_calls),missing_explicit_compile_optimize=missing_opt,unmodeled_method_bodies='I bind unused source paths to explicit refusal stubs; globals are not attribute or behavioral completeness.',actual_model_execution=False,actual_target_execution=False,passed=not missing_opt and all(not r['missing']and not r['unexpected_debug_or_assert']for r in rows))
directory=B/'verified-read-namespace-authoring';directory.mkdir(exist_ok=True);epoch=len(list(directory.glob('*.json')))+1;(directory/(str(epoch).zfill(3)+'.json')).write_text(json.dumps(result,indent=2)+'\n')
if result['passed']:(B/'verified-read-namespace-audit.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(passed=result['passed'],rows=len(rows),missing=[dict(label=r['label'],missing=r['missing'],debug=r['unexpected_debug_or_assert'])for r in rows if r['missing']or r['unexpected_debug_or_assert']],missing_optimize=missing_opt),indent=2))
if not result['passed']:raise SystemExit(1)
