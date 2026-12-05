"""I check my closed entry suite as source; I execute no observer action."""
import ast
import hashlib
import json
from pathlib import Path

SUITE='''bundle.call_owned_stage(state.admit_roles)
bundle.call_owned_stage(state.load_controller)
bundle.call_owned_stage(state.prerequisites)
bundle.call_owned_stage(state.admit_inputs)
bundle.call_owned_stage(state.parent)
bundle.call_owned_stage(state.construct_run)
state.result = state.run.execute(archive=state.archive, metadata=state.metadata, job=state.job)
bundle.call_owned_stage(state.finish)
bundle.call_owned_stage(state.ready)
'''
PRELUDE='''root=Path(__file__).parent
bootstrap,manifest,snapshot=_load_bootstrap(root,options)
kinds['fatal']=(bootstrap.FatalBoundaryFailure,)
bundle=bootstrap.VerifiedBundle(root,options['manifest'],options['manifest_sha256'])
state=_Entry(bundle,bootstrap,options,kinds,manifest,snapshot)
'''
BOOTSTRAP='''def _load_bootstrap(root,options):
    manifest=_initial_snapshot(options['manifest'],MAX_API)
    require(_sha(manifest[0])==options['manifest_sha256'])
    path=root/'observer_bootstrap.py';snapshot=_initial_snapshot(str(path),MAX_API)
    require(_sha(snapshot[0])==options['bootstrap_sha256'])
    module=types.ModuleType('trusted_observer_bootstrap');module.__file__=str(path);module.__package__=None
    raw=snapshot[0]
    exec(compile(raw,str(path),'exec',dont_inherit=True,optimize=0),module.__dict__)
    return module,manifest,snapshot
'''
CONSTRUCT='''def construct_run(self):
    self.run_module=self.bundle.load('verified_entry_run','observer_run.py')
    self.run=self.run_module.FixedRun(self.bundle,self.core)
    require(type(self.run) is self.run_module.FixedRun)
'''
STAGES=('admit_roles','load_controller','prerequisites','admit_inputs','parent','construct_run','finish','ready')
EXPECTED=ast.dump(ast.parse(SUITE),include_attributes=False)


class ShapeRefusal(ValueError):pass


def require(value):
    if not value:raise ShapeRefusal('I refuse a changed trusted entry source boundary.')


def suite_shape(body):
    require(ast.dump(ast.Module(body=body,type_ignores=[]),include_attributes=False)==EXPECTED)


def check_source(raw):
    tree=ast.parse(raw)
    entries=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_execute']
    states=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='_Entry']
    require(len(entries)==len(states)==1)
    entry=entries[0];state=states[0]
    require(not state.bases and not state.keywords and not state.decorator_list)
    require(all(isinstance(n,ast.FunctionDef) for n in state.body))
    names=[n.name for n in state.body];require(len(names)==len(set(names)) and set(STAGES)<=set(names))
    for method in state.body:
        require(not method.decorator_list and (not method.name.startswith('__') or method.name=='__init__'))
        if method.name in STAGES:
            for n in ast.walk(method):
                require(n is method or not isinstance(n,(ast.Yield,ast.YieldFrom,ast.Await,ast.FunctionDef,ast.AsyncFunctionDef,ast.Lambda,ast.Global,ast.Nonlocal)))
                if isinstance(n,ast.Return):require(n.value is None or isinstance(n.value,ast.Constant) and n.value.value is None)
    contexts=[(i,n) for i,n in enumerate(entry.body) if isinstance(n,ast.With)]
    require(len(contexts)==1)
    index,context=contexts[0]
    require(len(context.items)==1 and isinstance(context.items[0].context_expr,ast.Name) and
        context.items[0].context_expr.id=='bundle' and context.items[0].optional_vars is None)
    suite_shape(context.body)
    require(ast.dump(ast.Module(body=entry.body[:index],type_ignores=[]),include_attributes=False)==
        ast.dump(ast.parse(PRELUDE),include_attributes=False))
    require(len([n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='_Entry'])==1)
    construct=[n for n in state.body if n.name=='construct_run']
    require(len(construct)==1 and ast.dump(construct[0],include_attributes=False)==ast.dump(ast.parse(CONSTRUCT).body[0],include_attributes=False))
    bootstrap=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_load_bootstrap']
    require(len(bootstrap)==1 and ast.dump(bootstrap[0],include_attributes=False)==ast.dump(ast.parse(BOOTSTRAP).body[0],include_attributes=False))
    for method in state.body:
        for call in (n for n in ast.walk(method) if isinstance(n,ast.Call)):
            require(not any(isinstance(n,ast.Name) and n.id=='self' for n in [*call.args,*[k.value for k in call.keywords]]))
    require(len(entry.body)==index+2 and isinstance(entry.body[-1],ast.Return) and
        isinstance(entry.body[-1].value,ast.Constant) and type(entry.body[-1].value.value) is int and entry.body[-1].value.value==0)
    calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id in ('exec','compile')]
    require(len(calls)==2 and len([n for n in calls if n.func.id=='exec'])==1 and
        len([n for n in calls if n.func.id=='compile'])==1)
    base=Path(__file__).resolve().parent
    run_tree=ast.parse((base/'observer_run.py').read_bytes())
    phase_tree=ast.parse((base/'phase_window.py').read_bytes())
    def literal_assignment(nodes,name):
        values=[n.value for n in nodes if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in n.targets)]
        require(len(values)==1);return ast.literal_eval(values[0])
    labels=literal_assignment(run_tree.body,'LABELS');entry_labels=literal_assignment(tree.body,'STAGES')
    require(type(labels) is tuple and labels==entry_labels)
    envelopes=[n.value for n in ast.walk(run_tree) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='envelope' for t in n.targets)]
    require(len(envelopes)==1 and isinstance(envelopes[0],ast.Call))
    mapping=envelopes[0].args[0];require(isinstance(mapping,ast.Call) and isinstance(mapping.func,ast.Name) and mapping.func.id=='dict')
    keys={k.arg for k in mapping.keywords if k.arg is not None}|set(literal_assignment(phase_tree.body,'FALSE_CLAIMS'))
    finish=next(n for n in state.body if n.name=='finish')
    required={n.slice.value for n in ast.walk(finish) if isinstance(n,ast.Subscript) and isinstance(n.value,ast.Name) and
        n.value.id=='e' and isinstance(n.slice,ast.Constant) and type(n.slice.value) is str}
    require(required<=keys)
    false_fields={'whole_main_approved','independent_full_reader_checked','retained_bootstrap_bytes_bound_to_executing_bootstrap','descriptive_raw_report_valid'}
    require(false_fields<=keys)
    return dict(actual_run_labels_match_entry=True,actual_envelope_has_entry_required_keys=True,
        exec_pin_scope='direct Name calls plus complete loader AST; I do not scan reflective aliases',
        suite_sha256=hashlib.sha256(EXPECTED.encode()).hexdigest(),entry_stage_count=len(STAGES),single_unwrapped_execute=True,
        bootstrap_loader_ast_sha256=hashlib.sha256(ast.dump(bootstrap[0],include_attributes=False).encode()).hexdigest(),
        entry_exec_compile_ast_sha256=hashlib.sha256(ast.dump(next(n for n in calls if n.func.id=='exec'),include_attributes=False).encode()).hexdigest(),
        bootstrap_manifest_hash_before_compile=True)


def self_test():
    body=ast.parse(SUITE).body;suite_shape(body);count=1
    rejected={
        'Compare':'state.result == state.result',
        'BoolOp':'state.result and state.result',
        'IfExp':'state.result if state.result else None',
        'Subscript':'state.result[0]',
        'JoinedStr':'f"{state.result}"',
        'ListComp':'[x for x in state.result]',
        'SetComp':'{x for x in state.result}',
        'DictComp':'{x:x for x in state.result}',
        'GeneratorExp':'(x for x in state.result)',
        'AugAssign':'state.result += 1',
        'Delete':'del state.result',
        'Await':'await state.result',
        'Yield':'yield state.result',
        'Starred':'state.result = [*state.result]',
        'Lambda':'lambda: state.result',
        'For':'for x in state.result: pass',
        'If':'if state.result: pass',
        'ArbitraryAttribute':'state.result.property',
        'ArbitraryCall':'state.result()',
        'ExtraWith':'with state.result: pass',
        'Unpack':'a,b = state.result',
        'FormattedCall':'str(state.result)',
    }
    for label,text in rejected.items():
        changed=[*body[:-1],*ast.parse(text).body,body[-1]]
        try:suite_shape(changed)
        except ShapeRefusal:count+=1
        else:raise RuntimeError('I miss my suite refusal: '+label)
    for changed in (body[:-1],list(reversed(body)),[*body,body[0]],body[:6]+body[7:]):
        try:suite_shape(changed)
        except ShapeRefusal:count+=1
        else:raise RuntimeError('I miss my exact suite order refusal.')
    return count


def source_mutations(raw):
    text=raw.decode();count=0
    changes=[
        ("bundle.call_owned_stage(state.ready)","bundle.call_owned_stage(state.finish)"),
        ("state.run.execute(archive=state.archive, metadata=state.metadata, job=state.job)","state.run.execute(archive=state.archive, metadata=state.metadata, job=state.job, retry=True)"),
        ("state=_Entry(bundle,bootstrap,options,kinds,manifest,snapshot)","state=foreign_state(bundle)"),
        ("bundle=bootstrap.VerifiedBundle(root,options['manifest'],options['manifest_sha256'])","bundle=foreign_bundle(root)"),
        ("self.run=self.run_module.FixedRun(self.bundle,self.core)","self.run=foreign_run(self.bundle,self.core)"),
        ("class _Entry:","class _Entry(ForeignBase):"),
        ("    def admit_roles(self):","    @property\n    def admit_roles(self):"),
        ("    def admit_roles(self):","    def __getattr__(self,name): return None\n    def admit_roles(self):"),
        ("    def admit_roles(self):","    def admit_roles(self):\n        return 1"),
        ("    def admit_roles(self):","    def admit_roles(self):\n        yield None"),
        ("    def admit_roles(self):","    def admit_roles(self):\n        def nested(): return None"),
        ("    def admit_roles(self):","    async def admit_roles(self):"),
        ("'exec',dont_inherit=True,optimize=0","'exec',dont_inherit=True,optimize=1"),
        ("raw=snapshot[0]","raw=path.read_bytes()"),
        ("require(_sha(manifest[0])==options['manifest_sha256'])","require(True)"),
        ("    return 0\n\n\ndef main","    diagnostic()\n    return 0\n\n\ndef main"),
    ]
    for old,new in changes:
        require(old in text)
        try:check_source(text.replace(old,new,1).encode())
        except ShapeRefusal:count+=1
        else:raise RuntimeError('I miss my entry source mutation refusal.')
    return count


if __name__=='__main__':
    count=self_test();path=Path(__file__).with_name('observer_entry.py')
    result=dict(kind='trusted_entry_suite_source_controls',count=count,negative_fixtures=26,
        actual_entry_exists=path.exists(),actual_entry_checked=False,native_execution=False,
        whole_main_approved=False,release_accepted=False)
    if path.exists():
        raw=path.read_bytes();result.update(check_source(raw),actual_entry_checked=True)
        extra=source_mutations(raw);result['source_mutations']=extra;result['count']+=extra+1
    print(json.dumps(result,indent=2))
