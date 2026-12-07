"""I model my selected live/alarm/identity bodies through real private pipes, never native children."""
import ast,builtins,copy,dis,functools,hashlib,importlib.util,io,json,os,sys,tempfile,types
from pathlib import Path
from contextlib import redirect_stdout
from unittest import mock
VIRTUAL='/__nanolang_clock_source_models_1349__'
ROUTES={'live':('check_native_live_control.py','live_fixture_control',921,'bind_negative_lifecycle',6),'alarm':('check_native_alarm_control.py','alarm_fixture_control',1284,'bind_alarm_lifecycle',21)}
class SourceProofError(RuntimeError):pass
def need(ok,label):
 if not ok:raise SourceProofError(label)
def sha(raw):return hashlib.sha256(raw).hexdigest()
def freeze(value):return json.loads(json.dumps(value,sort_keys=True,allow_nan=False))
class Data:
 def __init__(self,rows,raws):self.rows=copy.deepcopy(rows);self.raws=dict(raws);self.reads=[]
 def verified_bytes(self,name):
  need(type(name) is str and name in self.rows,'I refuse source-model data outside my selected96 files.')
  row=self.rows[name];raw=self.raws[name];need(type(raw) is bytes and len(raw)==row['bytes'] and sha(raw)==row['sha256'],'I refuse changed selected source-model data.')
  self.reads.append(dict(name=name,bytes=len(raw),sha256=sha(raw)));return raw
class Buffer:
 def __init__(self,owner,name,leaf,row,raw):self.owner=owner;self.name=name;self.leaf=leaf;self.row=row;self.raw=raw
 def create_module(self,spec):return None
 def exec_module(self,module):
  need(module.__name__==self.name and module.__file__==VIRTUAL+'/'+self.leaf,'I refuse a foreign source-module identity.')
  need(len(self.raw)==self.row['bytes'] and sha(self.raw)==self.row['sha256'],'I refuse changed source-model code before execution.')
  namespace=dict(vars(builtins));namespace['__import__']=self.owner.effects.import_guard
  module.__dict__.update(__builtins__=namespace,_bundle_data=self.owner.data)
  exec(compile(self.raw,module.__file__,'exec',dont_inherit=True,optimize=sys.flags.optimize),module.__dict__)
  record=dict(name=self.name,file=self.leaf,role=self.row['role'],bytes=len(self.raw),sha256=sha(self.raw),ordinal=len(self.owner.executed)+1);self.owner.executed.append(record);self.owner.instances.append(module);self.owner.module_pins[id(module)]=record
  candidates=[(name,fn) for name,fn in module.__dict__.items() if type(fn) is types.FunctionType]
  for name,cls in tuple(module.__dict__.items()):
   if type(cls) is type:
    candidates.extend((name+'.'+attr,fn) for attr,fn in cls.__dict__.items() if type(fn) is types.FunctionType)
  for name,fn in candidates:
   if fn.__globals__ is module.__dict__ and fn.__code__.co_filename==module.__file__:
    self.owner.code_pins[id(fn)]=dict(function=fn,code=fn.__code__,globals=module.__dict__,file=self.leaf,name=name)
  self.owner.effects.post_module(module,self.leaf)
class Loader:
 def __init__(self,source_map,raws,data,effects):
  self.map=source_map;self.raws=raws;self.data=data;self.effects=effects;self.executed=[];self.requests=[];self.modules=[];self.refusals=[];self.instances=[];self.module_pins={};self.code_pins={}
  self.keys={(r['requester'],r['line'],r['target']):r for r in source_map['runtime_request_keys']}
  self.require(len(self.keys)==len(source_map['runtime_request_keys'])==70 and len(source_map['files'])==42,'I require my closed source-model request map.')
 def require(self,ok,label):
  if not ok:self.refusals.append(label);raise SourceProofError(label)
 def make(self,name,path,key):
  self.require(type(name) is str and type(path) in (str,type(Path())),'I refuse an untyped source-model import.')
  path=os.fspath(path);self.require(path.startswith(VIRTUAL+'/') and path.count('/')==2,'I refuse a source-model path outside my virtual namespace.')
  leaf=path.rsplit('/',1)[1];self.require(key in self.keys and key[2]==leaf,'I refuse an unreviewed transitive source-model import.')
  row=self.keys[key];self.require(row=={**self.map['files'][leaf],**{k:row[k] for k in ('requester','line','target','selected_31')}},'I refuse divergent request and file pins.')
  raw=self.raws[leaf];self.require(type(raw) is bytes and len(raw)==row['bytes'] and sha(raw)==row['sha256'],'I refuse a changed source-model snapshot.')
  self.requests.append(dict(requester=key[0],line=key[1],target=leaf,sha256=sha(raw)))
  loader=Buffer(self,name,leaf,row,raw);spec=importlib.util.spec_from_loader(name,loader,origin=path);spec.has_location=True;return spec
 def spec(self,name,path,*args,**kwargs):
  self.require(not args and not kwargs,'I refuse a source-model import override.')
  caller=sys._getframe(1)
  try:
   file=caller.f_code.co_filename;self.require(file.startswith(VIRTUAL+'/'),'I refuse an unreviewed source-model importer.')
   return self.make(name,path,(file.rsplit('/',1)[1],caller.f_lineno,os.fspath(path).rsplit('/',1)[1]))
  finally:del caller
 def entry(self,leaf):
  spec=self.make('clock_adoption_'+leaf[:-3],VIRTUAL+'/'+leaf,('<trusted-source-worker>',0,leaf));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);self.modules.append(m);return m
class Proof:
 def __init__(self,module,route,effects,publications):
  self.publications=publications;self.module=module;self.n=module.n;self.route=route;self.effects=effects;_,self.function,self.line,self.binder_name,_=ROUTES[route];self.original=getattr(self.n,self.function);self.binder=getattr(self.n.io.protocol.checks,self.binder_name);self.command=self.n.io.OwnedFixture.command;self.calls=[];self.successes=[];self.binder_calls=[];self.commands=[];self.active=None
  original=self.command;proof=self
  @functools.wraps(original)
  def command(fixture,command,deadline_ns):
   a=proof.active
   if command=='q' and a is not None:
    local=proof.local();self.require(type(local) is int,'I require my actual producer finish local at q dispatch.')
    row=dict(call=a['token'],finish=local,deadline=deadline_ns);proof.commands.append(row)
    result=original(fixture,command,deadline_ns)
    writes=[w for w in fixture.stream.writes if w['command']=='q'];self.require(len(writes)==1,'I require one actual modeled q write.');row['write_before']=writes[0]['before_ns'];return result
   return original(fixture,command,deadline_ns)
  binder=self.binder
  @functools.wraps(binder)
  def bound(**kwargs):
   a=proof.active
   if a is not None:
    local=proof.local();proof.binder_calls.append(dict(call=a['token'],finish_local=local,arguments=freeze(kwargs)))
   return binder(**kwargs)
  publications.lease(self.n.io.OwnedFixture,'command',command,'clock-command-observer');publications.lease(self.n.io.protocol.checks,self.binder_name,bound,'clock-binder-observer')
  self.wrapper=self.wrap(self.original,'selected');publications.lease(self.n,self.function,self.wrapper,'clock-production-observer')
 def require(self,ok,message):
  if not ok:
   error=SourceProofError(message);owners=self.publications.owners;case=owners.current;token=owners.expectation
   expected=(case is not None and case['spec']['kind']=='q-write-substitution' and token is not None and not token['used'] and token['route']==case['route'] and token['ordinal']==case['ordinal'] and token['type'] is SourceProofError and token['message']==message and self.publications.active_assignment is not None and self.publications.active_assignment['row']['kind']=='q-write-substitution' and self.publications.active_assignment['row']['ordinal']==case['ordinal'])
   if not expected:owners.latch.capture(error,'clock-forwarding-proof',None if case is None else case['ordinal'])
   raise error
 def local(self):
  frame=sys._getframe(1)
  try:
   for _ in range(16):
    if frame is None:break
    if self.active is not None and frame.f_code is self.active['code']:return frame.f_locals.get('finish_request')
    frame=frame.f_back
   raise SourceProofError('I require my actual producer frame, without an inferred clock.')
  finally:del frame
 def wrap(self,body,variant):
  @functools.wraps(body)
  def call(*args,**kw):
   self.require(self.active is None and self.effects.active is None,'I refuse reentrant source proof.')
   self.effects.serial+=1;token=self.effects.serial;a=dict(token=token,code=body.__code__,finish_line=self.line,route=self.route,variant=variant);self.active=a;self.effects.active=a;success=False
   try:
    self.require(body.__globals__ is self.original.__globals__ is self.n.__dict__,'I require my producer model to observe the active run_case global patches.');value=body(*args,**kw);self.publications.forward(self.module,value)
    tags=[r for r in self.effects.clock_tags if r['call']==token];commands=[r for r in self.commands if r['call']==token];binders=[r for r in self.binder_calls if r['call']==token]
    self.require(len(tags)==len(commands)==len(binders)==1,'I require one actual capture, q dispatch and binder per successful producer call.')
    tag=tags[0];q=commands[0];binding=binders[0];t=tag['value'];reported=value['data']['finish_request_ns']
    self.require(type(t) is int and type(reported) is int and q['finish']==binding['finish_local']==binding['arguments']['finish_request_ns']==reported==t and q['deadline']==t+2_000_000_000,'I require my captured finish-request clock to pass unchanged through q, binder and returned data.')
    self.require(type(q['write_before']) is int and q['write_before']>t,'I require a distinct later internal q-write clock.')
    self.successes.append(dict(route=self.route,variant=variant,clock_tag=freeze(tag),q=freeze(q),binder=freeze(binding),returned_finish=reported,exact_source_capture_forwarded=True,source_host_authenticated=False));success=True;return value
   finally:
    self.calls.append(dict(route=self.route,variant=variant,call=token,success=success));self.active=None;self.effects.active=None
  return call
 def variant(self,raw):
  text=raw.decode();tree=ast.parse(text);node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==self.function)
  sites=[k.value for n in ast.walk(node) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and isinstance(n.func.value,ast.Name) and n.func.value.id=='data' and n.func.attr=='update' for k in n.keywords if k.arg=='finish_request_ns']
  self.require(len(sites)==1 and isinstance(sites[0],ast.Name) and sites[0].id=='finish_request','I require my one selected return-field expression.')
  value=sites[0];lines=text.splitlines(keepends=True);at=sum(len(l) for l in lines[:value.lineno-1])+value.col_offset;end=sum(len(l) for l in lines[:value.end_lineno-1])+value.end_col_offset;before=text[at:end];after="fixture.stream.writes[-1]['before_ns']";changed=text[:at]+after+text[end:]
  self.require(before=='finish_request' and changed[:at]+before+changed[at+len(after):]==text,'I require my exact reversible private return-field edit.')
  changed_tree=ast.parse(changed);function=next(n for n in changed_tree.body if isinstance(n,ast.FunctionDef) and n.name==self.function);single=ast.Module(body=[function],type_ignores=[])
  program=compile(single,VIRTUAL+'/native_controller.py','exec',dont_inherit=True,optimize=sys.flags.optimize);codes=[c for c in program.co_consts if isinstance(c,types.CodeType) and c.co_name==self.function];self.require(len(codes)==1,'I require one edited producer code object.');code=codes[0]
  self.require(code.co_freevars==self.original.__code__.co_freevars,'I retain my original producer closure shape.')
  variant=types.FunctionType(code,self.n.__dict__,self.function,self.original.__defaults__,self.original.__closure__);variant.__kwdefaults__=self.original.__kwdefaults__;variant.__annotations__=dict(self.original.__annotations__);variant.__qualname__=self.original.__qualname__
  names=set();pending=[code]
  while pending:
   current=pending.pop();names.update(i.argval for i in dis.get_instructions(current) if i.opname.startswith('LOAD_GLOBAL'));pending.extend(c for c in current.co_consts if isinstance(c,types.CodeType))
  def binding(fn,name):
   namespace=fn.__globals__;fallback=namespace['__builtins__'];fallback=fallback if type(fallback) is dict else vars(fallback)
   return namespace[name] if name in namespace else fallback[name]
  self.require(variant.__globals__ is self.original.__globals__ is self.n.__dict__ and all(binding(variant,n) is binding(self.original,n) for n in names),'I require every variant global to use my selected live module namespace.')
  return variant,dict(global_names=sorted(names),live_global_namespace_checked=True,route=self.route,source_sha256=sha(raw),variant_sha256=sha(changed.encode()),position_chars=at,before=before,after=after,inverse_checked=True,selected_candidate_edited=False)

MATRICES=(('live','check_native_live_control.py',6),('alarm','check_native_alarm_control.py',21),('identity','check_native_identity_controls.py',74))
ORDINARY=('live','wrong-parent','nonfatal','alarm')
CLOCK_MESSAGE='I require my captured finish-request clock to pass unchanged through q, binder and returned data.'

def omitted_variant(raw,original,route):
 text=raw.decode();tree=ast.parse(raw);function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==original.__name__)
 sites=[k.value for n in ast.walk(function) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and isinstance(n.func.value,ast.Name) and n.func.value.id=='data' and n.func.attr=='update' for k in n.keywords if k.arg=='owner_manifest_readback']
 sites += [n.value for n in ast.walk(function) if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Subscript) and isinstance(n.targets[0].value,ast.Name) and n.targets[0].value.id=='data' and isinstance(n.targets[0].slice,ast.Constant) and n.targets[0].slice.value=='owner_manifest_readback']
 need(len(sites)==1 and isinstance(sites[0],ast.Name) and sites[0].id=='publication_receipt','I require one actual retained receipt return expression.')
 node=sites[0];lines=raw.splitlines(keepends=True);at=sum(map(len,lines[:node.lineno-1]))+node.col_offset;end=sum(map(len,lines[:node.end_lineno-1]))+node.end_col_offset;before=raw[at:end];after=b'None';changed=raw[:at]+after+raw[end:]
 need(before==b'publication_receipt' and changed[:at]+before+changed[at+len(after):]==raw,'I require my exact reversible omitted-receipt edit.')
 node=next(n for n in ast.parse(changed).body if isinstance(n,ast.FunctionDef) and n.name==original.__name__);program=compile(ast.Module(body=[node],type_ignores=[]),VIRTUAL+'/native_controller.py','exec',dont_inherit=True,optimize=sys.flags.optimize);codes=[c for c in program.co_consts if type(c) is types.CodeType and c.co_name==original.__name__]
 need(len(codes)==1 and codes[0].co_freevars==original.__code__.co_freevars,'I require one original-shape omission function.')
 fn=types.FunctionType(codes[0],original.__globals__,original.__name__,original.__defaults__,original.__closure__);fn.__kwdefaults__=original.__kwdefaults__;fn.__annotations__=dict(original.__annotations__);fn.__qualname__=original.__qualname__
 names=set();pending=[fn.__code__]
 while pending:
  code=pending.pop();names.update(i.argval for i in dis.get_instructions(code) if i.opname.startswith('LOAD_GLOBAL'));pending.extend(c for c in code.co_consts if type(c) is types.CodeType)
 def binding(function,name):
  namespace=function.__globals__;fallback=namespace['__builtins__'];fallback=fallback if type(fallback) is dict else vars(fallback);return namespace[name] if name in namespace else fallback[name]
 need(fn.__globals__ is original.__globals__ and all(binding(fn,n) is binding(original,n) for n in names),'I require every omission global to remain in my live selected module.')
 return fn,dict(route=route,function=fn.__name__,source_sha256=sha(raw),variant_sha256=sha(changed),position_bytes=at,before=before.decode(),after='None',inverse_checked=True,global_names=sorted(names),live_global_namespace_checked=True,selected_candidate_edited=False)

def run(run):
 effect_module=run.module('effects.py','fourpub1352_effects');helper=run.module('owner_boundary_models.py','fourpub1352_models');binding_module=run.module('binding_models.py','fourpub1352_bindings');lease_module=run.module('source_lease_models.py','fourpub1352_leases');pub_module=run.module('publication_models.py','fourpub1352_publications');entry=run.module('selected_epoch.py','fourpub1352_current_entry');selection=entry.select();snapshots={str(Path(s.path).relative_to(Path.cwd())):s.raw for s in selection._snapshots}
 source_map=json.loads(run.raw('transitive-load-map.json'));adoption=json.loads(run.raw('adoption.json'));producer={n:snapshots[r['path']] for n,r in adoption['producer'].items()}
 run.check('current selected source model input pair',selection.summary['selected_files']==127 and selection.summary['producer_files']==97 and selection.summary['code_roles']==32 and selection.summary['reader_files']==20 and len(producer)==97)
 raws={}
 for name,row in source_map['files'].items():
  raw=run.path_raw(Path(row['path']));need(len(raw)==row['bytes'] and sha(raw)==row['sha256'],'I require my reviewed source-model file.')
  if row['role']!='external-trusted-test-peer':need(raw==producer[name],'I require selected producer bytes instead of a root-copy source.')
  raws[name]=raw
 data=Data(adoption['producer'],producer);original_spec=importlib.util.spec_from_file_location;old_temp=tempfile.tempdir;private=Path(os.environ['TMPDIR'])/'source-model-private';need(private.is_absolute() and private==private.resolve(),'I require canonical private source-model temporary storage.')
 table=json.loads(run.raw('source-case-table.json'))['cases'];bindings=json.loads(run.raw('runtime-effect-bindings.json'));source_sites=json.loads(run.raw('source-lease-sites.json'));proof_plan=json.loads(run.raw('source-proof-plan.json'))
 need(len(table)==113 and len(source_map['files'])==42 and len(source_map['runtime_request_keys'])==70,'I require my complete closed source plans.')
 for route,(_,function,line,_,_) in ROUTES.items():need(proof_plan['routes'][route]['function']==function and proof_plan['routes'][route]['finish_capture_line']==line,'I require the actual new source capture line, not a historical alarm line.')
 reports={};proofs={};variants=[];matrix_calls={};roots={};prefixes={};extra_counts={};partial={};result=None;effects=None;loader=None;owners=None;publications=None;inert_controls=[]
 control_helper=run.module('helper_controls.py','fourpub1352_helper_controls');codec_helper=run.module('codec_controls.py','fourpub1352_codec_controls');lease_helper=run.module('lease_controls.py','fourpub1352_lease_controls');storage_helper=run.module('storage_controls.py','fourpub1352_storage_controls');focused_helper=run.module('focused_controls.py','fourpub1352_focused_controls');control_fixtures={};control_root=Path(os.environ['TMPDIR'])/'helper-control-private';need(control_root.is_absolute() and control_root==control_root.resolve(),'I require canonical helper-control storage.');control_root.mkdir(exist_ok=False)
 channel_control_rows=control_helper.channel_controls(run,control_root);proof_control_rows=control_helper.proof_controls(run,helper,pub_module,sys.modules[__name__]);codec_control_rows=codec_helper.run(run,pub_module);lease_control_rows=lease_helper.run(run,helper,pub_module,lease_module,binding_module,control_helper,fixtures=control_fixtures);storage_control_rows=storage_helper.run(run,control_root,control_helper);focused_control_rows=focused_helper.run(run,control_fixtures,helper,pub_module,lease_module,binding_module,effect_module,control_helper)
 def root_for(route):return roots['identity' if route in ('wrong-parent','nonfatal') else route]
 def nonblob_state():
  return frozen_state(dict(kind='fourpub1352_source_body_models',complete=False,original_matrices=reports,original_cases=matrix_calls,original_prefix_sha256=prefixes,extra_append_counts=extra_counts,original_prefix_observations={r:freeze(m.results) for r,m in roots.items()},proofs={r:dict(calls=p.calls,successful_forwarding=p.successes) for r,p in proofs.items()},source_variants=variants,source_requests=[] if loader is None else loader.requests,source_import_refusals=[] if loader is None else loader.refusals,source_executions=[] if loader is None else loader.executed,selected_data_reads=data.reads,owner_boundary=None if owners is None else owners.snapshot(),publication=None if publications is None else dict(cases=publications.cases,stable=publications.stable_projection(),leases=publications.leases,guards=publications.guards,controls=publications.controls,zlib_version=pub_module.zlib.ZLIB_VERSION,zlib_runtime_version=pub_module.zlib.ZLIB_RUNTIME_VERSION,document_reaches=publications.document_reaches,assignments=publications.assignments),source_leases=[] if effects is None else effects.source_leases.receipts,inert_binding_controls=inert_controls,diagnostic_channel_controls=channel_control_rows,proof_latch_controls=proof_control_rows,codec_guard_controls=codec_control_rows,source_lease_controls=lease_control_rows,storage_admission_controls=storage_control_rows,focused_controls=focused_control_rows,effects=None if effects is None else dict(blocked=effects.blocked,secondary_errors=effects.secondary_errors,safe_tests=effects.safe_tests,safe_refusals=effects.safe_refusals,clock_tags=effects.clock_tags,model_rebinds=effects.model_rebinds,audit_synthetic_refusals=effects.audit_tests,clock_calls=effects.clock_calls,wrapped_clock_classes=len(effects.clock_classes),guard_registered=effects.events==['guard_registered']),exit_enforcement_completed=False,exit_enforcement_markers=dict(owned_fds_restored=False,threads_signals_restored=False,final_guard_bindings_checked=False),exit_marker_interpretation='I report invariants enforced by successful Effects.__exit__, not independent measurements.',prepared_context_stubbed=True,native_execution=False,source_host_authenticated=False,clock_authenticated=False,independent_full_reader_checked=False,whole_main_approved=False,release_accepted=False))
 def snapshot_before_exit():
  try:
   value=nonblob_state();publications.account();value['publication_blobs']=publications.blobs.snapshot();return value
  except BaseException as error:
   owners.latch.capture(error,'partial-snapshot');return dict(complete=False,owner_boundary=dict(latch=owners.latch.snapshot()),snapshot_failed=True)
 with run.diagnostic_channel() as channel:
  private.mkdir(exist_ok=False);owners=helper.Models(table,source_map['files']['controller_owner.py']['sha256'])
  try:
   effects=effect_module.Effects(private,bindings['critical_model_leases'],owners,source_sites,binding_module,lease_module);channel.bind_fence(effects);loader=Loader(source_map,raws,data,effects);owners.attach(loader);publications=pub_module.Publications(owners,loader,helper.QueueView);owners.publications=publications;publications.bind_budget(nonblob_state)
   tempfile.tempdir=str(private)
   with effects:
    primary=None
    try:
     effects.safe_rehearsal();owners.environment_baseline();importlib.util.spec_from_file_location=loader.spec
     try:
      observer=loader.entry('observer_run.py');owners.observer_module=observer;publications.install_observer_guard(observer)
      for group,file,cases in MATRICES:
       owners.latch.check('route-entry');module=loader.entry(file);roots[group]=module;ctx=publications.install(module)
       if not owners.synthetic_done:
        owners.selftests(module.w.Queue);inert_controls.extend(binding_module.selftests());publications.selftests()
       if group in ROUTES:
        proof=Proof(module,group,effects,publications);proofs[group]=proof
       else:
        original=ctx['originals']['identity_fixture_control']
        @functools.wraps(original)
        def identity_forward(*a,_body=original,_module=module,**kw):return publications.forward(_module,_body(*a,**kw))
        publications.lease(module.n,'identity_fixture_control',identity_forward,'identity-production-observer')
       original_case=module.run_case;audited=owners.wrap_case(module,group,original_case);calls=[]
       @functools.wraps(original_case)
       def counted(*a,_fn=audited,_calls=calls,**kw):_calls.append(freeze(dict(args=a,kwargs=kw)));return _fn(*a,**kw)
       publications.lease(module,'run_case',counted,'original-matrix-wrapper');out=io.StringIO()
       with redirect_stdout(out):main_result=module.main()
       owners.latch.check('original-main-end');need(main_result is None,'I require my unchanged original matrix entry result.');report=freeze(json.loads(out.getvalue()));controls=freeze(module.results)
       need(len(calls)==cases and report['count']==len(report['controls'])==len(controls) and report['controls']==controls and report['native_execution'] is False and report['release_accepted'] is False and all(c['passed'] is True for c in controls),'I require every original source case and assertion before extra cases.')
       reports[group]=report;matrix_calls[group]=freeze(calls);prefix=tuple(json.dumps(row,sort_keys=True,allow_nan=False).encode() for row in controls);prefixes[group]=[sha(row) for row in prefix]
       if group in ROUTES:
        before_calls=len(proof.calls);before_successes=len(proof.successes);module.run_case();owners.latch.check('nearby-positive-end')
        need(len(proof.calls)==before_calls+1 and len(proof.successes)==before_successes+1,'I require my nearby positive through the original clock source.')
        variant,edit=proof.variant(raws['native_controller.py']);installed=proof.wrap(variant,'q-write-substitution');error=None
        with publications.scoped_assignment(module,group,'q-write-substitution',installed,variant):
         with owners.expected_variant(group,SourceProofError,CLOCK_MESSAGE):
          try:module.run_case()
          except Exception as caught:error=caught
        owners.latch.check('q-variant-catch');need(type(error) is SourceProofError and error.args==(CLOCK_MESSAGE,),'I require only my original q-forwarding assertion to refuse.')
        variants.append(dict(kind='q-write-substitution',**edit,refusal_type=type(error).__name__,refusal=str(error)))
      for route in ORDINARY:
       module=root_for(route);ctx=publications.contexts[id(module.n)];name=pub_module.ROUTE_FUNCTION[route];original=ctx['originals'][name];body,edit=omitted_variant(raws['native_controller.py'],original,route)
       installed=proofs[route].wrap(body,'omitted-receipt') if route in ROUTES else (lambda *a,_body=body,_module=module,**kw:publications.forward(_module,_body(*a,**kw)))
       error=None;spec=table[len(owners.cases)]
       with publications.scoped_assignment(module,route,'omitted-receipt',installed,body):
        with owners.expected_variant(route,pub_module.ProofError,pub_module.FORWARD_MESSAGE):
         try:module.run_case(*spec['args'],**spec['kwargs'])
         except Exception as caught:error=caught
       owners.latch.check('omission-catch');need(type(error) is pub_module.ProofError and error.args==(pub_module.FORWARD_MESSAGE,),'I require only my actual retained-pair forwarding assertion to refuse.')
       variants.append(dict(kind='omitted-receipt',**edit,refusal_type=type(error).__name__,refusal=str(error)))
      for route in ORDINARY:
       module=root_for(route);ctx=publications.contexts[id(module.n)];name=pub_module.ROUTE_FUNCTION[route];original=ctx['originals'][name];error=None;spec=table[len(owners.cases)]
       with publications.scoped_assignment(module,route,'post-public-retained-refusal',original,original):
        with owners.expected_variant(route,RuntimeError,pub_module.STRICT_MESSAGE):
         try:module.run_case(*spec['args'],**spec['kwargs'])
         except Exception as caught:error=caught
       owners.latch.check('strict-negative-catch');need(type(error) is RuntimeError and error.args==(pub_module.STRICT_MESSAGE,),'I require the exact real strict-retained refusal.')
      for group,module in roots.items():
       prefix=prefixes[group];need([sha(json.dumps(row,sort_keys=True,allow_nan=False).encode()) for row in module.results[:len(prefix)]]==prefix,'I preserve every original assertion prefix byte.')
       extra_counts[group]=len(module.results)-len(prefix)
      owners.done();need(len(publications.assignments)==10 and all(row['entered'] and row['restored'] for row in publications.assignments) and publications.active_assignment is None,'I require all ten one-case assignment scopes restored.');need(len(variants)==6 and sum(len(c) for c in matrix_calls.values())==101,'I require all original cases and distinct private variants.')
      need(not effects.blocked and not loader.refusals and not effects.patch_sites and not effects.source_patch_sites and not effects.source_leases.stack and not publications.document_reaches and all(not s for s in effects.leases.values()) and len(effects.audit_tests)==11,'I require the exact restored effect/source scopes.')
     finally:importlib.util.spec_from_file_location=original_spec
    except BaseException as error:
     primary=error
     if owners.latch.first is None:owners.latch.capture(error,'source-worker')
     owners.latch.note(error);raise
    finally:
     try:publications.close(primary)
     finally:partial=snapshot_before_exit()
   owners.latch.check('after-fence');need(effects.phase=='closed' and not effects.secondary_errors,'I require my successful effect-fence exit.')
   result=partial;need(not result.get('snapshot_failed'),'I require my full bounded source receipt.');result['complete']=True;result['exit_enforcement_completed']=True
   result['exit_enforcement_markers']=dict(owned_fds_restored=True,threads_signals_restored=True,final_guard_bindings_checked=True)
   result['exit_marker_interpretation']='I report invariants enforced by successful Effects.__exit__, not independent measurements.'
  except BaseException as error:
   if owners.latch.first is None:owners.latch.capture(error,'construction-or-fence-exit')
   run.first_failure=freeze(owners.latch.first);partial.update(complete=False,first_failure=run.first_failure,propagated_error_type=type(error).__name__)
   try:channel.write(partial)
   except BaseException as secondary:
    try:error.add_note('I also fail my bounded source diagnostic: '+type(secondary).__name__)
    except BaseException:pass
   owners.latch.note(error);raise
  finally:tempfile.tempdir=old_temp
  channel.write(result);return result

def frozen_state(value):return freeze(value)
