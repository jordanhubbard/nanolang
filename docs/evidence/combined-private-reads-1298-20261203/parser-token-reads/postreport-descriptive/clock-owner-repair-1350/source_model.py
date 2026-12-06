"""I model my selected live/alarm bodies through real private pipes, never native children."""
import ast,builtins,copy,dis,functools,hashlib,importlib.util,io,json,os,sys,tempfile,types
from pathlib import Path
from contextlib import redirect_stdout
from unittest import mock
VIRTUAL='/__nanolang_clock_source_models_1349__'
ROUTES={'live':('check_native_live_control.py','live_fixture_control',919,'bind_negative_lifecycle',6),'alarm':('check_native_alarm_control.py','alarm_fixture_control',1277,'bind_alarm_lifecycle',21)}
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
  self.owner.effects.post_module(module,self.leaf)
class Loader:
 def __init__(self,source_map,raws,data,effects):
  self.map=source_map;self.raws=raws;self.data=data;self.effects=effects;self.executed=[];self.requests=[];self.modules=[];self.refusals=[];self.instances=[];self.module_pins={}
  self.keys={(r['requester'],r['line'],r['target']):r for r in source_map['runtime_request_keys']}
  self.require(len(self.keys)==len(source_map['runtime_request_keys'])==62 and len(source_map['files'])==40,'I require my closed source-model request map.')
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
 def __init__(self,module,route,effects):
  self.module=module;self.n=module.n;self.route=route;self.effects=effects;_,self.function,self.line,self.binder_name,_=ROUTES[route];self.original=getattr(self.n,self.function);self.binder=getattr(self.n.io.protocol.checks,self.binder_name);self.command=self.n.io.OwnedFixture.command;self.calls=[];self.successes=[];self.binder_calls=[];self.commands=[];self.active=None
  original=self.command;proof=self
  @functools.wraps(original)
  def command(fixture,command,deadline_ns):
   a=proof.active
   if command=='q' and a is not None:
    local=proof.local();need(type(local) is int,'I require my actual producer finish local at q dispatch.')
    row=dict(call=a['token'],finish=local,deadline=deadline_ns);proof.commands.append(row)
    result=original(fixture,command,deadline_ns)
    writes=[w for w in fixture.stream.writes if w['command']=='q'];need(len(writes)==1,'I require one actual modeled q write.');row['write_before']=writes[0]['before_ns'];return result
   return original(fixture,command,deadline_ns)
  binder=self.binder
  @functools.wraps(binder)
  def bound(**kwargs):
   a=proof.active
   if a is not None:
    local=proof.local();proof.binder_calls.append(dict(call=a['token'],finish_local=local,arguments=freeze(kwargs)))
   return binder(**kwargs)
  self.n.io.OwnedFixture.command=command;setattr(self.n.io.protocol.checks,self.binder_name,bound)
  setattr(self.n,self.function,self.wrap(self.original,'selected'))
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
   need(self.active is None and self.effects.active is None,'I refuse reentrant source proof.')
   self.effects.serial+=1;token=self.effects.serial;a=dict(token=token,code=body.__code__,finish_line=self.line,route=self.route,variant=variant);self.active=a;self.effects.active=a;success=False
   try:
    need(body.__globals__ is self.original.__globals__ is self.n.__dict__,'I require my producer model to observe the active run_case global patches.');value=body(*args,**kw)
    tags=[r for r in self.effects.clock_tags if r['call']==token];commands=[r for r in self.commands if r['call']==token];binders=[r for r in self.binder_calls if r['call']==token]
    need(len(tags)==len(commands)==len(binders)==1,'I require one actual capture, q dispatch and binder per successful producer call.')
    tag=tags[0];q=commands[0];binding=binders[0];t=tag['value'];reported=value['data']['finish_request_ns']
    need(type(t) is int and type(reported) is int and q['finish']==binding['finish_local']==binding['arguments']['finish_request_ns']==reported==t and q['deadline']==t+2_000_000_000,'I require my captured finish-request clock to pass unchanged through q, binder and returned data.')
    need(type(q['write_before']) is int and q['write_before']>t,'I require a distinct later internal q-write clock.')
    self.successes.append(dict(route=self.route,variant=variant,clock_tag=freeze(tag),q=freeze(q),binder=freeze(binding),returned_finish=reported,exact_source_capture_forwarded=True,source_host_authenticated=False));success=True;return value
   finally:
    self.calls.append(dict(route=self.route,variant=variant,call=token,success=success));self.active=None;self.effects.active=None
  return call
 def variant(self,raw):
  text=raw.decode();tree=ast.parse(text);node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==self.function)
  sites=[k.value for n in ast.walk(node) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and isinstance(n.func.value,ast.Name) and n.func.value.id=='data' and n.func.attr=='update' for k in n.keywords if k.arg=='finish_request_ns']
  need(len(sites)==1 and isinstance(sites[0],ast.Name) and sites[0].id=='finish_request','I require my one selected return-field expression.')
  value=sites[0];lines=text.splitlines(keepends=True);at=sum(len(l) for l in lines[:value.lineno-1])+value.col_offset;end=sum(len(l) for l in lines[:value.end_lineno-1])+value.end_col_offset;before=text[at:end];after="fixture.stream.writes[-1]['before_ns']";changed=text[:at]+after+text[end:]
  need(before=='finish_request' and changed[:at]+before+changed[at+len(after):]==text,'I require my exact reversible private return-field edit.')
  changed_tree=ast.parse(changed);function=next(n for n in changed_tree.body if isinstance(n,ast.FunctionDef) and n.name==self.function);single=ast.Module(body=[function],type_ignores=[])
  program=compile(single,VIRTUAL+'/native_controller.py','exec',dont_inherit=True,optimize=sys.flags.optimize);codes=[c for c in program.co_consts if isinstance(c,types.CodeType) and c.co_name==self.function];need(len(codes)==1,'I require one edited producer code object.');code=codes[0]
  need(code.co_freevars==self.original.__code__.co_freevars,'I retain my original producer closure shape.')
  variant=types.FunctionType(code,self.n.__dict__,self.function,self.original.__defaults__,self.original.__closure__);variant.__kwdefaults__=self.original.__kwdefaults__;variant.__annotations__=dict(self.original.__annotations__);variant.__qualname__=self.original.__qualname__
  names=set();pending=[code]
  while pending:
   current=pending.pop();names.update(i.argval for i in dis.get_instructions(current) if i.opname.startswith('LOAD_GLOBAL'));pending.extend(c for c in current.co_consts if isinstance(c,types.CodeType))
  def binding(fn,name):
   namespace=fn.__globals__;fallback=namespace['__builtins__'];fallback=fallback if type(fallback) is dict else vars(fallback)
   return namespace[name] if name in namespace else fallback[name]
  need(variant.__globals__ is self.original.__globals__ is self.n.__dict__ and all(binding(variant,n) is binding(self.original,n) for n in names),'I require every variant global to use my selected live module namespace.')
  return variant,dict(global_names=sorted(names),live_global_namespace_checked=True,route=self.route,source_sha256=sha(raw),variant_sha256=sha(changed.encode()),position_chars=at,before=before,after=after,inverse_checked=True,selected_candidate_edited=False)
def run(run):
 effect_module=run.module('effects.py','owner1350_effects');helper=run.module('owner_boundary_models.py','owner1350_models');entry=run.module('selected_epoch.py','owner1350_current_entry');selection=entry.select();snapshots={str(Path(s.path).relative_to(Path.cwd())):s.raw for s in selection._snapshots}
 source_map=json.loads(run.raw('transitive-load-map.json'));adoption=json.loads(run.raw('adoption.json'));producer={n:snapshots[r['path']] for n,r in adoption['producer'].items()}
 run.check('current selected source model input pair',selection.summary['selected_files']==125 and selection.summary['producer_files']==96 and selection.summary['code_roles']==31 and selection.summary['reader_files']==19 and len(producer)==96)
 raws={}
 for name,row in source_map['files'].items():
  raw=run.path_raw(Path(row['path']));need(len(raw)==row['bytes'] and sha(raw)==row['sha256'],'I require my reviewed source-model file.')
  if row['role']!='external-trusted-test-peer':need(raw==producer[name],'I require selected producer bytes instead of a root-copy source.')
  raws[name]=raw
 data=Data(adoption['producer'],producer);original_spec=importlib.util.spec_from_file_location;old_temp=tempfile.tempdir;private=Path(os.environ['TMPDIR'])/'source-model-private';need(private.is_absolute() and private==private.resolve(),'I require canonical private source-model temporary storage.');private.mkdir(exist_ok=False)
 table=json.loads(run.raw('owner-case-table.json'))['cases'];owners=helper.Models(table,source_map['files']['controller_owner.py']['sha256']);bindings=json.loads(run.raw('runtime-effect-bindings.json'));channel=run.diagnostic_channel();effects=effect_module.Effects(private,bindings['critical_model_leases'],owners);loader=Loader(source_map,raws,data,effects);owners.attach(loader)
 reports={};proofs={};variants=[];matrix_calls={};roots={};prefixes={};extra_counts={};partial={};message='I require my captured finish-request clock to pass unchanged through q, binder and returned data.'
 def primitive_state():
  return frozen_state(dict(original_matrices=reports,original_cases=matrix_calls,original_prefixes={r:freeze(m.results) for r,m in roots.items()},proofs={r:dict(calls=p.calls,successful_forwarding=p.successes) for r,p in proofs.items()},source_variants=variants,source_requests=loader.requests,source_import_refusals=loader.refusals,source_executions=loader.executed,selected_data_reads=data.reads,owner_boundary=owners.snapshot(),effect_before_teardown=dict(blocked=effects.blocked,secondary=effects.secondary_errors,safe_tests=effects.safe_tests,safe_refusals=effects.safe_refusals,clock_tags=effects.clock_tags)))
 def snapshot_before_exit():
  try:return primitive_state()
  except BaseException as error:
   owners.latch.capture(error,'partial-snapshot');return dict(owner_boundary=dict(latch=owners.latch.snapshot()),snapshot_failed=True)
 try:
  tempfile.tempdir=str(private)
  with effects:
   try:
    effects.safe_rehearsal();owners.environment_baseline();importlib.util.spec_from_file_location=loader.spec
    try:
     for route,(file,function,line,binder,cases) in ROUTES.items():
      owners.latch.check('route-entry');module=loader.entry(file);roots[route]=module
      if not owners.synthetic_done:owners.selftests(module.w.Queue)
      proof=Proof(module,route,effects);proofs[route]=proof;original_case=module.run_case;audited=owners.wrap_case(module,route,original_case);calls=[]
      @functools.wraps(original_case)
      def counted(*a,_fn=audited,_calls=calls,**kw):_calls.append(freeze(dict(args=a,kwargs=kw)));return _fn(*a,**kw)
      module.run_case=counted;out=io.StringIO()
      with redirect_stdout(out):result=module.main()
      owners.latch.check('original-main-end');need(result is None,'I require my unchanged original matrix entry result.');report=freeze(json.loads(out.getvalue()));controls=freeze(module.results)
      need(len(calls)==cases and report['count']==len(report['controls'])==len(controls) and report['controls']==controls and report['native_execution'] is False and report['release_accepted'] is False,'I require every original matrix case/assertion before extra tests.')
      need(all(c['passed'] is True for c in controls),'I require my original matrix assertions.');reports[route]=report;matrix_calls[route]=freeze(calls);prefix=tuple(json.dumps(row,sort_keys=True,allow_nan=False).encode() for row in controls);prefixes[route]=[sha(row) for row in prefix]
      baseline_calls=len(proof.calls);baseline_successes=len(proof.successes);module.run_case();owners.latch.check('nearby-positive-end')
      need(len(proof.calls)==baseline_calls+1 and len(proof.successes)==baseline_successes+1,'I require my nearby positive through the tagged original source body.')
      variant,edit=proof.variant(raws['native_controller.py']);setattr(proof.n,function,proof.wrap(variant,'q-write-substitution'));error=None
      try:
       with owners.expected_variant(route,SourceProofError,message):
        try:module.run_case()
        except Exception as caught:error=caught
      finally:setattr(proof.n,function,proof.wrap(proof.original,'selected'))
      owners.latch.check('variant-catch');need(type(error) is SourceProofError and error.args==(message,),'I require the field variant to fail only my forwarding assertion.')
      variants.append(dict(**edit,refusal_type=type(error).__name__,refusal=str(error),failed_only_new_forwarding_assertion=True))
      need(tuple(json.dumps(row,sort_keys=True,allow_nan=False).encode() for row in module.results[:len(prefix)])==prefix and len(module.results)>len(prefix),'I preserve my original report prefix and separate extra appends.')
      extra_counts[route]=len(module.results)-len(prefix);need(len(calls)==cases+2,'I retain original plus two extra case calls.');owners.latch.check('route-end')
     owners.done()
     run.check('source original6live21alarm cases',len(matrix_calls['live'])==6 and len(matrix_calls['alarm'])==21)
     run.check('source forwarding sensitivities two',len(variants)==2 and {r['route'] for r in variants}==set(ROUTES))
     run.check('source effects restored without actual refusals',not effects.blocked and not loader.refusals and not effects.patch_sites and all(not s for s in effects.leases.values()) and len(effects.audit_tests)==11 and effects.clock_calls>0)
     executed=sorted({r['file'] for r in loader.executed});need(set(executed)<=set(source_map['files']),'I refuse source execution outside my exact forty-file domain.')
     result=dict(kind='owner1350_source_body_models',complete=True,original_matrices=reports,original_cases=matrix_calls,original_prefix_sha256=prefixes,extra_append_counts=extra_counts,proofs={r:dict(calls=p.calls,successful_forwarding=p.successes) for r,p in proofs.items()},source_variants=variants,source_requests=loader.requests,source_import_refusals=loader.refusals,source_executions=loader.executed,executed_files=executed,selected_data_reads=data.reads,owner_boundary=owners.snapshot(),effect_report=dict(audit_synthetic_refusals=effects.audit_tests,blocked_actual_effects=effects.blocked,model_rebinds=effects.model_rebinds,clock_calls=effects.clock_calls,wrapped_clock_classes=len(effects.clock_classes),guard_registered=effects.events==['guard_registered'],owned_fds_restored=True,threads_signals_restored=True,final_guard_bindings_checked=True,safe_tests=effects.safe_tests,safe_refusals=effects.safe_refusals,secondary_errors=effects.secondary_errors),original_alarm_lifecycle_inputs_use_q_write=True,actual_binder_capture_separate=True,prepared_context_stubbed=True,native_execution=False,source_host_authenticated=False,clock_authenticated=False,independent_full_reader_checked=False,whole_main_approved=False,release_accepted=False)
    finally:importlib.util.spec_from_file_location=original_spec
   except BaseException as error:
    if owners.latch.first is None:owners.latch.capture(error,'source-worker')
    owners.latch.note(error);raise
   finally:partial=snapshot_before_exit()
 except BaseException as error:
  if owners.latch.first is None:owners.latch.capture(error,'fence-teardown')
  run.first_failure=freeze(owners.latch.first)
  try:partial.update(complete=False,first_failure=run.first_failure,owner_boundary=owners.snapshot(),effect_teardown=dict(blocked=effects.blocked,secondary_errors=effects.secondary_errors),propagated_error_type=type(error).__name__,native_execution=False,source_host_authenticated=False,clock_authenticated=False,independent_full_reader_checked=False,whole_main_approved=False,release_accepted=False)
  except BaseException as diagnostic_error:
   partial=dict(complete=False,first_failure=run.first_failure,propagated_error_type=type(error).__name__,diagnostic_error_type=type(diagnostic_error).__name__)
  try:channel.write(partial)
  except BaseException as secondary:
   try:error.add_note('I also fail my bounded diagnostic channel: '+type(secondary).__name__)
   except BaseException:pass
  try:channel.close_unused()
  except BaseException as secondary:
   try:error.add_note('I also fail my unused diagnostic channel close: '+type(secondary).__name__)
   except BaseException:pass
  owners.latch.note(error);raise
 finally:
  tempfile.tempdir=old_temp
 try:channel.write(result);return result
 finally:channel.close_unused()

def frozen_state(value):return freeze(value)
