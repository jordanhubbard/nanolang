"""I preserve my queue counter and acknowledge actual modeled owners without waivers."""
import contextlib,functools,json,signal,sys,threading,time,types
VIRTUAL='/__nanolang_clock_source_models_1349__'
EXPECTED_OPEN='I refuse my standalone owner boundary: an open exit queue.'
class ModelRefusal(BaseException):pass
def freeze(value):return json.loads(json.dumps(value,sort_keys=True,allow_nan=False))
class Latch:
 def __init__(self):self.first=None;self.secondary=[];self.diagnostics=[];self.sequence=0
 def message(self,error):
  try:return str(error).encode('ascii','backslashreplace')[:2048].decode('ascii')
  except BaseException as other:
   self.diagnostics.append(dict(kind='render',type=type(other).__name__));return 'I cannot render this failure.'
 def capture(self,error,stage,case=None):
  self.sequence+=1;row=dict(sequence=self.sequence,type=type(error).__name__,message=self.message(error),stage=stage,case=case)
  if self.first is None:self.first=row
  else:self.secondary.append(row)
  return row
 def note(self,error,other=None):
  text='I first latched '+json.dumps(self.first,sort_keys=True) if self.first else 'I retain my modeled case failure.'
  if other is not None:text+=' I also retain '+type(other).__name__+': '+self.message(other)
  try:error.add_note(text)
  except BaseException as failed:self.diagnostics.append(dict(kind='note',type=type(failed).__name__))
 def require(self,ok,label,stage='model',case=None):
  if not ok:
   error=ModelRefusal(label);self.capture(error,stage,case);raise error
 def check(self,stage='checkpoint'):
  if self.first is not None:raise ModelRefusal('I retain my first modeled failure: '+self.first['type']+': '+self.first['message']+' ['+stage+']')
 def snapshot(self):return freeze(dict(first=self.first,secondary=self.secondary,diagnostics=self.diagnostics))

def finish(primary,boundary,latch,case=None,value=None):
 """I propagate interrupts; I keep ordinary cleanup errors secondary to a primary."""
 if boundary is not None:
  latch.capture(boundary,'boundary',case)
  if not isinstance(boundary,Exception):latch.note(boundary,primary);raise boundary
 if primary is not None:latch.note(primary,boundary);raise primary
 if boundary is not None:raise boundary
 latch.check('case-completion');return value

class QueueView:
 def __init__(self,raw,queue_type,latch,ordinal,kind):
  self.raw=raw;self.queue_type=queue_type;self.latch=latch;self.ordinal=ordinal;self.kind=kind;self.close_calls=0;self.control_calls=0;self.fileno_calls=0;self.counter()
 def counter(self):
  self.latch.require(type(self.raw) is self.queue_type,'I refuse a foreign modeled queue class.')
  value=self.raw.closed;self.latch.require(type(value) is int and value in (0,1),'I refuse an invalid modeled queue counter.');return value
 @property
 def closed(self):
  count=self.counter();self.latch.require(count==self.close_calls,'I refuse a queue counter changed outside its interface.');return count==1
 def delegated(self,method,*args,**kwargs):
  try:return getattr(self.raw,method)(*args,**kwargs)
  except BaseException as error:self.latch.capture(error,'queue-'+method,self.ordinal);raise
 def fileno(self):self.fileno_calls+=1;return self.delegated('fileno')
 def control(self,*args,**kwargs):self.control_calls+=1;return self.delegated('control',*args,**kwargs)
 def close(self):
  before=self.counter();self.close_calls+=1;value=self.delegated('close');after=self.raw.closed
  self.latch.require(type(after) is int and after==before+1,'I refuse a changed original queue close operation.')
  self.latch.require(before==0 and after==1 and self.close_calls==1,'I refuse repeated modeled queue closure.');return value
 def snapshot(self):
  raw_count=self.raw.closed
  return dict(ordinal=self.ordinal,kind=self.kind,close_calls=self.close_calls,control_calls=self.control_calls,fileno_calls=self.fileno_calls,raw_counter=raw_count if type(raw_count) is int else type(raw_count).__name__)

class Models:
 def __init__(self,case_table,owner_pin):
  self.latch=Latch();self.table=case_table;self.owner_pin=owner_pin;self.loader=None;self.watched={};self.views={};self.view_rows=[];self.cases=[];self.boundaries=[];self.probes=[];self.current=None;self.expectation=None;self.environment=None;self.priority_controls=[];self.queue_controls=[];self.expectation_controls=[];self.synthetic_done=False;self.final_census=None;self.publications=None;self.observer_module=None;self.source_leases=None
 def require(self,ok,label,stage='model'):self.latch.require(ok,label,stage,None if self.current is None else self.current['ordinal'])
 def attach(self,loader):self.require(self.loader is None,'I bind my source loader once.');self.loader=loader
 def environment_baseline(self):
  try:self._environment_baseline()
  except BaseException as error:
   if self.latch.first is None:self.latch.capture(error,'worker-environment')
   raise
 def _environment_baseline(self):
  mask=signal.pthread_sigmask(signal.SIG_BLOCK,[]);ignores={getattr(signal,n) for n in ('SIGPIPE','SIGXFZ','SIGXFSZ') if hasattr(signal,n)};rows=[]
  for number in sorted(signal.valid_signals(),key=int):
   handler=signal.getsignal(number);allowed=(handler==signal.SIG_DFL or number==signal.SIGINT and handler is signal.default_int_handler or number in ignores and handler==signal.SIG_IGN)
   rows.append(dict(number=int(number),allowed=allowed,kind='default' if handler==signal.SIG_DFL else 'default-int' if handler is signal.default_int_handler else 'ignored' if handler==signal.SIG_IGN else 'foreign'))
  self.environment=dict(main_thread=threading.current_thread() is threading.main_thread(),active_count=threading.active_count(),mask=[int(n) for n in mask],signals=rows)
  self.require(self.environment['main_thread'] and self.environment['active_count']==1 and not mask and all(r['allowed'] for r in rows),'I refuse my source-worker environment before any case.','worker-environment')
 def watch_model(self,module):
  original=module.model;generator=original.__wrapped__;codes=[c for c in generator.__code__.co_consts if isinstance(c,types.CodeType) and c.co_name=='<lambda>' and c.co_freevars==('q',)]
  self.require(len(codes)==1,'I require one original q-factory code constant.')
  row=next(r for r in self.loader.effects.lease_table if r['file']=='check_watched_pump.py' and r['attribute']=='make_queue');self.require(codes[0].co_firstlineno==row['lambda_span']['line'] and tuple(row['lambda_body_span']) in tuple(codes[0].co_positions()),'I require the pinned original q lambda AST body span.')
  context=dict(module=module,original=original,code=generator.__code__,factory_code=codes[0],queue_type=module.Queue);self.watched[id(module)]=context
  @contextlib.contextmanager
  @functools.wraps(generator)
  def observed(*args,**kwargs):
   case=self.current;self.require(case is not None and case['module'].w is module and case['state'] is None,'I require my one original model context for this case.')
   self.require(not args and set(kwargs)=={'pump_type'} and kwargs['pump_type'] is case['class'],'I require the original model pump_type before patching.')
   with original(*args,**kwargs) as state:
    self.require(type(state.pump) is case['class'] and type(state.queue) is module.Queue,'I require my original model state and pump identities.');case['state']=state;case['outer_queue']=state.queue;case['pump_type']=kwargs['pump_type']
    self.require(not case['direct_entered'] and all(getattr(target,name) is case['module'].n.capture for target,name,prior in case['direct_priors']),'I require my exact source direct assignments before model yield.');case['direct_entered']=True;yield state
  self.require(self.publications is not None,'I require my publication lease owner before observing source models.');self.publications.lease(module,'model',observed,'watched-state-observer')
 def view_for(self,raw,case):
  self.require(type(raw) is case['module'].w.Queue,'I require my exact original source Queue class.');key=id(raw)
  if key in self.views:self.require(self.views[key].raw is raw,'I refuse a reused modeled queue identity.')
  else:
   view=QueueView(raw,case['module'].w.Queue,self.latch,len(self.view_rows)+1,'source');self.views[key]=view;self.view_rows.append(view)
  view=self.views[key]
  if all(v is not view for v in case['views']):case['views'].append(view)
  return view
 def queue_factory(self,source,module,target):
  context=self.watched[id(module)];self.require(context['module'] is module and type(source) is types.FunctionType and source.__globals__ is module.__dict__ and source.__code__ is context['factory_code'] and source.__code__.co_freevars==('q',),'I refuse a foreign watched queue factory.')
  self.require(source.__closure__ is not None and len(source.__closure__)==1,'I require one original q closure cell.');raw=source.__closure__[0].cell_contents
  self.require(type(raw) is context['queue_type'] and target is module.p.notice_module,'I require my original watched queue and current target.')
  @functools.wraps(source)
  def factory():
   case=self.current;self.require(case is not None and case['module'].w is module and case['state'] is not None,'I require my observed source model before queue acquisition.')
   case['watched_factory_calls']+=1;self.require(case['route'] in ('live','alarm'),'I refuse an outer watched queue acquisition in identity.')
   value=source();case['factory_calls']+=1;self.require(value is raw is case['state'].queue,'I preserve the actual original watched factory result.');return self.view_for(raw,case)
  factory._owner1350_original=source;return factory
 def identity_queue_factory(self,source,module,target,metadata):
  case=self.current;self.require(case is not None and case['module'] is module and case['route'] in ('wrong-parent','nonfatal') and case['state'] is not None,'I require the actual identity queue scope.')
  original=case['original_case'];codes=[c for c in original.__code__.co_consts if isinstance(c,types.CodeType) and c.co_name=='<lambda>' and c.co_freevars==('queue_order',)]
  self.require(len(codes)==1 and type(source) is types.FunctionType and source.__code__ is codes[0] and source.__globals__ is module.__dict__ and source.__code__.co_firstlineno==metadata['lambda_span']['line'] and tuple(metadata['lambda_body_span']) in tuple(source.__code__.co_positions()),'I require the exact original identity queue lambda/code/globals/span.')
  cells=dict(zip(source.__code__.co_freevars,source.__closure__ or ()));self.require(set(cells)=={'queue_order'} and type(cells['queue_order'].cell_contents) is list,'I require the actual identity queue-order list.');order=cells['queue_order'].cell_contents
  self.require(target is module.n.capture.notice_module and order is case['identity_queue_order'],'I require the observed notice/factory shared queue-order identity.')
  @functools.wraps(source)
  def factory():
   current=self.current;self.require(current is case and case['state'] is not None,'I refuse an identity factory outside its original case.')
   value=source();case['identity_factory_calls']+=1;case['factory_calls']+=1;self.require(bool(order) and value is order[-1] and value is not case['state'].queue,'I require the original distinct acquired identity queue.');return self.view_for(value,case)
  factory._owner1350_original=source;return factory
 def owner_instances(self):
  rows=[]
  for module in self.loader.instances:
   pin=self.loader.module_pins[id(module)]
   if pin['file']!='controller_owner.py':continue
   self.require(pin['sha256']==self.owner_pin and module.__file__==VIRTUAL+'/controller_owner.py','I require the pinned owner Buffer source.')
   self.require(type(module._STAGE_OWNERS) is list and module.MAX_STAGE_OWNERS==2,'I preserve the real two-owner registry.')
   rows.append((module,pin))
  self.require(bool(rows),'I require my executed owner-module census.');return rows
 def census(self,case=None,*,empty=False):
  out=[]
  for module,pin in self.owner_instances():
   expected=0 if empty or case is None or module is not case['owner'] else 1
   self.require(len(module._STAGE_OWNERS)==expected,'I refuse an unexpected owner-instance registry.','owner-census')
   if expected:self.require(case['state'] is not None and module._STAGE_OWNERS[0] is case['state'].pump and type(case['state'].pump) is case['pump_type'] is case['class'],'I require the actual observed model pump.','owner-census')
   out.append(dict(instance=pin['ordinal'],name=module.__name__,sha256=pin['sha256'],registry_count=len(module._STAGE_OWNERS),provider=case is not None and module is case['owner']))
  return out
 def provider(self,module):
  owner=module.n.owner;cls=owner.OwnedPump;fn=owner.verify_owner_boundary
  self.require(owner is module.n.product.ownership and fn.__globals__ is owner.__dict__ and fn.__code__.co_filename==VIRTUAL+'/controller_owner.py' and owner.io._OWNER_TYPE is cls,'I require my actual selected provider and class identities.')
  pin=self.loader.module_pins.get(id(owner));self.require(pin is not None and pin['file']=='controller_owner.py' and pin['sha256']==self.owner_pin,'I require the provider source hash.');return owner,cls,fn
 def real_call(self,case,kind):
  owner=case['owner'];self.require(owner.verify_owner_boundary is case['verify'] and owner.OwnedPump is case['class'] and owner.io._OWNER_TYPE is case['class'] and owner._STAGE_OWNERS is case['registry'],'I refuse a changed actual owner boundary identity.')
  row=dict(case=case['ordinal'],route=case['route'],kind=kind,provider_instance=self.loader.module_pins[id(owner)]['ordinal'],provider_source_sha256=self.owner_pin,verifier_identity_checked=True,registry_identity_retained=True,before=self.census(case),complete=False);self.boundaries.append(row)
  try:result=case['verify']()
  except BaseException as error:row.update(error_type=type(error).__name__,error_message=self.latch.message(error),registry_after=len(owner._STAGE_OWNERS));raise
  self.require(result is None,'I require the real owner boundary return.');row.update(complete=True,after=self.census(case,empty=True));return result
 def negative(self,case,notice,original):
  local=Latch();raw=case['module'].w.Queue();view=QueueView(raw,case['module'].w.Queue,local,len(self.probes)+1,'probe');error=None
  try:
   notice.queue=view
   try:self.real_call(case,'expected-open-queue-negative')
   except BaseException as caught:error=caught;local.capture(caught,'expected-open-queue-negative',case['ordinal'])
  finally:notice.queue=original
  if error is not None and (type(error) is not RuntimeError or error.args!=(EXPECTED_OPEN,)):
   self.latch.capture(error,'unexpected-negative-probe',case['ordinal']);self.latch.note(error);raise error
  self.require(type(error) is RuntimeError and error.args==(EXPECTED_OPEN,) and case['owner']._STAGE_OWNERS is case['registry'] and len(case['registry'])==1 and case['registry'][0] is case['state'].pump and notice.queue is original,'I require the exact real open-queue refusal and retained owner.','negative-probe')
  view.close();self.require(view.closed is True and raw.closed==1,'I close only my independent fake probe queue.')
  self.probes.append(dict(case=case['ordinal'],route=case['route'],refusal=local.snapshot(),registry_retained=True,original_queue_restored=True,probe=view.snapshot()))
 def audit(self,case,primary):
  self.require(self.source_leases is not None,'I require my wired source lease enforcer.');self.source_leases.end_case(case)
  self.census(case);state=case['state'];self.require(state is not None,'I require the actual observed source state.');wanted=case['spec']['expected_distinct_notice_queues']
  rows=[r for r in state.pump.children.values() if r.get('exit_notice') is not None and r['exit_notice'].queue is not None];views=case['views'];self.require(len(rows)==len(views)==case['factory_calls']==wanted,'I require exact per-case acquired queues/notices/factory calls.')
  self.require(len({id(r['exit_notice'].queue) for r in rows})==wanted and {id(r['exit_notice'].queue) for r in rows}=={id(v) for v in views},'I require one original distinct interface per actual notice.')
  self.require(all(type(v) is QueueView and v.closed is True and v.close_calls==1 and type(v.raw.closed) is int and v.raw.closed==1 for v in views),'I require each original queue closed exactly once.')
  if case['route'] in ('wrong-parent','nonfatal'):
   q=state.queue;self.require(type(q) is case['module'].w.Queue and q is case['outer_queue'] and type(q.closed) is int and q.closed==0 and q.calls==[] and q.events==[] and case['watched_factory_calls']==0 and case['identity_factory_calls']==wanted and all(v.raw is not q for v in views),'I require the untouched, unused original outer identity Queue object.')
   self.require(case['identity_queue_order'] is not None and len(case['identity_queue_order'])==wanted and {id(q) for q in case['identity_queue_order']}=={id(v.raw) for v in views},'I require all original identity notice queues accounted for.')
   case['unused_outer_queue']=dict(raw_counter=q.closed,calls=freeze(q.calls),events=freeze(q.events),watched_factory_calls=case['watched_factory_calls'],source_assertions=dict(exact_original_queue_type=type(q) is case['module'].w.Queue,shared_with_state=q is state.queue,distinct_from_used_queues=all(v.raw is not q for v in views)))
  else:self.require(wanted==case['watched_factory_calls']==1 and case['identity_factory_calls']==0 and views[0].raw is state.queue is case['outer_queue'],'I preserve my original live/alarm1/1/1oracle.')
  case['notice_with_queue']=len(rows);case['queues']=[v.snapshot() for v in views]
  self.publications.end_case(case,primary)
  if case['route_case']==1:
   notice=rows[0]['exit_notice'];self.negative(case,notice,notice.queue)
  self.real_call(case,'acknowledgment')
 def claim_primary(self,case,primary):
  token=self.expectation
  expected=(token is not None and not token['used'] and token['route']==case['route'] and token['ordinal']==case['ordinal'] and type(primary) is token['type'] and primary.args==(token['message'],))
  if expected:token['used']=True;case['expected_variant_primary']=True
  elif primary is not None:self.latch.capture(primary,'case-primary',case['ordinal'])
  return expected
 def wrap_case(self,module,route,original):
  owner,cls,fn=self.provider(module);registry=owner._STAGE_OWNERS
  @functools.wraps(original)
  def wrapped(*args,**kwargs):
   actual_route=args[0] if route=='identity' and args else route
   self.latch.check('before-case');self.require(self.current is None,'I refuse reentrant source cases.');ordinal=len(self.cases)+1;self.expectation_entry(actual_route,ordinal)
   self.require(ordinal<=len(self.table),'I refuse an extra source case.');spec=self.table[ordinal-1];self.require(spec['route']==actual_route and spec['args']==freeze(list(args)) and spec['kwargs']==freeze(kwargs),'I require exact original/extra call order.')
   direct=[(module.w,'p',module.w.p)]
   if actual_route in ('live','wrong-parent','nonfatal'):direct.append((module.i,'cap',module.i.cap))
   case=dict(module=module,route=actual_route,ordinal=ordinal,route_case=1+sum(r['route']==actual_route for r in self.cases),owner=owner,**{'class':cls},verify=fn,registry=registry,original_case=original,state=None,pump_type=None,outer_queue=None,factory_calls=0,watched_factory_calls=0,identity_factory_calls=0,identity_queue_order=None,views=[],spec=spec,direct_priors=direct,direct_entered=False)
   self.current=case;primary=None;boundary=None;value=None;start=time.monotonic_ns();record=dict(route=actual_route,ordinal=ordinal,args=freeze(list(args)),kwargs=freeze(kwargs),kind=spec['kind'],complete=False);self.cases.append(record)
   try:
    self.census(case,empty=True);self.publications.begin_case(case)
    try:
     scope=self.publications.strict_guards(module,self.observer_module) if spec['kind']=='post-public-retained-refusal' else contextlib.nullcontext()
     with scope:value=original(*args,**kwargs)
    except BaseException as error:primary=error;record['primary']=dict(type=type(error).__name__,message=self.latch.message(error));self.claim_primary(case,error)
    body_end=time.monotonic_ns();record['body_seconds']=(body_end-start)/1e9
    if self.latch.first is not None and self.latch.first['stage']!='case-primary':
     if primary is not None:self.latch.note(primary);raise primary
     self.latch.check('after-case')
    try:
     self.require(case['direct_entered'] and all(getattr(target,name) is previous for target,name,previous in direct),'I require the original checker direct assignments restored before acknowledgment.');self.audit(case,primary)
    except BaseException as error:boundary=error
    record.update(boundary_seconds=(time.monotonic_ns()-body_end)/1e9,factory_calls=case['factory_calls'],watched_factory_calls=case['watched_factory_calls'],identity_factory_calls=case['identity_factory_calls'],notice_with_queue=case.get('notice_with_queue'),queues=case.get('queues'),unused_outer_queue=case.get('unused_outer_queue'),direct_targets=['w.p']+(['i.cap'] if len(direct)==2 else []),source_lease_counts=case.get('source_lease_counts'),direct_bindings_entered=case['direct_entered'],direct_bindings_restored=all(getattr(t,n) is p for t,n,p in direct),expected_variant_primary=case.get('expected_variant_primary',False))
    record['complete']=boundary is None and self.latch.first is None and (primary is None or case.get('expected_variant_primary') is True)
    return finish(primary,boundary,self.latch,ordinal,value)
   finally:
    record['seconds']=(time.monotonic_ns()-start)/1e9;record['registry_remaining']=len(registry);record['registry_identity_retained']=getattr(owner,'_STAGE_OWNERS',None) is registry
    active_error=sys.exc_info()[1]
    try:
     if record['complete']:self.publications.release_case(case)
     else:self.publications.abort_case(case)
    except BaseException as error:
     self.latch.capture(error,'publication-case-release',ordinal)
     if active_error is not None and isinstance(error,Exception):self.latch.note(active_error,error)
     else:
      if active_error is not None:self.latch.note(error,active_error)
      raise
    finally:self.current=None
  return wrapped
 def expectation_entry(self,route,ordinal):
  token=self.expectation
  if token is not None:self.require(not token['used'] and token['route']==route and token['ordinal']==ordinal,'I refuse an unscoped or consumed variant expectation.','expectation')
 @contextlib.contextmanager
 def expected_variant(self,route,kind,message):
  self.latch.check('arm-expectation');self.require(self.expectation is None,'I refuse nested variant expectations.');token=dict(route=route,type=kind,message=message,ordinal=len(self.cases)+1,used=False);self.expectation=token;primary=None
  try:yield
  except BaseException as error:primary=error;raise
  finally:
   self.expectation=None
   if primary is None:
    self.require(token['used'],'I require the one expected variant primary.','expectation');self.latch.check('variant-acceptance')
 def done(self):
  self.latch.check('worker-end');self.require(self.current is None and self.expectation is None,'I require closed case/expectation scopes.');self.final_census=self.census(empty=True)
  self.require(len(self.cases)==113 and len(self.boundaries)==117 and len(self.probes)==4 and len(self.view_rows)==168,'I require all cases and real owner-boundary calls.')
  self.require(sum(r['kind']=='acknowledgment' and r['complete'] for r in self.boundaries)==113,'I require113actual acknowledgments.')
 def snapshot(self):return freeze(dict(latch=self.latch.snapshot(),environment=self.environment,final_owner_census=self.final_census,cases=self.cases,boundaries=self.boundaries,probes=self.probes,queues=[v.snapshot() for v in self.view_rows],priority_controls=self.priority_controls,queue_controls=self.queue_controls,expectation_controls=self.expectation_controls))

 def selftests(self,queue_type):
  self.require(not self.synthetic_done,'I run my helper controls once.');self.synthetic_done=True
  def check(ok,label):self.require(ok,label,'helper-selftest')
  def caught(action):
   error=None
   try:action()
   except BaseException as value:error=value
   return error
  def queue(name,action):
   latch=Latch();raw=queue_type();view=QueueView(raw,queue_type,latch,1,'synthetic');action(raw,view,latch);self.queue_controls.append(dict(name=name,passed=True))
  queue('fresh Boolean false preserves integer zero',lambda r,v,l:check(v.closed is False and type(r.closed) is int and r.closed==0,'I preserve my fresh counter.'))
  queue('fileno delegates',lambda r,v,l:check(v.fileno()==r.fileno(),'I preserve modeled fileno.'))
  def control(raw,view,latch):
   events=[object()];raw.events=events;value=view.control(None,1,0);check(value is events and raw.events==[] and raw.calls[-1]==(None,1,0),'I preserve actual control return and queue state.')
  queue('control identity and event semantics',control)
  for exception in (RuntimeError('modeled control'),KeyboardInterrupt('modeled control')):
   def failure(raw,view,latch,primary=exception):raw.poll_error=primary;check(caught(lambda:view.control(None,1,0)) is primary,'I preserve modeled control exception identity.')
   queue('control '+type(exception).__name__,failure)
  def close(raw,view,latch):view.close();check(raw.closed==1 and type(raw.closed) is int and view.closed is True and view.close_calls==1,'I preserve original once-only counter and Boolean view.')
  queue('one original close',close)
  def repeated(raw,view,latch):
   view.close();error=caught(view.close);check(type(error) is ModelRefusal and raw.closed==2 and latch.first is not None,'I preserve and latch repeated close.')
  queue('repeated original close refuses',repeated)
  for value in (True,3):
   def invalid(raw,view,latch,value=value):raw.closed=value;check(type(caught(lambda:view.closed)) is ModelRefusal and latch.first is not None,'I refuse invalid original counter types/values.')
   queue('invalid counter '+repr(value),invalid)
  latch=Latch();check(type(caught(lambda:QueueView(object(),queue_type,latch,1,'synthetic'))) is ModelRefusal and latch.first is not None,'I refuse foreign queue class.');self.queue_controls.append(dict(name='foreign class',passed=True))
  # I isolate pure completion priority; no real source verifier is replaced.
  cases=[('success',None,None),('ordinary-primary',RuntimeError('primary'),None),('interrupt-primary',KeyboardInterrupt('primary'),None),('boundary-only',None,RuntimeError('boundary')),('boundary-interrupt',RuntimeError('primary'),SystemExit(72)),('primary-interrupt-cleanup',KeyboardInterrupt('primary'),RuntimeError('boundary')),('two-interrupts',KeyboardInterrupt('primary'),SystemExit(73))]
  for name,primary,boundary in cases:
   latch=Latch()
   if primary is not None:latch.capture(primary,'synthetic-primary')
   sentinel=object();returns=[]
   def operation():returns.append(finish(primary,boundary,latch,1,sentinel))
   observed=caught(operation);expected=boundary if boundary is not None and not isinstance(boundary,Exception) else primary if primary is not None else boundary
   check(observed is expected and (expected is not None or len(returns)==1 and returns[0] is sentinel),'I preserve my completion return/exception identity.');self.priority_controls.append(dict(name=name,passed=True))
  latch=Latch();raw=queue_type();view=QueueView(raw,queue_type,latch,1,'synthetic');view.close();caught(view.close);first=freeze(latch.first);calls=[]
  def next_entry():latch.check('next-case');calls.append(True)
  error=caught(next_entry);check(type(error) is ModelRefusal and not calls and latch.first==first,'I retain a swallowed refusal before the next case.');self.priority_controls.append(dict(name='swallowed-refusal-latch',passed=True))
  latch=Latch();primary=RuntimeError('expected q primary');secondary=RuntimeError('failed boundary');observed=caught(lambda:finish(primary,secondary,latch,1));check(observed is primary and latch.first['message']=='failed boundary' and type(caught(latch.check)) is ModelRefusal,'I do not accept expected q over a failed ordinary boundary.');self.priority_controls.append(dict(name='ordinary-ordinary-expected-q',passed=True))
  class BadDiagnostic(SystemExit):
   def __str__(self):raise ValueError('render failed')
   def add_note(self,note):raise RuntimeError('note failed')
  latch=Latch();boundary=BadDiagnostic(74);primary=RuntimeError('primary');observed=caught(lambda:finish(primary,boundary,latch,1));check(observed is boundary and {r['kind'] for r in latch.diagnostics}=={'render','note'},'I preserve chosen identity when diagnostics fail.');self.priority_controls.append(dict(name='note-render-failures',passed=True))
  latch=Latch();latch.capture(RuntimeError('earliest'),'synthetic-queue');first=freeze(latch.first);interrupt=KeyboardInterrupt('later interrupt');observed=caught(lambda:finish(interrupt,None,latch,1));check(observed is interrupt and latch.first==first and any('earliest' in n for n in interrupt.__notes__),'I retain earliest fault while propagating an interrupt.');self.priority_controls.append(dict(name='earlier-latch-interrupt',passed=True))
  # One-shot tests use inert metadata only, never an OwnedPump or verifier stub.
  class Expected(RuntimeError):pass
  for name,kind in [('armed-match','match'),('unarmed','unarmed'),('route-mismatch','route'),('used-twice','reuse'),('missing-primary','missing')]:
   model=Models([],self.owner_pin);primary=Expected('expected');callbacks=[];observed=[]
   def driver():
    if kind=='unarmed':
     observed.append(model.claim_primary(dict(route='live',ordinal=1),primary));model.latch.check('unarmed');return
    with model.expected_variant('live',Expected,'expected'):
     if kind=='missing':return
     model.expectation_entry('alarm' if kind=='route' else 'live',1);callbacks.append(True);observed.append(model.claim_primary(dict(route='live',ordinal=1),primary))
     if kind=='reuse':model.expectation_entry('live',2);callbacks.append(True)
   error=caught(driver)
   if kind=='match':ok=error is None and observed==[True] and len(callbacks)==1 and model.latch.first is None
   else:ok=type(error) is ModelRefusal and model.latch.first is not None and len(callbacks)==(1 if kind=='reuse' else 0)
   check(ok and model.expectation is None,'I enforce one-shot expectation '+name);self.expectation_controls.append(dict(name=name,passed=True))
  check(len(self.queue_controls)==10 and len(self.priority_controls)==11 and len(self.expectation_controls)==5,'I retain my exact helper control census.')
