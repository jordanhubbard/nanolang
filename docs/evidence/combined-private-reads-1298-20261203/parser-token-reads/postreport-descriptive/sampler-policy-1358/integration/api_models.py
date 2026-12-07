"""I replay actual public requests through my selected reader, with fresh ownership per call."""
import ast,copy,dataclasses,hashlib,importlib.util,json,os,stat,sys,types
from pathlib import Path
from unittest.mock import patch
KEYS=('control','ready_raw','run_raw','manifest_raw','inventory_raw','policy_raw','prepared_raw','control_raw','owner_raw','streams','index_rows')
ROOT='/__nanolang_trusted_clock_reader_1349__';BASE=ROOT+'/readers'
def need(ok,label):
 if not ok:raise AssertionError(label)
def sha(raw):return hashlib.sha256(raw).hexdigest()
def encode(v):return (json.dumps(v,sort_keys=True,allow_nan=False)+'\n').encode()
def freeze(v):return json.loads(encode(v))
def token(v):
 if type(v) is bytes:return ['bytes',len(v),sha(v)]
 if type(v) in (tuple,list):return [token(x) for x in v]
 need(type(v) in (str,int,bool,type(None)),'I require builtin public request values.');return v
def semantic(value):return freeze(dataclasses.asdict(value))
def refusal(action,kind):
 error=None
 try:action()
 except BaseException as caught:error=caught
 need(type(error) is kind,'I require my exact stable public refusal class.')
 messages={'DocumentRefusal':'I refuse my reported control document.','LifecycleRefusal':'I refuse my reported raw control lifecycle.','EntryRefusal':'I refuse my trusted publication reader entry.'}
 need(error.args==(messages[kind.__name__],) and error.__cause__ is None and error.__context__ is None and error.__suppress_context__ is True,'I require my redacted public refusal.');return error

def direct(run):
 harness=run.module('baseline-clock/check.py','capture_clock_requests');factory=harness.module;requests=[];captured={}
 def module(name,raw,path):
  result=factory(name,raw,path)
  if name=='clock1349_tests':
   original=result.run
   def tests(h,models):
    document=h.document;k=document.raw_lifecycle;captured.update(h=h,k=k,models=models);raw_verify=k.verify;document_verify=document.verify
    def observe(fn,domain,route,*values):
     immutable=copy.deepcopy(values);need(len(immutable)==11,'I require the full eleven-argument public request.')
     try:value=fn(*values)
     except BaseException as error:
      if type(error) is domain:requests.append((route,immutable,'domain',None))
      raise
     else:requests.append((route,immutable,'success',semantic(value)));return value
    def raw_spy(*values):return observe(raw_verify,k.LifecycleRefusal,'raw',*values)
    def document_spy(*values):return observe(document_verify,document.DocumentRefusal,'document',*values)
    k.verify=raw_spy;document.verify=document_spy
    try:return original(h,models)
    finally:k.verify=raw_verify;document.verify=document_verify
   result.run=tests
  return result
 harness.module=module;old=sys.argv
 try:
  sys.argv=[str(run.path('baseline-clock/check.py')),str(run.path('baseline-clock/pins.json'))];report=freeze(harness.main())
 finally:sys.argv=old
 run.check('API capture unchanged1201+1269+4358 assertions',report['complete'] is True and report['count']==len(report['checks'])==1201 and len(report['preserved_raw_checks'])==1269 and len(report['preserved_source_data_checks'])==4358)
 need(0<len(requests)<=512,'I require bounded nonvacuous public requests.');unique={}
 for route,values,outcome,result in requests:
  key=sha(encode([route,token(values)]));row=(route,values,outcome,result)
  need(key not in unique or unique[key]==row,'I require consistent duplicate public request outcomes.');unique[key]=row
 captured.update(requests=tuple(unique.values()),captured_count=len(requests),baseline=report);return captured

def monitor(run,entry,readers):
 # I reuse the preserved finite API fence, with its current root and four AST-derived initialization paths.
 m=run.module('baseline-entry/check.py','current_api_monitor');files=[]
 for name,raw in readers.items():
  tree=ast.parse(raw)
  if any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='resolve' for statement in tree.body for n in ast.walk(statement) if not isinstance(statement,(ast.FunctionDef,ast.ClassDef))):files.append(name)
 need(set(files)=={'held_writer.py','detached_identity.py','sample_status.py','forced_sampler.py'},'I require my four actual reader initialization resolve paths.')
 m.ROOT=ROOT;m.BASE=BASE;m.STATIC=tuple(entry.STATIC);m.DYNAMIC=tuple(entry.DYNAMIC);m.STAT_FILES=tuple(BASE+'/'+n for n in sorted(files));m.ALLOWED={ROOT,BASE,*m.STAT_FILES};return m

def isolated_absence(run,captured,source):
 k=captured['k'];shapes=json.loads(run.raw('binder-shapes.json'))['routes'];raw=run.raw('reader/reader_query_lifecycle.py').decode();tree=ast.parse(raw);node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_original_order_replay');text=ast.get_source_segment(raw,node);before="_need(absent_end_ns<=finish,'finish_request_absence_order')";after="_need(True,'finish_request_absence_order')";need(text.count(before)==1,'I require my one isolated absence guard.');at=text.index(before);variant=text[:at]+after+text[at+len(before):];need(variant[:at]+before+variant[at+len(after):]==text,'I require my exact isolated inverse.')
 def build(body,label):
  namespace={'_int':k._int,'_need':k._need,'NS':k.NS};exec(compile(body,label,'exec',dont_inherit=True,optimize=sys.flags.optimize),namespace);return namespace['_original_order_replay']
 original=build(text,'<trusted-isolated-absence-original>');bad=build(variant,'<trusted-isolated-absence-variant>');records=[]
 for route,binder_name,message in (('live','bind_negative_lifecycle','I refuse stale or misordered lifecycle evidence'),('alarm','bind_alarm_lifecycle','I refuse misordered alarm zombie/reap/absence/finish')):
  positive=next(r for r in source['proofs'][route]['successful_forwarding'] if r['variant']=='selected');arguments=copy.deepcopy(positive['binder']['arguments']);fields=shapes[route]['fields'];need(set(arguments)==set(fields) and all(type(arguments[n]) is (int if t=='int' else dict) for n,t in fields.items()),'I require my explicit captured source binder keyword shapes.');finish=arguments.pop('finish_request_ns');terminal=arguments.pop('fixture_terminal_ns');absent=arguments['absent_context']['outer_end_ns'];q=positive['q']['write_before'];need(absent<=finish<q<terminal and q<absent-1+2*k.NS,'I require my actual source case to isolate absence order.');calls=[]
  def stub(**kw):calls.append(kw);return 'stub'
  params=dict(absent_end_ns=absent,finish_request_ns=absent-1,quit_write_before_ns=q,fixture_terminal_ns=terminal);error=None
  try:original(stub,arguments,**params)
  except BaseException as caught:error=caught
  need(type(error) is k._Invalid and error.reason=='finish_request_absence_order' and calls==[],'I require the actual original guard to refuse before its stub binder.')
  need(bad(stub,arguments,**params)=='stub' and len(calls)==1 and calls[0]['finish_request_ns']==absent-1,'I require my isolated missing guard to admit the identical invalid scalar.')
  binder=getattr(k.checks,binder_name);good=bad(binder,arguments,**dict(params,finish_request_ns=finish));need(type(good) is dict,'I require my unchanged real binder nearby positive.')
  error=None
  try:bad(binder,arguments,**params)
  except BaseException as caught:error=caught
  need(type(error) is k.checks.identity.Refusal and error.args==(message,),'I require my unchanged real binder to reject the bad wrapper scalar independently.')
  records.append(dict(route=route,stub_calls_original=0,stub_calls_variant=1,actual_binder_positive=True,actual_binder_negative_type=type(error).__name__,actual_binder_negative=str(error),same_bad_scalar=True,source_clock_tag=positive['clock_tag'],source_argument_sha256=sha(encode(positive['binder']['arguments']))))
 return dict(before=before,after=after,original_sha256=sha(text.encode()),variant_sha256=sha(variant.encode()),inverse_checked=True,cases=records,other_guards_standalone_sensitivity_not_claimed=True)

def run(run):
 captured=direct(run);historical_requests=captured['requests'];entry=run.module('selected_epoch.py','api_current_entry');selection=entry.select();bound=entry.reader(selection);w=bound._entry;adoption=json.loads(run.raw('adoption.json'));readers={n:run.raw('reader/'+n) for n in adoption['readers']};loader_raw=run.raw('reader-loader.py.txt');adoption_raw=run.raw('adoption.json');m=monitor(run,w,readers);expected=w.EXPECTED_GRAPH;positives={};replay=[];ownership=[]
 fixtures_module=run.module('api_fixtures.py','fourpub1352_api_fixtures');fixtures=fixtures_module.Fixtures(captured,run.raw('candidate-manifest.json'),run.raw('policy.json'),json.loads(run.raw('route-schema-plan.json')));direct_current=fixtures_module.Direct(run,readers);requests=[];fixture_cases={};epoch_relations=[]
 for api,values,outcome,old_result in historical_requests:
  rebound=fixtures.rebind(values)
  with m.monitored():
   if outcome=='success':
    current=direct_current.call(api,rebound);wanted=fixtures.expected_previous(api,old_result,rebound);need(current==wanted,'I preserve every historical semantic field except explicit epoch/document additions.');epoch_relations.append(dict(api=api,control=values[0],old_request_sha256=sha(encode(token(values))),new_request_sha256=sha(encode(token(rebound))),old_semantic_sha256=sha(encode(old_result)),new_semantic_sha256=sha(encode(current)),only_declared_epoch_and_document_changes=True))
   else:direct_current.refuses(api,rebound);current=None
  requests.append((api,rebound,outcome,current))
 for route in fixtures_module.ROUTES:
  case=fixtures.build(route);fixture_cases[route]=case;values=fixtures.arguments(case)
  for api in ('raw','document'):
   with m.monitored():result=direct_current.call(api,values)
   positives[(api,route)]=(values,result)
 run.check('raw and composed document positives six',set(r for a,r in positives if a=='raw')==set(fixtures_module.ROUTES) and set(r for a,r in positives if a=='document')==set(fixtures_module.ROUTES))
 def clean(target):need(target._ACTIVE is None and target._BROKEN is False and all(n not in sys.modules for n in m.STATIC+m.DYNAMIC),'I require exact current API cleanup.')
 def call(api,values,target=w,*,adopt=adoption_raw,loader=loader_raw,sources=readers):
  start=len(m.executions);stat_start=len(m.stat_probes)
  try:
   if target is w and adopt is adoption_raw and loader is loader_raw and sources is readers:return getattr(bound,'verify_raw_control' if api=='raw' else 'verify_policy_document' if api=='policy' else 'verify_control')(**dict(zip(KEYS,values)))
   return getattr(target,'verify_raw_control' if api=='raw' else 'verify_policy_document' if api=='policy' else 'verify_control')(adopt,loader,sources,**dict(zip(KEYS,values)))
  finally:
   expected_stats=[(n,'ENOENT') for n in m.executions[start:] if n in m.STAT_FILES] if sys.version_info[:2]==(3,12) else []
   need(m.stat_probes[stat_start:]==expected_stats,'I require my exact versioned current API stat profile.')
 def good(api='raw',route='live',target=w):
  values,result=positives[(api,route)];value=call(api,values,target);need(semantic(value)==result,'I require identical direct and adopted public semantics.');need(target._LAST_GRAPH==expected,'I require my exact25-instance graph.');clean(target);return value
 for api,values,outcome,result in requests:
  with m.monitored():
   # I pair each negative with an immediate positive on the same current wrapper and route.
   if outcome=='domain':good(api,values[0]);refusal(lambda:call(api,values),w.LifecycleRefusal if api=='raw' else w.DocumentRefusal)
   else:need(semantic(call(api,values))==result,'I require my complete immutable positive semantic result.')
   need(w._LAST_GRAPH==expected,'I require my same selected graph on public replay.');clean(w)
  replay.append(dict(api=api,control=values[0],request_sha256=sha(encode(token(values))),outcome=outcome,semantic=result,semantic_sha256=None if result is None else sha(encode(result))))
 document_controls=[]
 for route in fixtures_module.ROUTES:
  original=positives[('document',route)][0];changed=list(original);changed[7]=b'{}';changed=tuple(changed)
  with m.monitored():
   direct_current.refuses('document',changed);good('document',route);refusal(lambda:call('document',changed),w.DocumentRefusal);clean(w)
  document_controls.append(dict(control=route,case='changed control document bytes',direct_and_adopted_domain_refusal=True))
 # My old four unsupported-route negatives become explicit current positives;
 # the independent direct/current comparison above preserves the API boundary.
 for route in ('live','wrong-parent','nonfatal','alarm'):
  with m.monitored():good('raw',route);good('document',route)
  document_controls.append(dict(control=route,case='new composed reported document route',whole_document_qualified=False,reported_envelope_composed=True))
 values=positives[('raw','live')][0]
 def wrapper():return run.module('trusted_reader.py','fresh_current_reader')
 class Bytes(bytes):pass
 class Mapping(dict):pass
 variants=[('descriptor wrong',dict(adopt=b'{}')),('descriptor subclass',dict(adopt=Bytes(adoption_raw))),('loader wrong',dict(loader=b'pass')),('loader subclass',dict(loader=Bytes(loader_raw))),('mapping subclass',dict(sources=Mapping(readers))),('missing reader',dict(sources={n:v for n,v in readers.items() if n!='reader_epoch.py'})),('extra reader',dict(sources={**readers,'foreign.py':b'pass'})),('changed reader',dict(sources={**readers,'reader_epoch.py':b'pass'})),('subclass reader bytes',dict(sources={**readers,'reader_epoch.py':Bytes(readers['reader_epoch.py'])}))]
 for label,kw in variants:
  start=len(m.executions)
  with m.monitored():refusal(lambda:call('raw',values,**kw),w.EntryRefusal);clean(w)
  need(start==len(m.executions),'I require invalid trusted inputs to refuse before reader execution.');ownership.append(label)
 mutated=dict(readers)
 with m.monitored():
  need(semantic(call('raw',values,sources=mutated))==positives[('raw','live')][1],'I require my caller mapping nearby positive.');mutated['reader_epoch.py']=b'changed';refusal(lambda:call('raw',values,sources=mutated),w.EntryRefusal);clean(w)
 ownership.append('caller mapping copied and revalidated')
 for mode in ('directory','symlink'):
  start=len(m.executions)
  def occupied(name):return (True,types.SimpleNamespace(st_mode=stat.S_IFDIR if mode=='directory' else stat.S_IFLNK)) if name==ROOT else (False,None)
  with m.monitored(lstat_hook=occupied):refusal(lambda:call('raw',values),w.EntryRefusal);clean(w)
  need(len(m.executions)==start,'I require occupied roots to refuse before reader execution.');ownership.append('occupied root '+mode)
 for alias in (m.STATIC[0],m.DYNAMIC[0]):
  foreign=types.ModuleType('foreign_current_alias');sys.modules[alias]=foreign
  try:
   with m.monitored():refusal(lambda:call('raw',values),w.EntryRefusal);need(sys.modules[alias] is foreign and not w._BROKEN and w._ACTIVE is None,'I preserve preexisting foreign aliases.')
  finally:del sys.modules[alias]
  ownership.append('foreign preentry '+alias)
 for primary in (RuntimeError('partial'),KeyboardInterrupt('partial'),SystemExit(71)):
  count=[0]
  def interrupt(code,a,kw):
   count[0]+=1
   if count[0]==3:raise primary
   return m.REAL_EXEC(code,*a,**kw)
  with m.monitored(exec_hook=interrupt):
   if isinstance(primary,Exception):refusal(lambda:call('raw',values),w.EntryRefusal)
   else:
    error=None
    try:call('raw',values)
    except BaseException as caught:error=caught
    need(error is primary,'I preserve my exact partial-load non-Exception primary.')
   need(count[0]==3,'I require my partial-load injection.');clean(w)
  with m.monitored():good()
  ownership.append('partial load '+type(primary).__name__)
 # Both public methods share one recursion token and one broken latch.
 for outer,inner in (('raw','document'),('document','raw')):
  route='forced';chosen=positives[(outer,route)][0];inside=positives[(inner,route)][0];seen=[]
  def recurse(code,a,kw):
   if not seen:
    seen.append(w._ACTIVE);refusal(lambda:call(inner,inside),w.EntryRefusal);need(w._ACTIVE is seen[0] and seen[0] is not None and not w._BROKEN,'I retain my outer token across cross-API recursion.')
   return m.REAL_EXEC(code,*a,**kw)
  with m.monitored(exec_hook=recurse):need(semantic(call(outer,chosen))==positives[(outer,route)][1],'I preserve my outer public result.');clean(w)
  need(len(seen)==1,'I require my cross-API recursion injection.');ownership.append('shared recursion '+outer+' to '+inner)
 for effect in ('foreign_alias','foreign_factory','ordinary_cleanup','domain_cleanup','primary_interrupt_cleanup','teardown_interrupt','two_interrupts','modules_dictionary'):
  target=wrapper();original_factory=importlib.util.spec_from_file_location;installed=sys.modules;replacement=types.ModuleType('current_foreign_injected');foreign_factory=lambda *a,**kw:None;primary=KeyboardInterrupt('primary') if effect in ('primary_interrupt_cleanup','two_interrupts') else RuntimeError('primary');teardown=SystemExit(72);root_calls=[0]
  def inject(code,a,kw):
   result=m.REAL_EXEC(code,*a,**kw)
   if code.co_filename==BASE+'/reader_query_lifecycle.py':
    namespace=a[0];verify=namespace['verify']
    def action(*args):
     if effect in ('foreign_alias','ordinary_cleanup','domain_cleanup','primary_interrupt_cleanup','two_interrupts'):sys.modules[m.STATIC[0]]=replacement
     if effect=='foreign_factory':importlib.util.spec_from_file_location=foreign_factory
     if effect=='modules_dictionary':sys.modules=dict(installed)
     if effect in ('ordinary_cleanup','primary_interrupt_cleanup','two_interrupts'):raise primary
     return verify(*args)
    namespace['verify']=action
   return result
  def late_root(name):
   frame=sys._getframe(1)
   try:
    for _ in range(16):
     if frame is None:break
     if name==ROOT and frame.f_code.co_name=='_absent_root' and frame.f_code.co_filename==str(run.path('trusted_reader.py')):
      root_calls[0]+=1
      if root_calls[0]==2 and effect in ('teardown_interrupt','two_interrupts'):raise teardown
      break
     frame=frame.f_back
   finally:del frame
   return False,None
  try:
   with m.monitored(exec_hook=inject,lstat_hook=late_root):
    chosen=next(v for a,v,o,r in requests if a=='raw' and o=='domain') if effect=='domain_cleanup' else values
    error=None
    try:call('raw',chosen,target)
    except BaseException as caught:error=caught
    if effect in ('primary_interrupt_cleanup','two_interrupts'):need(error is primary,'I retain my primary non-Exception over cleanup failure.')
    elif effect=='teardown_interrupt':need(error is teardown,'I retain my cleanup non-Exception over success.')
    else:need(type(error) is target.EntryRefusal,'I refuse unclean success or ordinary/domain error as an entry failure.')
    need(target._BROKEN is True and target._ACTIVE is None,'I latch both APIs after unclean cleanup.')
    if effect in ('foreign_alias','ordinary_cleanup','domain_cleanup','primary_interrupt_cleanup','two_interrupts'):need(installed[m.STATIC[0]] is replacement,'I preserve a foreign replacement alias.')
    if effect=='foreign_factory':need(importlib.util.spec_from_file_location is foreign_factory,'I preserve a foreign replacement factory.')
    if effect=='modules_dictionary':need(sys.modules is not installed,'I preserve a foreign replacement module dictionary.')
    counts=(len(m.executions),len(m.probes))
    for api in ('raw','document'):refusal(lambda:call(api,values,target),target.EntryRefusal)
    need(counts==(len(m.executions),len(m.probes)),'I refuse both broken APIs before further probes or execution.')
  finally:
   if sys.modules is not installed:sys.modules=installed
   if installed.get(m.STATIC[0]) is replacement:del installed[m.STATIC[0]]
   if importlib.util.spec_from_file_location is foreign_factory:importlib.util.spec_from_file_location=original_factory
  need(all(n not in installed for n in m.STATIC+m.DYNAMIC),'I require remaining owned aliases to be removed.')
  with m.monitored():good()
  ownership.append(effect)
 # I consume a source-model artifact only when its parent-supplied digest binds this invocation/mode.
 source=run.source_evidence
 with m.monitored():absence=isolated_absence(run,captured,source)
 current_public_positives=[]
 with m.monitored():
  for route in fixtures_module.ROUTES:
   for api in ('raw','document'):
    value=good(api,route);result=semantic(value);values=positives[(api,route)][0];current_public_positives.append(dict(api=api,control=route,request_sha256=sha(encode(token(values))),semantic=result,semantic_sha256=sha(encode(result)),direct_semantic_sha256=sha(encode(positives[(api,route)][1]))))
 run.check('current API entire public capture replayed',len(replay)==len(requests) and any(r['outcome']=='domain' for r in replay))
 run.check('current API forbidden bindings and metadata exact',set(m.probes)<=m.ALLOWED and ROOT in m.probes and set(n for n,o in m.stat_probes)==(set(m.STAT_FILES) if sys.version_info[:2]==(3,12) else set()))
 # I sensitize every selected trust role without editing reviewed files or starting a child.
 selector=entry._CURRENT;selection_tests=[];process_calls=[];root=Path.cwd();targets=sorted({selector.CONTRACT,str(run.path('adoption.json').relative_to(root)),str(run.path('trusted_reader.py').relative_to(root)),str(run.path('reader-loader.py.txt').relative_to(root)),adoption['producer']['native_controller.py']['path'],adoption['readers']['reader_epoch.py']['path'],adoption['references']['candidate-manifest.json']['path'],adoption['references']['policy.json']['path'],str(Path(selection.summary['entry_path']).relative_to(root))})
 original_snapshot=selector._snapshot
 def forbidden_child(*a,**kw):process_calls.append(True);raise AssertionError('I refuse a child during selection-only controls.')
 with patch.object(selector.subprocess,'Popen',new=forbidden_child):
  for relative in targets:
   before=entry.select();changed=[]
   def alter(path,*a,**kw):
    value=original_snapshot(path,*a,**kw)
    if path==root/relative:changed.append(relative);return type(value)(value.path,value.raw+b' ',value.identity)
    return value
   error=None
   with patch.object(selector,'_snapshot',new=alter):
    try:entry.select()
    except BaseException as caught:error=caught
   need(type(error) is entry.CurrentSelectionRefusal and changed==[relative] and error.__cause__ is None and error.__context__ is None,'I require a changed selected trust role to refuse before source entry execution.')
   need(entry.select().summary==before.summary,'I require my same current pair after selection-only fault restoration.');selection_tests.append(dict(path=relative,refused=True,files_edited=False))
  original_boot=entry._snapshot
  def altered_external(path,*a,**kw):
   value=original_boot(path,*a,**kw);return type(value)(value.path,value.raw+b' ',value.identity)
  error=None
  with patch.object(entry,'_snapshot',new=altered_external):
   try:entry.select()
   except BaseException as caught:error=caught
  need(type(error) is entry.CurrentSelectionRefusal,'I require changed external selector code to refuse before execution.');selection_tests.append(dict(path=entry.SELECTOR,external_trust_pin=True,refused=True,files_edited=False))
 need(process_calls==[] and entry.select().summary==selection.summary,'I require selection-only controls to start no child and restore the actual current pair.')
 # I probe only unchanged snapshot startup, with two fresh selections and unchanged limits.
 startup=[]
 for action in ('help','invalid_arguments'):
  selected=entry.select();value=entry.probe(selected,action);record=selected.evidence;run.dump('startup-'+action+'.json',record);startup.append(dict(action=action,result=freeze(value),evidence=freeze(record)))
 policy_model=run.module('policy_document_controls.py','sampler1358_policy_documents');policy_composition=policy_model.run(fixtures,direct_current,run.raw('reader/reader_control_document.py'),public_call=call,public_refusal=w.DocumentRefusal)
 document_model=run.module('api_document_models.py','fourpub1352_document_models');composition=document_model.run(run,fixtures,direct_current,m,call,good,w)
 method_model=run.module('api_method_models.py','fourpub1352_method_models');methods=method_model.run(run,fixture_cases)
 result=dict(kind='current_sampler_policy_adoption',sampler_policy_composition=policy_composition,current_public_positives=current_public_positives,historical_epoch_relations=epoch_relations,direct_reader_graphs=direct_current.executions,document_composition_controls=composition,fixed_run_method_controls=methods,synthetic_constants=dict(uid=1001,gid=1002,device=5,inode=123,controller_pid=100),baseline_capture=captured['baseline'],captured_calls=captured['captured_count'],public_requests=replay,document_domain_controls=document_controls,ownership_controls=ownership,graph_records=[list(r) for r in expected],reader_files=20,graph_instances=26,selection=selection.summary,api_reader_executions=len(m.executions),api_execution_trace=list(m.executions),observed_probe_paths=sorted(set(m.probes)),stat_records=m.stat_probes,isolated_absence_guard=absence,selection_tamper_controls=selection_tests,startup=startup,raw_routes_checked=6,reported_control_documents_checked=list(fixtures_module.ROUTES),reported_documents_composed=6,other_four_whole_documents_checked=False,full_control_document_semantics_checked=False,source_model_only=True,source_host_authenticated=False,clock_authenticated=False,native_execution=False,independent_full_reader_checked=False,whole_main_approved=False,release_accepted=False)
 run.dump('adopted-api-startup.json',result);return result
