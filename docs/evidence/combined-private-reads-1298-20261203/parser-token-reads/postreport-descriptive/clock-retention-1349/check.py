"""I qualify reported original-clock relations; I execute no producer/native body."""
from pathlib import Path
import ast,copy,dataclasses,hashlib,json,sys,types
from contextlib import ExitStack
from unittest.mock import patch
D=Path(__file__).resolve().parent;checks=[];cases=[];variants=[];diagnostics=[];captured={}
def need(label,ok):
 if not ok:raise AssertionError(label)
 checks.append(label)
def sha(raw):return hashlib.sha256(raw).hexdigest()
def encode(v):return (json.dumps(v,indent=2,ensure_ascii=True,allow_nan=False)+'\n').encode()
def raised(label,fn,kind):
 try:fn()
 except BaseException as e:need(label,type(e) is kind);return e
 raise AssertionError('I expected refusal: '+label)
def module(name,raw,path):
 need('fresh trusted module '+name,name not in sys.modules);m=types.ModuleType(name);m.__file__=str(path);sys.modules[name]=m;exec(compile(raw,str(path),'exec',dont_inherit=True,optimize=sys.flags.optimize),m.__dict__);return m

def preserved(config,sources):
 path=(D/config['paths']['previous_check']).resolve(strict=True);m=module('clock1349_predecessor_check',sources['previous_check'],path);original=m.module
 def capture_module(name,raw,path):
  result=original(name,raw,path)
  if name=='rawlife_test_cases':
   run=result.run
   def wrapper(h,models):captured.update(h=h,model_class=type(models));return run(h,models)
   result.run=wrapper
  return result
 m.module=capture_module;saved=sys.argv[:]
 try:sys.argv=[str(path),str((D/config['paths']['previous_config']).resolve(strict=True))];report=m.main()
 finally:sys.argv=saved
 need('unchanged complete predecessor1269plus4358',report['complete'] is True and report['count']==len(report['checks'])==1269 and report['preserved_source_data_count']==len(report['preserved_source_data_checks'])==4358 and bool(captured))
 report=dict(report,checks=tuple(report['checks']),preserved_source_data_checks=tuple(report['preserved_source_data_checks']))
 return m,report

def source_checks(sources):
 builder=module('clock1349_pinned_epoch_builder',sources['epoch_builder.py.txt'],D/'epoch_builder.py.txt');manifest=json.loads(sources['candidate-manifest.json']);before={n:sources['original/'+n] for n in manifest['files']};bodies={n:sources['successor/'+n] for n in manifest['files']}
 args=(sources['scanner'],sources['baseline_policy'],before,bodies,sources['policy.json'],sources['epoch-build-pins.json'],sources['call-census.json'],sources['execution-domain-pins.json']);actual=builder.build(*args)
 need('unchanged scanner reproduces manifest report census byte for byte',actual==(sources['candidate-manifest.json'],sources['static-inventory.json'],sources['call-census.json']))
 oldpins=json.loads(sources['v4_epoch_pins']);newpins=json.loads(sources['epoch-build-pins.json']);need('no sanctioned site/exclusion/classification/execution-pin drift',{k:v for k,v in newpins.items() if k!='files'}=={k:v for k,v in oldpins.items() if k!='files'})
 need('only native producer file changed',[n for n in bodies if bodies[n]!=sources['v4/'+n]]==['native_controller.py'])
 steps=json.loads(sources['producer-delta.json']);text=sources['v4/native_controller.py'].decode();states=[]
 for s in steps['steps']:
  at=s['position_chars'];need('exact source stage input '+s['function'],sha(text.encode())==s['before_sha256'] and text.count(s['before'])==1 and text[at:at+len(s['before'])]==s['before']);states.append(text);text=text[:at]+s['after']+text[at+len(s['before']):];need('exact source stage output '+s['function'],sha(text.encode())==s['after_sha256'] and text.count('\n')==states[-1].count('\n'))
 need('whole source forward',text.encode()==bodies['native_controller.py'])
 for s,prior in reversed(list(zip(steps['steps'],states))):
  at=s['position_chars'];need('inverse source exact span '+s['function'],text[at:at+len(s['after'])]==s['after']);text=text[:at]+s['before']+text[at+len(s['after']):];need('inverse exact original stage '+s['function'],text==prior)
 need('whole source inverse',text.encode()==sources['v4/native_controller.py'])
 oldc=json.loads(sources['v4_call_census']);newc=json.loads(sources['call-census.json']);need('same call count',len(oldc['after'])==len(newc['after']));diff=[]
 for a,z in zip(oldc['after'],newc['after']):
  if a==z:continue
  need('only2dataupdate call-node changes',a['file']==z['file']=='native_controller.py' and a['expression']==z['expression']=='data.update' and a['symbol']==z['symbol'] in ('live_fixture_control','alarm_fixture_control') and {k for k in a if a[k]!=z[k]}=={'ast_sha256','span'} and a['span'][:3]==z['span'][:3] and z['span'][3]-a['span'][3]==len(',finish_request_ns=finish_request'));diff.append(a['symbol'])
 need('both intended calls changed',sorted(diff)==['alarm_fixture_control','live_fixture_control'])
 policy=json.loads(sources['policy.json']);oldpolicy=json.loads(sources['v4_policy']);need('unchanged static policy except native file bytes/hash',{k:v for k,v in policy.items() if k!='files'}=={k:v for k,v in oldpolicy.items() if k!='files'})
 for n,row in policy['files'].items():
  need('same source role and reason '+n,{k:v for k,v in row.items() if k not in ('bytes','sha256')}=={k:v for k,v in oldpolicy['files'][n].items() if k not in ('bytes','sha256')})
  need('same file outside native '+n,n=='native_controller.py' or row==oldpolicy['files'][n])
 oldtree=ast.parse(sources['v4/native_controller.py']);newtree=ast.parse(bodies['native_controller.py'])
 for name in ('live_fixture_control','alarm_fixture_control'):
  a=next(n for n in oldtree.body if isinstance(n,ast.FunctionDef) and n.name==name);z=next(n for n in newtree.body if isinstance(n,ast.FunctionDef) and n.name==name);clock=[n for n in ast.walk(z) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='finish_request' for t in n.targets)];need('one exact original clock '+name,len(clock)==1 and ast.unparse(clock[0].value)=='capture.now_ns()');targets=[n for n in ast.walk(z) if isinstance(n,ast.Call) and any(k.arg=='finish_request_ns' for k in n.keywords)]
  need('exact original local binder and data forwarding '+name,len(targets)==2 and sorted(ast.unparse(n.func) for n in targets)==['data.update','io.protocol.checks.'+('bind_negative_lifecycle' if name.startswith('live') else 'bind_alarm_lifecycle')] and all(isinstance(k.value,ast.Name) and k.value.id=='finish_request' for n in targets for k in n.keywords if k.arg=='finish_request_ns'))
  q=[n for n in ast.walk(z) if isinstance(n,ast.Call) and ast.unparse(n.func)=='fixture.command' and n.args and isinstance(n.args[0],ast.Constant) and n.args[0].value=='q'];need('q retains original exact deadline '+name,len(q)==1 and ast.unparse(q[0].args[1])=='finish_request + 2 * NS')
  for n in ast.walk(z):
   if isinstance(n,ast.Call) and ast.unparse(n.func)=='data.update':n.keywords=[k for k in n.keywords if k.arg!='finish_request_ns']
  need('whole function AST inverse '+name,ast.dump(a,include_attributes=False)==ast.dump(z,include_attributes=False))
 return builder

def main():
 config=json.loads(Path(sys.argv[1]).read_bytes());sources={n:(D/p).read_bytes() for n,p in config['paths'].items()}
 for n,h in config['files'].items():need('configured input '+n,sha(sources[n])==h)
 e=config['interpreters'][sys.version.split()[0]];need('exact interpreter',sys.executable==e['executable'] and sys.version==e['sys_version'] and sha(Path(sys.executable).read_bytes())==e['executable_sha256']);need('isolated real flags',sys.flags.isolated==sys.flags.no_site==sys.flags.no_user_site==sys.flags.ignore_environment==sys.flags.dont_write_bytecode==sys.flags.safe_path==1 and sys.flags.optimize in (0,1) and 'site' not in sys.modules)
 old,report=preserved(config,sources);loader=module('clock1349_trusted_loader',sources['reader-loader.py.txt'],D/'reader-loader.py.txt');pinned=loader.Pinned(D/'readers',{n:sources['reader/'+n] for n in config['readers']},config['readers']);primary=None
 try:
  document=pinned.load();graph=pinned.graph(document);plan=json.loads(sources['loader-plan.json']);need('actual25instances19files',len(graph)==25 and {f for m,f in graph.values()}==set(config['readers']) and len(config['readers'])==19 and [(r['alias'],r['file']) for r in pinned.executed]==[(r['alias'],r['file']) for r in plan['expected_execution_order']]);need('all actual Buffers',all(type(m.__loader__) is loader.Buffer and m.__loader__.owner is pinned and Path(m.__file__)==D/'readers'/f for m,f in graph.values()))
  k=document.raw_lifecycle;need('reader pins exact new manifest and policy',k.epoch.MANIFEST_SHA256==sha(sources['candidate-manifest.json']) and k.epoch.POLICY_SHA256==sha(sources['policy.json']))
  models=module('clock1349_data_models',sources['models.py.txt'],D/'models.py.txt');tests=module('clock1349_tests',sources['tests.py.txt'],D/'tests.py.txt');previous=captured['h'];death=old.selected_death(sources['death_sampler'],k.held.status,(D/config['paths']['death_sampler']).resolve(strict=True));baseh=types.SimpleNamespace(document=document,owner_model=previous.owner_model,base_arguments=previous.base_arguments,death=death,encode=encode,sha=sha)
  raw_flags={'reported_query_relations_match','reported_retained_order_relations_match','reported_original_finish_request_bound','original_finish_request_clock_observed','original_finish_request_ordering_bound','actual_owner_custody_checked','native_policies_cross_bound','sampler_full_status_checked','caller_outcome_authenticated','source_host_authenticated','clock_authenticated','signal_census_checked','raw_control_semantics_checked','full_artifact_reference_closure_checked','independent_full_reader_checked','whole_main_approved','native_execution','platform_accepted','security_accepted','release_accepted'}
  h=types.SimpleNamespace(document=document,previous=previous,need=need,raised=raised,encode=encode,sha=sha,module=module,sources=sources,cases=cases,variants=variants,diagnostics=diagnostics,raw_flags=raw_flags);banned=[];targets=[(k.forced,['verify_binding','bind_finalized']),(k.forced.custody,['bind_streams']),(k.held,['verify_binding','bind_finalized']),(k.held.status,['verify_binding']),(k.forced.status,['verify_binding'])]
  with old.fence() as hits,ExitStack() as stack:
   for obj,names in targets:
    for name in names:
     def fail(*a,_name=name,**kw):banned.append(_name);raise AssertionError('I refuse a producer binding call.')
     stack.enter_context(patch.object(obj,name,new=fail))
   source_checks(sources);tests.run(h,models.Models(h,captured['model_class'](baseh)));need('no IO/process/network/signal/thread/clock fence hits',hits==[]);need('no banned binding calls outside catches',banned==[])
  need('source graph unchanged after new semantic cases',pinned.graph(document)==graph)
  need('immutable final preserved1269plus4358 snapshots',type(report['checks']) is tuple and type(report['preserved_source_data_checks']) is tuple and len(report['checks'])==1269 and len(report['preserved_source_data_checks'])==4358 and report['checks'] is not old.checks)
  for n,digest in config['files'].items():need('final configured input '+n,sha((D/config['paths'][n]).read_bytes())==digest)
  return dict(complete=True,count=len(checks),checks=checks,cases=cases,variants=variants,diagnostics=diagnostics,preserved_raw_checks=report['checks'],preserved_source_data_checks=report['preserved_source_data_checks'],source_records=pinned.executed,graph_instances=25,graph_files=19,version=sys.version,executable=sys.executable,optimized=bool(sys.flags.optimize),flags={n:getattr(sys.flags,n) for n in ('isolated','no_site','dont_write_bytecode','safe_path','ignore_environment','optimize')},six_route_positives_and_selected_clock_guards_checked=True,other_four_whole_documents_checked=False,producer_functions_executed=False,production_reader_selected=False,original_finish_request_clock_observed=False,original_finish_request_ordering_bound=False,whole_control_executed=False,actual_owner_custody_checked=False,native_execution=False,source_host_authenticated=False,clock_authenticated=False,independent_full_reader_checked=False,whole_main_approved=False,release_accepted=False)
 except BaseException as error:primary=error;raise
 finally:
  try:pinned.close()
  except BaseException:
   if primary is None:raise
if __name__=='__main__':
 report=dict(complete=False,checks=checks,cases=cases,variants=variants,diagnostics=diagnostics)
 try:report=main()
 finally:report['count']=len(checks);print(json.dumps(report,sort_keys=True,separators=(',',':')),flush=True)
