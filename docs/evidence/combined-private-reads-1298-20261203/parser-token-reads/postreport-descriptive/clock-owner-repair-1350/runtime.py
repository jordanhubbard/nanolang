"""I run one fixed reviewed worker snapshot; I grant no native acceptance."""
from pathlib import Path
import ast,copy,dataclasses,hashlib,importlib.util,io,json,os,signal,subprocess,sys,time,types
from contextlib import redirect_stdout
D=Path(__file__).resolve().parent;R=Path.cwd();B=D.parent;K='owner1350-complete'
KEYS=('control','ready_raw','run_raw','manifest_raw','inventory_raw','policy_raw','prepared_raw','control_raw','owner_raw','streams','index_rows')
def sha(raw):return hashlib.sha256(raw).hexdigest()
def encode(value):return (json.dumps(value,sort_keys=True,ensure_ascii=True,allow_nan=False)+'\n').encode()
def frozen(value):return json.loads(encode(value))
def need(ok,message='I refuse my reviewed adoption worker.'):
 if not ok:raise RuntimeError(message)
def load(raw,name,path,*,namespace=None):
 need(name not in sys.modules);m=types.ModuleType(name);m.__file__=str(path)
 if namespace:m.__dict__.update(namespace)
 sys.modules[name]=m
 try:exec(compile(raw,str(path),'exec',dont_inherit=True,optimize=sys.flags.optimize),m.__dict__)
 except BaseException:
  if sys.modules.get(name) is m:del sys.modules[name]
  raise
 return m
class DiagnosticChannel:
 def __init__(self,run,name,limit=8*1024**2):
  need(run.stage=='source-model' and name=='source-model.json');self.run=run;self.name=name;self.limit=limit;self.stream=(run.output/name).open('x+b',buffering=0);self.fd=self.stream.fileno();self.written=False
 def write(self,value):
  need(not self.written);record=dict(cap_bytes=self.limit,closed=False,complete=False);primary=None;overflow=False
  try:
   raw=encode(value);overflow=len(raw)>self.limit
   if overflow:
    if self.run.first_failure is None:self.run.first_failure=dict(type='ReceiptTooLarge',message='I refuse my source receipt byte cap.',stage='receipt')
    raw=encode(dict(complete=False,first_failure=self.run.first_failure,omitted_bytes=len(raw),omitted_sha256=sha(raw)));need(len(raw)<=65536)
   count=self.stream.write(raw);need(count==len(raw));self.stream.flush();self.stream.seek(0);stored=self.stream.read(self.limit+1);need(stored==raw);record.update(bytes=len(stored),sha256=sha(stored),complete=True);self.written=True
   need(not overflow,'I refuse my source receipt byte cap.')
  except BaseException as error:
   primary=error;record['error_type']=type(error).__name__
   if self.run.first_failure is None:self.run.first_failure=dict(type=type(error).__name__,message='I fail my bounded diagnostic channel.',stage='receipt')
   try:self.stream.seek(0);stored=self.stream.read(self.limit+1);record.update(bytes=len(stored),sha256=sha(stored))
   except BaseException:record['readback_failed']=True
   raise
  finally:
   close_error=None
   try:
    self.stream.close();closed=False
    try:os.fstat(self.fd)
    except OSError as error:closed=error.errno==9
    need(closed and self.stream.closed,'I require my diagnostic descriptor to be closed after fence exit.');record['closed']=True
   except BaseException as error:record['close_error_type']=type(error).__name__;close_error=error
   self.run.artifacts[self.name]=record
   if close_error is not None:
    if primary is None:raise close_error
    try:primary.add_note('I also fail my diagnostic channel close.')
    except BaseException:pass
 def close_unused(self):
  if not self.stream.closed:self.stream.close()
class Run:
 def __init__(self):
  need(len(sys.argv)==5);self.stage=sys.argv[1];self.output=Path(sys.argv[2]);self.invocation_sha=sys.argv[3];need(self.stage in ('baseline-clock','baseline-entry','baseline-selector','source-model','adopted-api-startup'))
  need(self.output.is_absolute() and self.output==self.output.resolve(strict=True) and self.output.is_relative_to(D/'runs'))
  raw=(B/(K+'-invocation.json')).read_bytes();need(sha(raw)==self.invocation_sha);self.invocation=json.loads(raw);i=self.invocation
  need(i['kind']==K and i['exit_code']==0 and i['timed_out'] is False and i['seconds']<900 and i['sources_unchanged'] is True and i['source_before_sha256']==i['source_after_sha256'] and i['tools']==['Read','Glob','Grep'] and i['restricted'] is True and i['mcp_servers']==[] and i['nested_agents_allowed'] is False and i['source_edits_allowed'] is False)
  rr=(B/(K+'-review.json')).read_bytes();p=(B/(K+'-prompt.txt')).read_bytes();v=json.loads(rr)['structured_output'];need(sha(rr)==i['review_sha256'] and sha(p)==i['prompt_sha256'] and v['verdict']=='approve' and 'modeled owner-boundary repair complete' in v['scope'] and all(f['severity'].lower() in ('low','info','advisory') for f in v['findings']))
  self.reviewed=i['source_before_sha256'];self.checks=[];self.records=[];self.serial=0;self.artifacts={};self.first_failure=None
  self.config=json.loads(self.path_raw(D/'collection-inputs.json'));self.raws={}
  self.source_evidence=None
  if self.stage=='adopted-api-startup':
   need(len(sys.argv[4])==64 and all(c in '0123456789abcdef' for c in sys.argv[4]));need(self.output.name.startswith('adopted-api-startup-'))
   source=self.output.parent/self.output.name.replace('adopted-api-startup-','source-model-',1)/'source-model.json';raw=source.read_bytes();need(sha(raw)==sys.argv[4]);self.source_evidence=json.loads(raw)
  else:need(sys.argv[4]=='none')
  for p,h in self.reviewed.items():need(sha((R/p).read_bytes())==h,'I require my complete review input map before worker execution.')
  for n,p in self.config['paths'].items():self.raws[n]=self.path_raw(R/p)
  e=self.config['interpreters'][sys.version.split()[0]];need(sys.executable==e['executable'] and sys.version==e['sys_version'] and sha(Path(sys.executable).read_bytes())==e['executable_sha256'])
  need(sys.flags.isolated==sys.flags.no_site==sys.flags.no_user_site==sys.flags.ignore_environment==sys.flags.dont_write_bytecode==sys.flags.safe_path==1 and sys.flags.optimize in (0,1) and 'site' not in sys.modules)
  need(self.config['external_entries']=={n:dict(path=self.config['paths'][n],bytes=len(self.raws[n]),sha256=sha(self.raws[n])) for n in ('selected_epoch.py','selection.py')})
 def path_raw(self,path):
  path=Path(path);rel=str(path.relative_to(R));need(rel in self.reviewed);raw=path.read_bytes();need(sha(raw)==self.reviewed[rel]);return raw
 def raw(self,key):return self.raws[key]
 def path(self,key):return R/self.config['paths'][key]
 def check(self,label,ok):
  need(ok,label);self.checks.append(label)
 def raised(self,label,action,kind,identity=None):
  error=None
  try:action()
  except BaseException as caught:error=caught
  self.check(label,error is identity if identity is not None else type(error) is kind);return error
 def module(self,key,label,*,path=None,namespace=None):
  self.serial+=1;return load(self.raw(key),label+str(self.serial),self.path(key) if path is None else path,namespace=namespace)
 def final_pins(self):
  for p,h in self.reviewed.items():need(sha((R/p).read_bytes())==h,'I require my complete review input map after worker execution.')
  for n,p in self.config['paths'].items():self.check('final input '+n,sha((R/p).read_bytes())==self.reviewed[p])
 def summary(self):
  return dict(stage=self.stage,version=sys.version,executable=sys.executable,optimized=bool(sys.flags.optimize),flags={n:getattr(sys.flags,n) for n in ('isolated','no_site','dont_write_bytecode','safe_path','ignore_environment','optimize')},new_checks=self.checks,producer_source_model_only=self.stage=='source-model',native_execution=False,source_host_authenticated=False,clock_authenticated=False,independent_full_reader_checked=False,whole_main_approved=False,release_accepted=False)
 def diagnostic_channel(self):return DiagnosticChannel(self,'source-model.json')
 def dump(self,name,value):
  p=self.output/name
  with p.open('x') as out:json.dump(value,out,indent=2,sort_keys=True);out.write('\n')
def invoke_main(module,argv=None):
 saved=sys.argv[:];out=io.StringIO()
 try:
  if argv is not None:sys.argv=argv
  with redirect_stdout(out):value=module.main()
 finally:sys.argv=saved
 if value is None:
  text=out.getvalue();need(bool(text));value=json.loads(text)
 else:need(out.getvalue()=='')
 return frozen(value)
def baseline(run):
 if run.stage=='baseline-clock':
  m=run.module('baseline-clock/check.py','preserved_clock');value=invoke_main(m,[str(run.path('baseline-clock/check.py')),str(run.path('baseline-clock/pins.json'))]);run.check('clock baseline unchanged1201+1269+4358',value['complete'] is True and value['count']==len(value['checks'])==1201 and len(value['preserved_raw_checks'])==1269 and len(value['preserved_source_data_checks'])==4358)
 elif run.stage=='baseline-entry':
  m=run.module('baseline-entry/check.py','preserved_entry');value=invoke_main(m);run.check('entry baseline unchanged2119+4358',value['complete'] is True and value['count']==len(value['checks'])==2119 and value['direct_controls']==4358)
 else:
  original=run.raw('baseline-selector/check.py').decode();adapted=run.raw('legacy-selection-check.py.txt').decode();delta=json.loads(run.raw('legacy-selection-edit.json'));at=delta['position_chars'];run.check('one output relocation input',original.count(delta['before'])==1 and original[at:at+len(delta['before'])]==delta['before']);run.check('one exact output relocation and inverse',adapted==original[:at]+delta['after']+original[at+len(delta['before']):] and adapted[:at]+delta['before']+adapted[at+len(delta['after']):]==original)
  m=run.module('legacy-selection-check.py.txt','preserved_selector',namespace={'OUTPUT_ROOT':str(run.output/'historical-runs')});m.__file__=str(run.path('baseline-selector/check.py'));m.D=run.path('baseline-selector/check.py').parent
  value=invoke_main(m);run.check('selector baseline original205checks',value['complete'] is True and value['count']==len(value['checks'])==205)
 return value
def main():
 run=Run();result=run.summary();result['complete']=False;primary=None
 try:
  if run.stage.startswith('baseline-'):result['baseline']=baseline(run)
  else:
   helper=run.module('source_model.py' if run.stage=='source-model' else 'api_models.py','clock_adoption_worker')
   result['evidence']=helper.run(run)
  run.final_pins();result.update(run.summary(),complete=True)
 except BaseException as error:
  primary=error;result['error_type']=type(error).__name__;result['first_failure']=run.first_failure;result['source_frames']=[]
  try:result['error_message']=run.first_failure['message'] if run.first_failure is not None else str(error)[:4096]
  except BaseException:result['error_message']='I cannot render my worker failure.'
  tb=error.__traceback__
  while tb:result['source_frames'].append([tb.tb_frame.f_code.co_filename,tb.tb_frame.f_code.co_name,tb.tb_lineno]);tb=tb.tb_next
  result.update(run.summary(),complete=False);raise
 finally:result['artifacts']=run.artifacts;result['first_failure']=run.first_failure;print(json.dumps(result,sort_keys=True,separators=(',',':')),flush=True)
if __name__=='__main__':main()
