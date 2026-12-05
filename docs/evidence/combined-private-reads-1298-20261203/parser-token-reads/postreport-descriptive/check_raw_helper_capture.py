"""I test reported capture schemas using actual serializer ASTs with modeled IO."""
import ast,builtins,contextlib,copy,dataclasses,hashlib,importlib.util,json,os,sys
from pathlib import Path
from unittest.mock import patch
B=Path(__file__).resolve().parent
if os.statvfs(B).f_favail<=1000:raise RuntimeError('I require evidence inodes.')
checks=[]
def check(name,ok):
 if not ok:raise RuntimeError('I fail raw helper capture control: '+name)
 checks.append(dict(name=name,passed=True))
def sha(raw):return hashlib.sha256(raw).hexdigest()
def body(value):return (json.dumps(value,indent=2)+'\n').encode()
def load(name):
 spec=importlib.util.spec_from_file_location(name,B/(name+'.py'));m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
for name in ('reader_git_tree','reader_source','reader_roots','reader_admission','helper_build_argv','reader_inputs','helper_command_deadline','reader_helper_capture'):m=load(name)
ns={'__file__':str(B/'raw-helper-capture-model.py.txt')};exec(compile(Path(ns['__file__']).read_bytes(),'<trusted-source-capture-model>','exec'),ns);model=ns['model'];schema=json.loads((B/'raw-helper-capture-schema.json').read_bytes())
for name,digest in schema['source_sha256'].items():check('design source unchanged '+name,sha((B/name).read_bytes())==digest)
for field,constant in [('manifest_keys','ROOT_KEYS'),('process_keys','PROCESS_KEYS'),('channel_keys','CHANNEL_KEYS'),('owner_keys','OWNER_KEYS'),('exit_keys','EXIT_KEYS')]:check('source-derived exact schema '+field,set(schema[field])==set(getattr(m,constant)))
def refuse(label,action):
 caught=None
 try:action()
 except Exception as e:caught=e
 check(label,type(caught) is m.CaptureRefusal and caught.args==('I refuse my reported helper capture.',) and caught.__cause__ is None and caught.__context__ is None and caught.__suppress_context__ is False)
 return caught
results=[]
for stdout,stderr in ((b'',b''),(b'abc',b''),(b'',b'error'),(b'\xff\0binary',b'nonempty')):
 a=model(stdout,stderr)
 with contextlib.ExitStack() as stack:
  spies=[stack.enter_context(patch.object(obj,name,side_effect=RuntimeError('I forbid capture-kernel IO.'))) for obj,name in ((builtins,'open'),(os,'open'),(Path,'read_bytes'))];r=m.verify(*a)
 check('actual serializer model accepted '+repr((stdout,stderr)),(r.stdout_bytes,r.stderr_bytes)==(len(stdout),len(stderr)) and r.stdout_sha256==sha(stdout) and r.stderr_sha256==sha(stderr) and all(x.call_count==0 for x in spies));results.append(r)
 for field in dataclasses.fields(r):
  if field.type is bool:check('authority flag '+field.name,getattr(r,field.name) is (field.name=='reported_capture_relations_match'))
check('empty streams hashes valid',results[0].stdout_sha256==results[0].stderr_sha256==sha(b''))
for row in schema['command_instances']:
 directory='/source/'+row['stdout'].rsplit('/',1)[0];a=model(b'x',b'',label=row['label'],capture=directory);r=m.verify(*a);check('all ten labels/folders '+row['folder']+':'+row['directory'],r.label==row['label'] and r.pid==101)
a=model(b'abc',b'def');baseline=json.loads(a[0])
def altered(change):
 value=copy.deepcopy(baseline);change(value);return (body(value),*a[1:])
def bad(label,change):refuse(label,lambda:m.verify(*altered(change)))
row=lambda v:v['processes'][0]
parts=[('root',lambda v:v),('process',row),('owner',lambda v:v['controller_owner']),('exit',lambda v:row(v)['exit_observation']),*[(name+'-channel',lambda v,name=name:row(v)['channels'][name]) for name in ('stdout','stderr')],*[(name+'-file',lambda v,name=name:row(v)['files'][name]) for name in ('stdout','stderr')]]
for label,get in parts:
 for key in get(baseline):bad('missing '+label+'/'+key,lambda v,get=get,key=key:get(v).pop(key))
 bad('extra '+label,lambda v,get=get:get(v).__setitem__('unknown',False))
for key,value in [('kind','foreign'),('clock','CLOCK_REALTIME'),('memory_prefix_limit',True),('memory_prefix_limit',1),('callback_memory_bounded_by_pump',True),('descriptive_only',1),('acceptance',0),('processes',[]),('ticks',[1]),('ticks',[200,100]),('ticks',[True,True])]:bad('root value '+key+repr(value),lambda v,key=key,value=value:v.__setitem__(key,value))
for key,value in [('pid',True),('pid',0),('returncode',False),('returncode',1),('setup_error','private'),('capture_complete',1),('cwd','/other'),('label','other'),('argv',['/different']),('spawn_start_ns',True),('spawn_returned_ns',0),('terminal_ns',None),('terminal_ns',1<<127),('forced_actions',[{}]),('callback_errors',[{}]),('callback_brackets',[{}]),('io_errors',[{}])]:bad('process value '+key,lambda v,key=key,value=value:row(v).__setitem__(key,value))
for name in ('stdout','stderr'):
 for key,value in [('registered',True),('nonblocking',1),('end','read_failed'),('retention_valid',1),('memory_truncated',True),('retention_limit',True),('retention_limit',1),('limit_exceeded',True),('retained_bytes',False),('retained_bytes',0),('total_bytes',True),('first_read_zero_ns',None),('end_ns',0),('eof_processing_complete_ns',None)]:bad('channel '+name+'/'+key,lambda v,name=name,key=key,value=value:row(v)['channels'][name].__setitem__(key,value))
 for key,value in [('path','/other'),('bytes',False),('bytes',0),('bytes',m.MAX_STREAM+1),('sha256','f'*64),('sha256','F'*64)]:bad('file '+name+'/'+key,lambda v,name=name,key=key,value=value:row(v)['files'][name].__setitem__(key,value))
 values=list(a);values[1 if name=='stdout' else 2]=b'xyz';refuse('same-size actual byte mutation '+name,lambda values=values:m.verify(*values))
for key in baseline['controller_owner']:
 if key=='initial_dispositions':continue
 value=baseline['controller_owner'][key];replacement=not value if type(value) is bool else 1 if value is None or type(value) is int else [1]
 bad('owner policy '+key,lambda v,key=key,replacement=replacement:v['controller_owner'].__setitem__(key,replacement))
for key in row(baseline)['exit_observation']:
 value=row(baseline)['exit_observation'][key];replacement=not value if type(value) is bool else 1 if value is None else [1] if type(value) is list else 'foreign'
 bad('non-notice exit policy '+key,lambda v,key=key,replacement=replacement:row(v)['exit_observation'].__setitem__(key,replacement))
for signals in ({},{'1':'SIG_DFL','2':'SIG_DFL','15':'SIG_DFL'},{'1':'SIG_DFL','2':'default_int_handler','15':'SIG_DFL','01':'SIG_DFL'},{'1':'SIG_DFL','2':'default_int_handler','15':'SIG_DFL','129':'SIG_DFL'},{'1':'SIG_DFL','2':'default_int_handler','15':'SIG_DFL','9':'foreign'},{'1':'SIG_DFL','2':'default_int_handler','15':'SIG_DFL','9':'default_int_handler'}):bad('reported disposition map',lambda v,signals=signals:v['controller_owner'].__setitem__('initial_dispositions',signals))
# I bind the requested budget at the new API boundary, including exact/one-over cases.
for seconds in (1,7,60):
 v=copy.deepcopy(baseline);end=row(v)['spawn_start_ns']+seconds*10**9;row(v)['terminal_ns']=end;v['ticks'][-1]=end
 values=[body(v),*a[1:]];values[-1]=seconds
 check('reported exact requested deadline '+str(seconds),m.verify(*values).wait_deadline_ns==end)
 row(v)['terminal_ns']=end+1;v['ticks'][-1]=end+1;values[0]=body(v)
 refuse('reported one over requested deadline '+str(seconds),lambda values=values:m.verify(*values))
# Constant-clock equality and reported repeated PIDs are valid; this is no native census.
v=copy.deepcopy(baseline);p=row(v);stamp=p['spawn_returned_ns'];p['terminal_ns']=stamp
for c in p['channels'].values():c.update(first_read_zero_ns=stamp,end_ns=stamp,eof_processing_complete_ns=stamp)
v['ticks']=[stamp,stamp];check('equal monotonic observations admitted',m.verify(body(v),*a[1:]).completion_ns==stamp)
v=copy.deepcopy(baseline);v['ticks']=[row(v)['spawn_returned_ns']]*(m.MAX_TICKS-1)+[row(v)['terminal_ns']];v['controller_owner']['initial_dispositions']={str(n):'default_int_handler' if n==2 else 'SIG_DFL' for n in range(1,129)};v['processes'][0]['argv']=['x'*4096]*64;max_args=(body(v),a[1],a[2],a[3],tuple(v['processes'][0]['argv']),*a[5:]);maximum=m.verify(*max_args);check('full maximum journal/signal/argv schema',maximum.tick_count==m.MAX_TICKS and maximum.initial_signal_dispositions==128 and maximum.signal_census_checked is False)
v['ticks'].extend([row(v)['terminal_ns']]*2);refuse('even journal beyond maximum',lambda:m.verify(body(v),*max_args[1:]))
# Raw byte maximum is independent of manifest padding and of constructor counts.
max_stream=b'x'*m.MAX_STREAM;maximum=m.verify(*model(max_stream,max_stream));check('both actual maximum stream buffers',maximum.stdout_bytes==maximum.stderr_bytes==m.MAX_STREAM)
for number in (1,2):
 values=list(a);values[number]=b'x'*(m.MAX_STREAM+1)
 with patch.object(m.inputs,'_json',side_effect=RuntimeError('I must refuse before decoding.')) as decoder:refuse('stream one over before decoder '+str(number),lambda values=values:m.verify(*values));check('stream decoder not called',decoder.call_count==0)
padded=b' '*(m.MAX_MANIFEST-2)+b'{}';check('actual unchanged JSON parser maximum manifest envelope',m.inputs._json(padded,m.MAX_MANIFEST)=={})
values=list(a);values[0]=padded+b' '
with patch.object(m.inputs,'_json',side_effect=RuntimeError('I must refuse before decoding.')) as decoder:refuse('manifest one over before decoder',lambda:m.verify(*values));check('manifest decoder not called',decoder.call_count==0)
for raw in (a[0]+b' ',b'{"x":1,"x":2}',b'{"x":1.0}',b'{"x":NaN}',b'{"x":"\\ud800"}',b'{"x":"\xff"}',b'{"x":'+str(1<<127).encode()+b'}'):
 values=list(a);values[0]=raw;refuse('strict JSON/canonical envelope',lambda values=values:m.verify(*values))
for position,invalid in ((3,'bad_label'),(3,True),(4,list(a[4])),(4,()),(4,('x'*4097,)),(5,'relative'),(6,'/a/../b'),(7,True),(7,0),(7,61)):
 values=list(a);values[position]=invalid;refuse('expected argument admission '+str(position),lambda values=values:m.verify(*values))
for cap in ('MAX_MANIFEST','MAX_STREAM','MAX_TICKS','MAX_SIGNALS'):
 with patch.object(m,cap,True):refuse('typed cap '+cap,lambda:m.verify(*a))
with patch.object(m.inputs,'_json',side_effect=RuntimeError('private path/credentials')):refuse('private ordinary failure',lambda:m.verify(*a))
try:raise RuntimeError('private outer context')
except RuntimeError:refuse('active outer exception privacy',lambda:m.verify(b'{}',*a[1:]))
for error in (KeyboardInterrupt('private'),SystemExit(19)):
 with patch.object(m.inputs,'_json',side_effect=error):
  caught=None
  try:m.verify(*a)
  except BaseException as e:caught=e
  check('interrupt identity '+type(error).__name__,caught is error)
try:results[0].pid=0
except dataclasses.FrozenInstanceError:check('frozen result slots',not hasattr(results[0],'__dict__'))
else:raise RuntimeError('I lost frozen results.')
print(json.dumps(dict(kind='single_helper_capture_source_data_controls',count=len(checks),checks=checks,results=[dataclasses.asdict(r) for r in results],actual_source_methods_with_modeled_IO=True,source_hashes=ns['SOURCE_HASHES'],full_controller_import_executed=False,actual_Pump_or_owner_constructed=False,temporary_FD_models_created=False,ten_command_caller_integrated=False,source_host_authenticated=False,native_execution=False,release_accepted=False),sort_keys=True))
