"""I collect one fixed20-worker source/data cohort after actual complete review."""
from pathlib import Path
import datetime,hashlib,json,os,selectors,signal,subprocess,sys,time
D=Path(__file__).resolve().parent;R=Path.cwd();B=D.parent;K='owner1350-complete'
STAGES=('baseline-clock','baseline-entry','baseline-selector','source-model','adopted-api-startup')
SECONDS=180;CLEANUP=2;CAPS={'stdout':32*1024**2,'stderr':1024**2}
def need(ok,label):
 if not ok:raise RuntimeError(label)
def sha(raw):return hashlib.sha256(raw).hexdigest()
def pins(names):return {n:sha((R/n).read_bytes()) for n in names}
def write(path,value):
 with path.open('x') as stream:json.dump(value,stream,sort_keys=True,indent=2);stream.write('\n')
def review():
 iraw=(B/(K+'-invocation.json')).read_bytes();i=json.loads(iraw);rr=(B/(K+'-review.json')).read_bytes();pr=(B/(K+'-prompt.txt')).read_bytes();v=json.loads(rr)['structured_output']
 need(i['kind']==K and i['exit_code']==0 and i['timed_out'] is False and i['seconds']<900 and i['sources_unchanged'] is True and i['source_before_sha256']==i['source_after_sha256'] and i['tools']==['Read','Glob','Grep'] and i['restricted'] is True and i['mcp_servers']==[] and i['nested_agents_allowed'] is False and i['source_edits_allowed'] is False,'I require my actual restricted COMPLETE invocation.')
 need(sha(rr)==i['review_sha256'] and sha(pr)==i['prompt_sha256'] and v['verdict']=='approve' and 'modeled owner-boundary repair complete' in v['scope'] and all(f['severity'].lower() in ('low','info','advisory') for f in v['findings']),'I require actual COMPLETE approval and unchanged review custody.')
 need(pins(i['source_before_sha256'])==i['source_before_sha256'],'I refuse changed review inputs before collection.')
 return i,sha(iraw)
def worker(argv,directory,env,row):
 process=None;selector=None;primary=None;started=time.monotonic();deadline=started+SECONDS;buffers={n:bytearray() for n in CAPS};files={};pipes=[]
 row.update(argv=argv,program_sha256=sha(argv[argv.index('-c')+1].encode()),cwd=str(R),environment=env,timeout_seconds=SECONDS,cleanup_seconds=CLEANUP,timed_out=False,complete=False,returncode=None,reaped=False,pipe_closed=[],cleanup_errors=[])
 try:
  for name in CAPS:files[name]=(directory/(name+'.bin')).open('xb')
  process=subprocess.Popen(argv,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,cwd=R,env=env,start_new_session=True,close_fds=True);row['pid']=process.pid;row['pgid']=os.getpgid(process.pid);need(row['pgid']==process.pid,'I require my owned worker process group.');selector=selectors.DefaultSelector()
  for name,pipe in (('stdout',process.stdout),('stderr',process.stderr)):os.set_blocking(pipe.fileno(),False);selector.register(pipe,selectors.EVENT_READ,name);pipes.append((name,pipe))
  while selector.get_map():
   left=deadline-time.monotonic()
   if left<=0:row['timed_out']=True;raise RuntimeError('I reached my original180second worker deadline.')
   for key,mask in selector.select(min(left,.05)):
    name=key.data
    try:raw=os.read(key.fileobj.fileno(),min(65536,CAPS[name]+1-len(buffers[name])))
    except BlockingIOError:continue
    if not raw:selector.unregister(key.fileobj)
    else:buffers[name].extend(raw);files[name].write(raw);need(len(buffers[name])<=CAPS[name],'I refuse a worker pipe byte cap overflow.')
  left=deadline-time.monotonic()
  if left<=0:row['timed_out']=True;raise RuntimeError('I reached my original180second worker deadline.')
  try:row['returncode']=process.wait(timeout=left);row['reaped']=True
  except subprocess.TimeoutExpired:row['timed_out']=True;raise RuntimeError('I reached my original180second worker deadline.')
  row['execution_seconds']=time.monotonic()-started;need(row['execution_seconds']<=SECONDS,'I refuse a worker completing after its original deadline.');need(row['returncode']==0 and not buffers['stderr'],'I require a successful worker and empty stderr.')
  value=json.loads(bytes(buffers['stdout']));need(value['complete'] is True and value['stage']==row['stage'],'I require my complete attributed worker report.');row['complete']=True;return value
 except BaseException as error:primary=error;row['error_type']=type(error).__name__;row['error']=str(error);raise
 finally:
  if selector is not None:
   try:selector.close()
   except BaseException as e:row['cleanup_errors'].append(type(e).__name__)
  if process is not None:
   try:
    if not row['reaped']:
     try:os.killpg(process.pid,signal.SIGKILL)
     except ProcessLookupError:pass
     row['returncode']=process.wait(timeout=CLEANUP);row['reaped']=True
    try:os.killpg(process.pid,0)
    except ProcessLookupError:row['group_empty']=True
    else:
     row['group_empty']=False;os.killpg(process.pid,signal.SIGKILL);raise RuntimeError('I refuse surviving worker-group members.')
   except BaseException as e:row['cleanup_errors'].append(type(e).__name__)
  for name,pipe in pipes:
   try:pipe.close();row['pipe_closed'].append(name)
   except BaseException as e:row['cleanup_errors'].append(type(e).__name__)
  for name,stream in files.items():
   try:stream.close()
   except BaseException as e:row['cleanup_errors'].append(type(e).__name__)
  row.update(seconds=time.monotonic()-started,output={n:dict(bytes=len(b),sha256=sha(bytes(b))) for n,b in buffers.items()})
  if row['cleanup_errors']:
   row['complete']=False
   if primary is None:raise RuntimeError('I fail owned worker cleanup.')
   primary.add_note('I also fail owned worker cleanup.')
def main():
 need(len(sys.argv)==2 and sys.argv[1].isalnum(),'I require one fresh alphanumeric cohort label.');i,review_sha=review();cfg=json.loads((D/'collection-inputs.json').read_bytes());need(cfg['stages']==list(STAGES) and cfg['worker_seconds']==SECONDS and cfg['worker_count']==20 and cfg['startup_child_count']==16,'I require my fixed reviewed collection contract.')
 need(set(cfg['paths'].values())<=set(i['source_before_sha256']) and all(cfg['files'][n]==i['source_before_sha256'][p] for n,p in cfg['paths'].items()),'I require my full configured transitive closure in the actual review map before reserving a collection.')
 for name,row in cfg['external_entries'].items():need(row['path']==cfg['paths'][name] and row['sha256']==i['source_before_sha256'][row['path']] and len((R/row['path']).read_bytes())==row['bytes'],'I require actual COMPLETE size/hash custody for each external entry before reservation.')
 raw=(D/'runtime.py').read_bytes();need(sha(raw)==i['source_before_sha256'][str((D/'runtime.py').relative_to(R))],'I require my reviewed worker snapshot.');declared=str(D/'runtime.py');program="import sys\n__file__="+repr(declared)+"\nsys.argv=[__file__]+sys.argv[1:]\nexec(compile("+repr(raw)+",__file__,'exec',dont_inherit=True,optimize=sys.flags.optimize),globals(),globals())\n";need(len(program.encode())<=65536,'I require my bounded worker snapshot prefix.')
 volume=Path(cfg['workspace_volume']);need(os.path.ismount(volume),'I require my mounted workspace volume before temporary storage.');temporary=Path(cfg['temporary_root'])/sys.argv[1];temporary.mkdir(parents=True,exist_ok=False)
 root=D/'runs'/sys.argv[1];root.mkdir(parents=True,exist_ok=False);receipt=dict(kind='clock_adoption_fixed_collection',created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),review_invocation_sha256=review_sha,input_before=i['source_before_sha256'],stages=list(STAGES),worker_count=20,startup_child_count=16,worker_seconds=SECONDS,retries=0,records=[],complete=False,native_execution=False,source_host_authenticated=False,clock_authenticated=False,independent_full_reader_checked=False,whole_main_approved=False,release_accepted=False);primary=None;results={}
 try:
  for stage in STAGES:
   for mode in cfg['modes']:
    name=stage+'-'+mode['name'];directory=root/name;directory.mkdir(exist_ok=False);tmp=temporary/name;tmp.mkdir();env={'PATH':'/usr/bin:/bin','LANG':'C.UTF-8','LC_ALL':'C.UTF-8','TMPDIR':str(tmp),'COLUMNS':'80','LINES':'24'};source_sha='none'
    if stage=='adopted-api-startup':
     source_dir=root/('source-model-'+mode['name']);source=(source_dir/'source-model.json').read_bytes();source_result=results['source-model-'+mode['name']];descriptor=source_result['artifacts']['source-model.json'];need(len(source)<=8*1024**2 and descriptor==dict(bytes=len(source),sha256=sha(source),cap_bytes=8*1024**2,closed=True,complete=True) and json.loads(source)==source_result['evidence'],'I require my bounded closed source artifact to match the completed worker report and descriptor.');source_sha=sha(source)
    argv=[mode['executable'],'-I','-S','-B','-P']+(['-O'] if mode['optimized'] else [])+['-c',program,stage,str(directory),review_sha,source_sha];row=dict(stage=stage,mode=mode['name'],optimized=mode['optimized'],executable=mode['executable'],source_artifact_sha256=source_sha);receipt['records'].append(row)
    try:results[name]=worker(argv,directory,env,row)
    finally:write(directory/'receipt.json',row)
  need(len(receipt['records'])==20 and all(r['complete'] for r in receipt['records']),'I require all twenty fixed workers once.');receipt['complete']=True
 except BaseException as e:primary=e;receipt['primary_error_type']=type(e).__name__;receipt['primary_error']=str(e);raise
 finally:
  secondary=None
  try:receipt['input_after']=pins(receipt['input_before']);receipt['inputs_unchanged']=receipt['input_after']==receipt['input_before'];need(receipt['inputs_unchanged'],'I refuse inputs changed through collection.')
  except BaseException as e:secondary=e;receipt['complete']=False;receipt['finalization_error_type']=type(e).__name__
  try:write(root/'collection.json',receipt)
  except BaseException as e:
   receipt['complete']=False;receipt['receipt_error_type']=type(e).__name__;print(json.dumps(dict(qualification_final_report=receipt)),file=sys.stderr,flush=True)
   if secondary is None:secondary=e
  if secondary is not None:
   if primary is None:raise secondary
   primary.add_note('I also fail collection finalization: '+type(secondary).__name__)
 print(json.dumps(dict(complete=True,cohort=str(root),workers=20,startup_children=16)))
if __name__=='__main__':main()
