"""I collect one fixed20-worker source/data cohort after actual complete review."""
from pathlib import Path
import datetime,hashlib,json,os,selectors,signal,subprocess,sys,time
D=Path(__file__).resolve().parent;R=Path.cwd();B=D.parent.parent;K='sampler1358-integration-complete'
STAGES=('source-model','baseline-clock','baseline-entry','baseline-selector','adopted-api-startup')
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
 need(sha(rr)==i['review_sha256'] and sha(pr)==i['prompt_sha256'] and v['verdict']=='approve' and v['scope']=='sampler policy integration complete' and all(f['severity'].lower() in ('low','info','advisory') for f in v['findings']),'I require actual COMPLETE approval and unchanged review custody.')
 need(pins(i['source_before_sha256'])==i['source_before_sha256'],'I refuse changed review inputs before collection.')
 return i,sha(iraw)
def worker(argv,directory,env,row,storage):
 process=None;selector=None;primary=None;started=time.monotonic();deadline=started+SECONDS;buffers={n:bytearray() for n in CAPS};files={};pipes=[]
 row.update(argv=argv,program_sha256=sha(argv[argv.index('-c')+1].encode()),cwd=str(R),environment=env,timeout_seconds=SECONDS,cleanup_seconds=CLEANUP,timed_out=False,complete=False,returncode=None,reaped=False,pipe_closed=[],cleanup_errors=[])
 try:
  for name in CAPS:
   admission=storage.before(directory/(name+'.bin'),'worker-pipe-'+name);files[name]=(directory/(name+'.bin')).open('xb');storage.after(admission)
  launch_admission=storage.before(directory,'worker-launch');process=subprocess.Popen(argv,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,cwd=R,env=env,start_new_session=True,close_fds=True);row['launched']=True;row['pid']=process.pid;storage.after(launch_admission);row['pgid']=os.getpgid(process.pid);need(row['pgid']==process.pid,'I require my owned worker process group.');selector=selectors.DefaultSelector()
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

def admission(cfg,path,kind,*,volume_only=True):
 """I sample the actual allocation filesystem immediately before allocation."""
 path=Path(path);volume=Path(cfg['workspace_volume']);row=dict(kind=kind,path=str(path),volume=str(volume),sampled_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),monotonic_ns=time.monotonic_ns(),required_f_favail_strictly_greater_than=1000,admitted=False,allocation_completed=False)
 try:
  need(volume.is_absolute() and volume==volume.resolve(strict=True) and os.path.ismount(volume),'I require my mounted canonical qualification volume immediately before allocation.')
  need(path.is_absolute() and path==path.resolve(strict=False),'I require my canonical allocation path.')
  if volume_only:need(path.is_relative_to(volume),'I refuse qualification allocation outside my reviewed mounted volume.')
  parent=path if path.is_dir() else path.parent
  while not parent.exists():
   need(parent!=parent.parent,'I require an existing allocation ancestor.');parent=parent.parent
  volume_stat=volume.stat();parent_stat=parent.stat();vs=os.statvfs(volume);ps=os.statvfs(parent)
  row.update(existing_parent=str(parent),volume_device=volume_stat.st_dev,target_device=parent_stat.st_dev,volume_f_favail=vs.f_favail,target_f_favail=ps.f_favail,volume_f_bavail=vs.f_bavail,target_f_bavail=ps.f_bavail,volume_f_frsize=vs.f_frsize,target_f_frsize=ps.f_frsize)
  if volume_only:need(parent_stat.st_dev==volume_stat.st_dev,'I refuse an allocation ancestor on another filesystem.')
  need(vs.f_favail>1000 and ps.f_favail>1000,'I require more than1000available inodes immediately before allocation.')
  row['admitted']=True;return row
 except BaseException as error:
  row.update(error_type=type(error).__name__,error=str(error))
  try:error.storage_admission=row
  except BaseException:pass
  raise

class Storage:
 """I retain each admission once; I never create a fallback allocation root."""
 def __init__(self,cfg):self.cfg=cfg;self.root=None;self.records=[];self.flushed=0;self.pending=None;self.flush_error=None
 def before(self,path,kind,*,volume_only=True):
  need(self.pending is None,'I require the prior allocation disposition before another admission.')
  try:row=admission(self.cfg,path,kind,volume_only=volume_only)
  except BaseException as primary:
   self.records.append(getattr(primary,'storage_admission',dict(kind=kind,path=str(path),admitted=False,allocation_completed=False)))
   try:self.flush()
   except BaseException as secondary:
    try:primary.add_note('I also fail admission persistence: '+type(secondary).__name__)
    except BaseException:pass
   raise
  self.records.append(row);self.pending=row;return row
 def after(self,row):
  need(self.pending is row and row['admitted'] and not row['allocation_completed'],'I require my one matching allocation admission.')
  row['allocation_completed']=True;row['allocation_finished_ns']=time.monotonic_ns();self.pending=None;self.flush()
 def flush(self):
  if self.flush_error is not None:raise self.flush_error
  if self.root is None:return
  while self.flushed<len(self.records):
   row=self.records[self.flushed]
   # I seal only terminal admissions. The current admitted operation may
   # still own an in-flight Popen or stream whose caller must clean up.
   if row is self.pending:break
   try:write(self.root/('admission-%03d.json'%self.flushed),row)
   except BaseException as error:self.flush_error=error;raise
   self.flushed+=1
 def failed_pending(self,primary):
  if self.pending is not None:
   self.pending.update(error_type=type(primary).__name__,error=str(primary));self.pending=None
  self.flush()

def main():
 need(len(sys.argv)==2 and sys.argv[1].isascii() and sys.argv[1].isalnum() and len(sys.argv[1])<=128,'I require one fresh bounded alphanumeric cohort label.')
 i,review_sha=review();cfg_raw=(D/'collection-inputs.json').read_bytes();cfg_path=str((D/'collection-inputs.json').relative_to(R));need(cfg_path in i['source_before_sha256'] and sha(cfg_raw)==i['source_before_sha256'][cfg_path],'I require my exact reviewed collection configuration before allocation.');cfg=json.loads(cfg_raw)
 need(cfg['stages']==list(STAGES) and cfg['worker_seconds']==SECONDS and cfg['worker_count']==20 and cfg['startup_child_count']==16,'I require my fixed reviewed collection contract.')
 need(set(cfg['paths'].values())<=set(i['source_before_sha256']) and all(cfg['files'][n]==i['source_before_sha256'][p] for n,p in cfg['paths'].items()),'I require my full configured transitive closure in the actual review map before reserving a collection.')
 for name,row in cfg['external_entries'].items():need(row['path']==cfg['paths'][name] and row['sha256']==i['source_before_sha256'][row['path']] and len((R/row['path']).read_bytes())==row['bytes'],'I require actual COMPLETE size/hash custody for each external entry before reservation.')
 modes=cfg['modes'];need(len(modes)==4 and len({m['name'] for m in modes})==4 and [m['name'] for m in modes]==['py315-normal','py315-optimized','py312-normal','py312-optimized'] and [m['optimized'] for m in modes]==[False,True,False,True],'I require my fixed original four modes and order.')
 raw=(D/'runtime.py').read_bytes();need(sha(raw)==i['source_before_sha256'][str((D/'runtime.py').relative_to(R))],'I require my reviewed worker snapshot.');declared=str(D/'runtime.py');program="import sys\n__file__="+repr(declared)+"\nsys.argv=[__file__]+sys.argv[1:]\nexec(compile("+repr(raw)+",__file__,'exec',dont_inherit=True,optimize=sys.flags.optimize),globals(),globals())\n";need(len(program.encode())<=65536,'I require my bounded worker snapshot prefix.')
 layout_raw=(D/'collector-layout.json').read_bytes();need(sha(layout_raw)==i['source_before_sha256'][str((D/'collector-layout.json').relative_to(R))],'I require my reviewed storage layout.');layout=json.loads(layout_raw);need(all(cfg[k]==layout[k] for k in ('workspace_volume','artifact_root','temporary_root')),'I require my exact reviewed artifact and temporary roots.')
 volume=Path(cfg['workspace_volume']);artifact_base=Path(cfg['artifact_root']);temporary_base=Path(cfg['temporary_root']);need(artifact_base.is_absolute() and temporary_base.is_absolute() and artifact_base!=temporary_base and artifact_base.is_relative_to(volume) and temporary_base.is_relative_to(volume) and not artifact_base.is_relative_to(temporary_base) and not temporary_base.is_relative_to(artifact_base),'I require distinct dedicated volume-backed roots.')
 root=artifact_base/sys.argv[1];temporary=temporary_base/sys.argv[1];storage=Storage(cfg);receipt=dict(kind='fourpub1352_fixed_collection',created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),review_invocation_sha256=review_sha,configuration_sha256=sha(cfg_raw),input_before=i['source_before_sha256'],stages=list(STAGES),worker_count=20,startup_child_count=16,worker_seconds=SECONDS,retries=0,records=[],storage_admissions=storage.records,artifact_root=str(root),temporary_root=str(temporary),complete=False,native_execution=False,source_host_authenticated=False,clock_authenticated=False,independent_full_reader_checked=False,whole_main_approved=False,release_accepted=False);primary=None;results={}
 try:
  reservation=D/'collection-reservation-1358.json';a=storage.before(reservation,'exclusive-permanent-reservation',volume_only=False);write(reservation,dict(kind='fourpub1352_single_reservation',label=sys.argv[1],review_invocation_sha256=review_sha,configuration_sha256=sha(cfg_raw),artifact_root=str(root),temporary_root=str(temporary),admission=a,retry_allowed=False));storage.after(a)
  a=storage.before(root,'artifact-cohort-root');root.mkdir(parents=True,exist_ok=False);storage.root=root;storage.after(a)
  a=storage.before(temporary,'temporary-cohort-root');temporary.mkdir(parents=True,exist_ok=False);storage.after(a)
  for stage in STAGES:
   for mode in modes:
    name=stage+'-'+mode['name'];directory=root/name;tmp=temporary/name;row=dict(stage=stage,mode=mode['name'],optimized=mode['optimized'],executable=mode['executable'],source_artifact_sha256='none',complete=False,launched=False);receipt['records'].append(row)
    try:
     a=storage.before(directory,'worker-artifact-directory');directory.mkdir(exist_ok=False);storage.after(a)
     a=storage.before(tmp,'worker-temporary-directory');tmp.mkdir(exist_ok=False);storage.after(a)
     env={'PATH':'/usr/bin:/bin','LANG':'C.UTF-8','LC_ALL':'C.UTF-8','TMPDIR':str(tmp),'COLUMNS':'80','LINES':'24'};source_sha='none'
     if stage=='adopted-api-startup':
      source_dir=root/('source-model-'+mode['name']);source=(source_dir/'source-model.json').read_bytes();source_result=results['source-model-'+mode['name']];descriptor=source_result['artifacts']['source-model.json'];need(len(source)<=8*1024**2 and descriptor==dict(bytes=len(source),sha256=sha(source),cap_bytes=8*1024**2,closed=True,complete=True) and json.loads(source)==source_result['evidence'],'I require my bounded closed source artifact to match the completed worker report and descriptor.');source_sha=sha(source)
     argv=[mode['executable'],'-I','-S','-B','-P']+(['-O'] if mode['optimized'] else [])+['-c',program,stage,str(directory),review_sha,source_sha];row['source_artifact_sha256']=source_sha;results[name]=worker(argv,directory,env,row,storage)
    except BaseException as error:
     row.update(complete=False,error_type=type(error).__name__,error=str(error));raise
    finally:
     if directory.is_dir():
      worker_primary=sys.exception()
      try:write(directory/'receipt.json',row)
      except BaseException as receipt_error:
       if worker_primary is None:raise
       try:worker_primary.add_note('I also fail my worker receipt write: '+type(receipt_error).__name__)
       except BaseException:pass
       print(json.dumps(dict(worker_receipt_write_failed=True,worker=name,error_type=type(receipt_error).__name__)),file=sys.stderr,flush=True)
  need(storage.pending is None and storage.flush_error is None and storage.flushed==len(storage.records)==103 and all(r['admitted'] and r['allocation_completed'] for r in storage.records),'I require all103terminal immutable storage admissions.');need(len(receipt['records'])==20 and all(r['complete'] for r in receipt['records']),'I require all twenty fixed workers once.');receipt['complete']=True
 except BaseException as e:
  primary=e;receipt.update(primary_error_type=type(e).__name__,primary_error=str(e),complete=False)
  try:storage.failed_pending(e)
  except BaseException as secondary:
   try:e.add_note('I also fail terminal admission persistence: '+type(secondary).__name__)
   except BaseException:pass
  raise
 finally:
  secondary=None
  try:receipt['input_after']=pins(receipt['input_before']);receipt['inputs_unchanged']=receipt['input_after']==receipt['input_before'];need(receipt['inputs_unchanged'],'I refuse inputs changed through collection.')
  except BaseException as e:secondary=e;receipt['complete']=False;receipt['finalization_error_type']=type(e).__name__
  try:
   if storage.root is not None:write(root/'collection.json',receipt)
   else:
    summary=dict(complete=False,artifact_root=str(root),temporary_root=str(temporary),primary_error_type=receipt.get('primary_error_type'),primary_error=receipt.get('primary_error'),review_invocation_sha256=review_sha,configuration_sha256=sha(cfg_raw),storage_admissions=storage.records);raw=json.dumps(summary,sort_keys=True);need(len(raw.encode())<=65536,'I require my bounded pre-root failure summary.');print(raw,file=sys.stderr,flush=True)
  except BaseException as e:
   receipt['complete']=False;print(json.dumps(dict(complete=False,collection_receipt_write_failed=True,error_type=type(e).__name__,primary_error_type=receipt.get('primary_error_type'))),file=sys.stderr,flush=True)
   if secondary is None:secondary=e
  if secondary is not None:
   if primary is None:raise secondary
   try:primary.add_note('I also fail collection finalization: '+type(secondary).__name__)
   except BaseException:pass
 print(json.dumps(dict(complete=True,cohort=str(root),workers=20,startup_children=16)))
if __name__=='__main__':main()
