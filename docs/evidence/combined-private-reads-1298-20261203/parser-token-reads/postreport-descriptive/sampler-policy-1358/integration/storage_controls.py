"""I test actual admission functions on isolated state, never reserve a cohort."""
import ast,copy,hashlib,os,types
from pathlib import Path
from unittest.mock import patch

def need(ok,message):
 if not ok:raise AssertionError(message)
def caught(action):
 try:action()
 except BaseException as error:return error
 raise AssertionError('I require my named storage control refusal.')
def variant(raw,module,function,before,after):
 tree=ast.parse(raw);node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==function);text=ast.get_source_segment(raw.decode(),node);need(text.count(before)==1,'I require one exact admission predicate edit.');at=text.index(before);changed=text[:at]+after+text[at+len(before):];need(changed[:at]+before+changed[at+len(after):]==text,'I require my exact admission predicate inverse.');original=getattr(module,function);program=compile(changed,original.__code__.co_filename,'exec',dont_inherit=True,optimize=__import__('sys').flags.optimize);codes=[c for c in program.co_consts if type(c) is types.CodeType and c.co_name==function];need(len(codes)==1 and codes[0].co_freevars==original.__code__.co_freevars,'I retain my admission function closure.');fn=types.FunctionType(codes[0],vars(module),function,original.__defaults__,original.__closure__);fn.__kwdefaults__=original.__kwdefaults__;return fn,dict(function=function,before=before,after=after,original_sha256=hashlib.sha256(text.encode()).hexdigest(),variant_sha256=hashlib.sha256(changed.encode()).hexdigest(),inverse_checked=True)
def run(run,private,control_module):
 module=run.module('collect.py','fourpub1352_collector_storage_controls');cfg=dict(workspace_volume=run.config['workspace_volume']);volume=Path(cfg['workspace_volume']);parent=volume/'nanolang-qualification-sidecars';need(parent.is_dir() and parent==parent.resolve(strict=True),'I require my existing canonical control ancestor without allocating it.');target=parent/'fourpub1352-no-allocation-control';need(not target.exists(),'I require my nonexistent inert allocation spelling.');rows=[];real_stat=Path.stat
 def fs(volume_count=1001,target_count=1001):
  return lambda path:types.SimpleNamespace(f_favail=volume_count if Path(path)==volume else target_count,f_bavail=1,f_frsize=4096)
 with patch.object(module.os,'statvfs',new=fs()):
  record=module.admission(cfg,target,'synthetic-no-allocation');need(record['admitted'] and not record['allocation_completed'] and record['volume_f_favail']==record['target_f_favail']==1001,'I admit exactly1001available inodes without allocating.');rows.append(dict(name='1001accepted on both filesystems',passed=True,allocation_performed=False))
 changed,edit=variant(run.raw('collect.py'),module,'admission','vs.f_favail>1000 and ps.f_favail>1000','True')
 for axis in ('volume','target'):
  for count in (1000,999,0,-1):
   v=count if axis=='volume' else 1001;t=count if axis=='target' else 1001
   with patch.object(module.os,'statvfs',new=fs(v,t)):
    error=caught(lambda:module.admission(cfg,target,'synthetic-no-allocation'));need(type(error) is RuntimeError and error.args==('I require more than1000available inodes immediately before allocation.',) and error.storage_admission['admitted'] is False,'I refuse my exact strict inode boundary.');admitted=changed(cfg,target,'synthetic-no-allocation');need(admitted['admitted'],'I admit the identical bad inode state only with my exact guard disabled.')
   rows.append(dict(name=axis+' inode floor '+str(count),passed=True,original_refuses=True,guard_disabled_admits=True,allocation_performed=False,**edit))
 changed,edit=variant(run.raw('collect.py'),module,'admission','os.path.ismount(volume)','True')
 with patch.object(module.os,'statvfs',new=fs()),patch.object(module.os.path,'ismount',return_value=False):
  error=caught(lambda:module.admission(cfg,target,'synthetic-no-allocation'));need(type(error) is RuntimeError and error.args==('I require my mounted canonical qualification volume immediately before allocation.',),'I refuse my exact missing mount.');need(changed(cfg,target,'synthetic-no-allocation')['admitted'],'I sensitize the actual mount predicate.')
 rows.append(dict(name='missing volume mount',passed=True,original_refuses=True,guard_disabled_admits=True,allocation_performed=False,**edit))
 def foreign_device(path,*a,**kw):
  row=real_stat(path,*a,**kw)
  if path==parent:
   values=list(row);values[2]=row.st_dev+1;return os.stat_result(values)
  return row
 changed,edit=variant(run.raw('collect.py'),module,'admission','parent_stat.st_dev==volume_stat.st_dev','True')
 with patch.object(module.os,'statvfs',new=fs()),patch.object(Path,'stat',new=foreign_device):
  error=caught(lambda:module.admission(cfg,target,'synthetic-no-allocation'));need(type(error) is RuntimeError and error.args==('I refuse an allocation ancestor on another filesystem.',),'I refuse my exact foreign device.');need(changed(cfg,target,'synthetic-no-allocation')['admitted'],'I sensitize my actual filesystem relation.')
 rows.append(dict(name='foreign allocation filesystem',passed=True,original_refuses=True,guard_disabled_admits=True,allocation_performed=False,**edit))
 local=volume.parent/'fourpub1354-private-unallocated-reservation.json';need(not local.is_relative_to(volume) and not local.exists(),'I require my nonexistent outside-volume fixture without allocating it.')
 with patch.object(module.os,'statvfs',new=fs(1001,1000)):
  error=caught(lambda:module.admission(cfg,local,'synthetic-local-reservation',volume_only=False));need(type(error) is RuntimeError and error.args==('I require more than1000available inodes immediately before allocation.',),'I also require local evidence inode headroom.');need(error.storage_admission['target_f_favail']==1000,'I retain the actual rejected local filesystem count.')
 rows.append(dict(name='local permanent reservation inode floor',passed=True,allocation_performed=False))
 with patch.object(module.os,'statvfs',new=fs()):
  error=caught(lambda:module.admission(cfg,local,'synthetic-no-allocation'));need(type(error) is RuntimeError and error.args==('I refuse qualification allocation outside my reviewed mounted volume.',),'I refuse an outside-volume artifact spelling.')
 rows.append(dict(name='outside-volume artifact refused',passed=True,allocation_performed=False))
 with patch.object(module.os,'statvfs',new=fs()):
  state=module.Storage(cfg);a=state.before(target,'synthetic-no-allocation');error=caught(lambda:state.before(target,'synthetic-no-allocation'));need(type(error) is RuntimeError and error.args==('I require the prior allocation disposition before another admission.',) and state.pending is a,'I refuse a second pending admission.');error=caught(lambda:state.after(dict(a)));need(type(error) is RuntimeError and error.args==('I require my one matching allocation admission.',) and not a['allocation_completed'] and state.pending is a,'I refuse a foreign admission completion.');state.after(a);error=caught(lambda:state.after(a));need(type(error) is RuntimeError and error.args==('I require my one matching allocation admission.',) and state.pending is None and len(state.records)==1 and state.records[0]['allocation_completed'] and state.flushed==0,'I consume one isolated admission token without allocating or flushing any file.')
 rows.append(dict(name='one actual pending admission token',passed=True,synthetic_completion_only=True,allocation_performed=False))
 with patch.object(module.os,'statvfs',new=fs(1000,1001)):
  state=module.Storage(cfg);error=caught(lambda:state.before(target,'synthetic-no-allocation'));need(type(error) is RuntimeError and state.pending is None and len(state.records)==1 and state.records[0] is error.storage_admission and not state.records[0]['admitted'] and state.flushed==0,'I retain my exact refused admission before any allocation.')
 rows.append(dict(name='actual refusal record retained',passed=True,allocation_performed=False))
 # I inject only the admission-record writer, never an actual collector
 # reservation. The actual Storage.flush method must not retry after a partial
 # write failure; the disabled guard reproduces that exact second attempt.
 state=module.Storage(cfg);state.root=private;state.records=[dict(synthetic_only=True,admitted=True,allocation_completed=True)];calls=[];primary=RuntimeError('I model my first admission persistence failure.')
 def failed_write(path,value):calls.append(str(path));raise primary
 changed,edit=control_module.method_variant(run.raw('collect.py'),vars(module),'Storage','flush','if self.flush_error is not None:raise self.flush_error','if False:raise self.flush_error')
 with patch.object(module,'write',new=failed_write):
  error=caught(state.flush);need(error is primary and state.flush_error is primary and state.flushed==0 and len(calls)==1,'I preserve my first admission-write failure.')
  error=caught(state.flush);need(error is primary and len(calls)==1,'I never retry my failed immutable admission write.')
  error=caught(lambda:changed(state));need(error is primary and len(calls)==2,'I reproduce the same forbidden writer retry only with its guard disabled.')
 rows.append(dict(name='admission write failure never retried',passed=True,original_preserves_primary=True,original_writer_calls=1,guard_disabled_writer_calls=2,synthetic_writer=True,**edit))
 marker=private/'exclusive-reservation-control.json';module.write(marker,dict(synthetic_only=True));before=marker.read_bytes();error=caught(lambda:module.write(marker,dict(synthetic_only=False)));need(type(error) is FileExistsError and error.errno==17 and Path(error.filename)==marker and marker.read_bytes()==before,'I exercise actual exclusive creation on a private control marker; the second attempt cannot replace it.');rows.append(dict(name='actual exclusive private marker',passed=True,real_private_file=True,actual_cohort_reserved=False))
 need(len(rows)==17,'I require my storage-admission control census.');return rows
