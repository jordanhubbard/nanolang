"""I preserve completed test images before reclaiming their expanded copies."""
from pathlib import Path
import argparse,datetime,gzip,hashlib,json,os,stat,time
ROOT=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/fresh-literal-return-1298-20261201');Q=ROOT.parent/'completed-test-image-retention-1298-20261201';Q.mkdir(exist_ok=True)
p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['inventory','pack','verify','restore']);p.add_argument('--worker',type=Path,required=True);args=p.parse_args();worker=json.loads(args.worker.read_text());assert worker['lease']['current'] and worker['fence']==183
expires=datetime.datetime.fromisoformat(worker['expires'].replace('Z','+00:00')).timestamp()
def lease():assert time.time()+5<expires,'I stop before my worker lease expires.'
def digest(path,packed=False):
 h=hashlib.sha256()
 with (gzip.open(path,'rb') if packed else path.open('rb')) as f:
  for chunk in iter(lambda:f.read(2*1024*1024),b''):h.update(chunk)
 return h.hexdigest()
def atomic(path,value):
 tmp=Path(str(path)+'.tmp')
 with tmp.open('w') as f:json.dump(value,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
 os.replace(tmp,path)
def syncdir(path):
 fd=os.open(path,os.O_RDONLY|os.O_DIRECTORY)
 try:os.fsync(fd)
 finally:os.close(fd)
def references():
 ancestors={os.getpid()};pid=os.getppid()
 while pid and pid not in ancestors:
  ancestors.add(pid)
  try:pid=int(next(l.split()[1] for l in (Path('/proc')/str(pid)/'status').read_text().splitlines() if l.startswith('PPid:')))
  except (OSError,StopIteration):break
 found=[];checked=0
 for proc in Path('/proc').iterdir():
  if not proc.name.isdigit() or int(proc.name) in ancestors:continue
  checked+=1
  try:
   command=(proc/'cmdline').read_bytes()
   if str(ROOT).encode() in command:found.append({'pid':int(proc.name),'reference':'command'})
  except OSError:pass
  for name in ['cwd','exe']:
   try:
    if os.readlink(proc/name).startswith(str(ROOT)+'/'):found.append({'pid':int(proc.name),'reference':name})
   except OSError:pass
  try:
   for fd in (proc/'fd').iterdir():
    try:
     if os.readlink(fd).startswith(str(ROOT)+'/'):found.append({'pid':int(proc.name),'reference':'fd'})
    except OSError:pass
  except OSError:pass
 return {'accessible_processes_checked':checked,'references':found,'scope':'I inspect accessible local process command/cwd/exe/fd references; this is not a global filesystem lock.'}
lease();inventory=Q/'inventory.json'
if args.mode=='inventory':
 assert not inventory.exists();terminal={}
 for rel in ['normal/state.json','normal/qualification-state.json','san/state.json','san/neighbor-state.json']:
  f=ROOT/rel;x=json.loads(f.read_text());assert x['phase']=='terminal';terminal[rel]={'sha256':digest(f),'phase':x['phase'],'failed_phase':x.get('failed_phase')}
 active=references();atomic(Q/'process-before.json',active);assert not active['references'];entries=[]
 for mode in ['normal','san']:
  directory=ROOT/mode/'source/obj';assert directory.resolve().is_relative_to(ROOT.resolve())
  for f in sorted(directory.glob('test*')):
   s=f.lstat()
   if not stat.S_ISREG(s.st_mode) or f.suffix or s.st_nlink!=1 or not s.st_mode&0o111:continue
   with f.open('rb') as stream:header=stream.read(20)
   if header[:6]!=b'\x7fELF\x02\x01' or int.from_bytes(header[16:18],'little') not in [2,3]:continue
   assert s.st_uid==os.getuid() and not s.st_mode&0o6000;packed=Path(str(f)+'.retained.gz');assert not packed.exists();lease()
   entries.append({'relative':str(f.relative_to(ROOT)),'bytes':s.st_size,'allocated_bytes':s.st_blocks*512,'sha256':digest(f),'mode':stat.S_IMODE(s.st_mode),'uid':s.st_uid,'gid':s.st_gid,'mtime_ns':s.st_mtime_ns,'atime_ns':s.st_atime_ns,'device':s.st_dev,'inode':s.st_ino})
 assert len(entries)==70 and sum(e['bytes'] for e in entries)==1779514784
 atomic(inventory,{'root':str(ROOT),'worker_fence':183,'terminal_receipts':terminal,'entries':entries,'qualification':False});print('I inventoried',len(entries),'terminal test images.',flush=True)
else:
 inv=json.loads(inventory.read_text());assert inv['root']==str(ROOT);entries=inv['entries']
 if args.mode=='pack':
  active=references();atomic(Q/'process-pack.json',active);assert not active['references'];before=os.statvfs(ROOT);start=time.monotonic()
  for i,e in enumerate(entries):
   lease();f=ROOT/e['relative'];packed=Path(str(f)+'.retained.gz');assert f.parent.resolve().is_relative_to(ROOT.resolve()) and f.parent.name=='obj' and f.name.startswith('test') and not f.suffix
   if not f.exists():assert packed.is_file() and digest(packed,True)==e['sha256'];continue
   current=f.lstat();assert (current.st_dev,current.st_ino,current.st_size,current.st_mtime_ns)==(e['device'],e['inode'],e['bytes'],e['mtime_ns']) and digest(f)==e['sha256']
   if not packed.exists():
    tmp=Path(str(packed)+'.partial');assert not tmp.exists()
    with f.open('rb') as source,tmp.open('xb') as target:
     with gzip.GzipFile(fileobj=target,mode='wb',compresslevel=1,mtime=0) as archive:
      for data in iter(lambda:source.read(2*1024*1024),b''):archive.write(data)
     target.flush();os.fsync(target.fileno())
    assert digest(tmp,True)==e['sha256'];os.link(tmp,packed);tmp.unlink();syncdir(f.parent)
   assert digest(packed,True)==e['sha256'];e.update(packed_sha256=digest(packed),packed_bytes=packed.stat().st_size,packed_allocated_bytes=packed.stat().st_blocks*512);atomic(inventory,inv)
   current=f.lstat();assert (current.st_dev,current.st_ino,current.st_size,current.st_mtime_ns)==(e['device'],e['inode'],e['bytes'],e['mtime_ns']);lease();f.unlink();syncdir(f.parent)
   if (i+1)%10==0:print('I retained',i+1,'images.',flush=True)
  after=os.statvfs(ROOT);atomic(Q/'result.json',{'images':len(entries),'raw_bytes':sum(e['bytes'] for e in entries),'packed_bytes':sum(e['packed_bytes'] for e in entries),'logical_bytes_reclaimed':sum(e['bytes']-e['packed_bytes'] for e in entries),'allocated_bytes_reclaimed':sum(e['allocated_bytes']-e['packed_allocated_bytes'] for e in entries),'filesystem_free_before':before.f_bavail*before.f_frsize,'filesystem_free_after':after.f_bavail*after.f_frsize,'elapsed_seconds':time.monotonic()-start,'source_objects_libraries_producers_untouched':True,'qualification':False});print('I completed lossless retention.',flush=True)
 elif args.mode=='verify':
  for e in entries:
   lease();f=ROOT/e['relative'];packed=Path(str(f)+'.retained.gz');assert not f.exists();assert packed.stat().st_size==e['packed_bytes'] and digest(packed)==e['packed_sha256'] and digest(packed,True)==e['sha256']
  print('I reverified every compressed and restored-byte digest; no image was executed.',flush=True)
 else:
  for e in entries:
   lease();f=ROOT/e['relative'];packed=Path(str(f)+'.retained.gz');assert f.parent.resolve().is_relative_to(ROOT.resolve())
   if f.exists():assert digest(f)==e['sha256'];continue
   assert digest(packed,True)==e['sha256'];tmp=Path(str(f)+'.restore.partial');assert not tmp.exists()
   with gzip.open(packed,'rb') as source,tmp.open('xb') as target:
    for data in iter(lambda:source.read(2*1024*1024),b''):target.write(data)
    target.flush();os.fsync(target.fileno());os.fchmod(target.fileno(),e['mode'])
   assert digest(tmp)==e['sha256'];os.utime(tmp,ns=(e['atime_ns'],e['mtime_ns']));os.link(tmp,f);tmp.unlink();syncdir(f.parent)
  print('I restored exact bytes, modes and mtimes without overwriting existing paths.',flush=True)
