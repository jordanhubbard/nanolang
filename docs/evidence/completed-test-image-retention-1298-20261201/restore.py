"""I restore selected retained test images without overwriting existing bytes."""
from pathlib import Path
import argparse,datetime,gzip,hashlib,json,os,time
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inventory',type=Path,required=True);p.add_argument('--worker',type=Path,required=True);p.add_argument('--only',action='append');p.add_argument('--archive-root',type=Path);p.add_argument('--destination-root',type=Path);args=p.parse_args()
inv=json.loads(args.inventory.read_text());worker=json.loads(args.worker.read_text());assert worker['lease']['current'] and int(worker['fence'])>0
expires=datetime.datetime.fromisoformat(worker['expires'].replace('Z','+00:00')).timestamp()
def lease():assert time.time()+5<expires,'I require a fresh unexpired worker lease.'
def digest(path,packed=False):
 with (gzip.open(path,'rb') if packed else path.open('rb')) as f:return hashlib.file_digest(f,'sha256').hexdigest()
archive_root=(args.archive_root or Path(inv['root'])).resolve();destination_root=(args.destination_root or Path(inv['root'])).resolve();assert destination_root.is_dir();all_entries={e['relative']:e for e in inv['entries']};wanted=set(args.only or all_entries);assert wanted<=all_entries.keys();entries=[e for e in inv['entries'] if e['relative'] in wanted];lease();needed=0
for e in entries:
 rel=Path(e['relative']);assert not rel.is_absolute() and '..' not in rel.parts and len(rel.parts)==4 and rel.parts[0] in ['normal','san'] and rel.parts[1:3]==('source','obj') and rel.name.startswith('test') and not rel.suffix
 assert 0<=e['mode']<=0o777
 target=destination_root/rel;assert target.parent.resolve().is_relative_to(destination_root)
 if target.exists():assert digest(target)==e['sha256'],'I refuse to overwrite a mismatching existing file.';continue
 packed=Path(str(archive_root/rel)+'.retained.gz');assert packed.resolve().is_relative_to(archive_root);assert digest(packed)==e['packed_sha256'] and digest(packed,True)==e['sha256'];needed+=e['bytes']
s=os.statvfs(destination_root);assert s.f_bavail*s.f_frsize>=needed+64*1024**2,'I require room for selected restoration; this does not grant test admission.'
created=0;existing=0
for e in entries:
 lease();target=destination_root/e['relative']
 if target.exists():assert digest(target)==e['sha256'];existing+=1;continue
 target.parent.mkdir(parents=True,exist_ok=True);assert target.parent.resolve().is_relative_to(destination_root);packed=Path(str(archive_root/e['relative'])+'.retained.gz');tmp=Path(str(target)+'.restore.partial');assert not tmp.exists()
 with gzip.open(packed,'rb') as source,tmp.open('xb') as out:
  for data in iter(lambda:source.read(2*1024*1024),b''):out.write(data)
  out.flush();os.fsync(out.fileno());os.fchmod(out.fileno(),e['mode'])
 assert digest(tmp)==e['sha256'];os.utime(tmp,ns=(e['atime_ns'],e['mtime_ns']));lease();os.link(tmp,target);tmp.unlink();fd=os.open(target.parent,os.O_RDONLY|os.O_DIRECTORY);os.fsync(fd);os.close(fd);created+=1
print(json.dumps({'restored':created,'matching_existing_skipped':existing,'images_executed':0}))
