"""I compact one exact closed old-CPU reader data-control tree without following links."""
from pathlib import Path
import hashlib,json,os,stat,tarfile,datetime
volume=Path('/home/jkh/.local/share/fleet-migration/puck-volume');assert os.path.ismount(volume)
folder=volume/'nanolang/inode-recovery-20261204-oldcpu';folder.mkdir(exist_ok=True)
selected=[(Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/parser-cpu-run-47292514764/refusal-reader-controls.json'),Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/parser-cpu-run-47292514764/refusal-controls-5lvte9el'))]
sha=lambda b:hashlib.sha256(b).hexdigest()
def inventory(root):
 rows=[]
 paths=[root]
 for current,dirs,files in os.walk(root,followlinks=False):
  paths += [Path(current)/name for name in dirs+files]
 for path in sorted(paths,key=lambda p:p.relative_to(root).as_posix()):
  s=path.lstat();relative=path.relative_to(root).as_posix();assert not Path(relative).is_absolute() and '..' not in Path(relative).parts
  assert not os.listxattr(path,follow_symlinks=False),'I refuse unarchived extended attributes.'
  kind='directory' if stat.S_ISDIR(s.st_mode) else 'symlink' if stat.S_ISLNK(s.st_mode) else 'regular' if stat.S_ISREG(s.st_mode) else None
  assert kind is not None
  row=dict(name=relative,kind=kind,dev=s.st_dev,ino=s.st_ino,mode=stat.S_IMODE(s.st_mode),uid=s.st_uid,gid=s.st_gid,mtime_ns=s.st_mtime_ns,atime_ns=s.st_atime_ns)
  if kind=='regular':assert s.st_nlink==1;body=path.read_bytes();row.update(size=len(body),sha256=sha(body));assert len(body)==s.st_size
  if kind=='symlink':row['target']=os.readlink(path)
  rows.append(row)
 return rows
results=[];before_free=os.statvfs(volume).f_favail
for report,root in selected:
 evidence=json.loads(report.read_bytes());assert evidence['all_specific_refusals_pass'] and len(evidence['controls'])==17 and evidence['native_execution'] is False and evidence['accepted_cpu_observation'] is False and all(r['passed'] for r in evidence['controls']) and Path(evidence['scratch'])==root
 assert root.name in ['refusal-controls-5lvte9el'] and root.is_dir() and not root.is_symlink() and root.resolve().is_relative_to(volume.resolve())
 for process in Path('/proc').iterdir():
  if not process.name.isdigit():continue
  try:
   assert str(root).encode() not in (process/'cmdline').read_bytes(), 'I refuse a referenced live command.'
   for fd in (process/'fd').iterdir():
    try:target_path=Path(os.readlink(fd))
    except (FileNotFoundError,PermissionError):continue
    assert not target_path.is_relative_to(root), 'I refuse an open scratch handle.'
  except (FileNotFoundError,PermissionError,ProcessLookupError):continue
 rows=inventory(root);assert sum(r.get('size',0) for r in rows)<=50*1024*1024
 target=folder/(root.name+'.tar.gz');assert not target.exists()
 ns_string=lambda n:str(n//10**9)+'.'+str(n%10**9).zfill(9)
 with tarfile.open(target,'x:gz',format=tarfile.PAX_FORMAT,dereference=False) as archive:
  for row in rows:
   path=root/row['name'];info=archive.gettarinfo(str(path),arcname=row['name']);info.pax_headers['mtime']=ns_string(row['mtime_ns']);info.pax_headers['atime']=ns_string(row['atime_ns'])
   if row['kind']=='regular':
    with path.open('rb') as stream:archive.addfile(info,stream)
   else:archive.addfile(info)
 with target.open('rb') as stream:os.fsync(stream.fileno())
 # I independently read every archived member and compare the complete inventory.
 with tarfile.open(target,'r:gz') as archive:
  members=archive.getmembers();assert len(members)==len(rows);assert len({m.name for m in members})==len(rows)
  for info,row in zip(members,rows):
   assert info.name==row['name'] and info.mode==row['mode'] and info.uid==row['uid'] and info.gid==row['gid']
   assert info.pax_headers['mtime']==ns_string(row['mtime_ns']) and info.pax_headers['atime']==ns_string(row['atime_ns'])
   if row['kind']=='regular':assert info.isfile() and info.size==row['size'];assert sha(archive.extractfile(info).read())==row['sha256']
   elif row['kind']=='symlink':assert info.issym() and info.linkname==row['target']
   else:assert info.isdir()
 current=inventory(root)
 assert [{k:v for k,v in r.items() if k!='atime_ns'} for r in current]==[{k:v for k,v in r.items() if k!='atime_ns'} for r in rows]
 manifest=folder/(root.name+'.manifest.json');manifest.write_text(json.dumps(dict(source_root=str(root),report=str(report),report_sha256=sha(report.read_bytes()),members=rows,archive=str(target),archive_sha256=sha(target.read_bytes()),archive_bytes=target.stat().st_size,archive_fully_verified=True),indent=2)+'\n')
 with manifest.open('rb') as stream:os.fsync(stream.fileno())
 # I remove only the already verified original entries, never any symlink target.
 for row in sorted(rows,key=lambda r:len(Path(r['name']).parts),reverse=True):
  path=root/row['name'];s=path.lstat();assert (s.st_dev,s.st_ino)==(row['dev'],row['ino'])
  if row['kind']=='directory':assert stat.S_ISDIR(s.st_mode);path.rmdir()
  else:
   assert (stat.S_ISLNK(s.st_mode) if row['kind']=='symlink' else stat.S_ISREG(s.st_mode));path.unlink()
 assert not root.exists()
 result=dict(source_root=str(root),report_sha256=sha(report.read_bytes()),archive=str(target),archive_sha256=sha(target.read_bytes()),archive_bytes=target.stat().st_size,manifest=str(manifest),manifest_sha256=sha(manifest.read_bytes()),entries_preserved=len(rows),regular_bytes_preserved=sum(r.get('size',0) for r in rows),all_bytes_modes_owners_nanosecond_times_links_verified=True,closed_original_scratch_entries_reclaimed=True,symlink_targets_followed_or_removed=False)
 results.append(result);print(json.dumps(result),flush=True)
receipt=dict(observed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),free_inodes_before=before_free,free_inodes_after=os.statvfs(volume).f_favail,only_one_exact_closed_owned_control_tree=True,original_provider_archives_removed=False,source_or_worktree_removed=False,native_execution=False,ci_rerun=False,global_capacity_fix_claimed=False,archives=results)
(folder/'closed-oldcpu-control-compaction.json').write_text(json.dumps(receipt,indent=2)+'\n');Path('/home/jkh/.local/state/nanolang-release-inode-recovery-20261204/closed-oldcpu-control-compaction.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps({k:v for k,v in receipt.items() if k!='archives'}))
