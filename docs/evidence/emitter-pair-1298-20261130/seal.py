from pathlib import Path
import hashlib,json,tarfile,datetime,time
Q=Path(__file__).resolve().parent
P=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/evidence/emitter-pair-1298-20261130');P.mkdir(exist_ok=True)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def guard():
 w=json.loads((Q/'worker.json').read_text());assert w['lease']['current'] and w['fence']==147
 assert datetime.datetime.fromisoformat(w['expires'].replace('Z','+00:00')).timestamp()>time.time()+20
for file in Q.glob('*state.json'):
 d=json.loads(file.read_text());assert d['phase']=='complete' and 'pid' not in d and 'gdb_pid' not in d,(file,d)
assert all(r['exit']==0 for r in json.loads((Q/'gates-state.json').read_text())['commands'])
assert all(r['exit']==0 for r in json.loads((Q/'compact-state.json').read_text())['commands'])
files=sorted(p for p in Q.rglob('*') if p.is_file() and not (p.parent==Q and p.name in ['seal.stdout','seal.stderr','manifest.json','seal-result.json']))
manifest={}
for p in files:
 guard();manifest[str(p.relative_to(Q))]={'bytes':p.stat().st_size,'sha256':sha(p)}
archive=P/'observations.tar.gz'
first={}
with tarfile.open(archive,'w:gz',compresslevel=3) as t:
 for p in files:
  guard();name=str(p.relative_to(Q));key=manifest[name]['sha256'];info=t.gettarinfo(str(p),arcname=name)
  if info.issym():info.type=tarfile.REGTYPE;info.linkname='';info.size=manifest[name]['bytes']
  if key in first:
   info.type=tarfile.LNKTYPE;info.linkname=first[key];info.size=0;t.addfile(info)
  else:
   first[key]=name
   with p.open('rb') as f:t.addfile(info,f)
seen=set();verified={};prefixes={};raw=0;elf=0
with tarfile.open(archive,'r|gz') as t:
 for m in t:
  guard()
  if m.islnk():
   assert m.linkname in verified and verified[m.linkname]==manifest[m.name]
   verified[m.name]=verified[m.linkname];prefixes[m.name]=prefixes[m.linkname]
   seen.add(m.name);raw+=manifest[m.name]['bytes'];elf+=prefixes[m.name]==b'\x7fELF';continue
  assert m.isfile();h=hashlib.sha256();size=0;prefix=b'';f=t.extractfile(m)
  for b in iter(lambda:f.read(1048576),b''):
   if not prefix:prefix=b[:4]
   h.update(b);size+=len(b)
  assert manifest[m.name]=={'bytes':size,'sha256':h.hexdigest()};verified[m.name]=manifest[m.name];prefixes[m.name]=prefix;seen.add(m.name);raw+=size;elf+=prefix==b'\x7fELF'
assert seen==set(manifest)
r={'archive':str(archive),'bytes':archive.stat().st_size,'sha256':sha(archive),'members':manifest,'raw_bytes':raw,'elf_objects_and_images':elf,'whole_journal_source_accepted':True,'compact_local_setup_accepted':True,'full_normal_and_strict_sanitizer_accepted':True,'canonical_and_platform_acceptance_pending':True,'duplicate_contents_retained_as_tar_hardlinks':True,'source_symlinks_materialized_as_verified_target_bytes':True,'previous_provider_archive_sha256':'6fb304941a14e7914ddfa27b6d97803f80d757d4141531125f6cbb04911e8604'}
for p in [Q,P]:(p/'manifest.json').write_text(json.dumps(r,indent=2)+'\n')
s={k:r[k] for k in ['archive','bytes','sha256','raw_bytes','elf_objects_and_images','whole_journal_source_accepted','canonical_and_platform_acceptance_pending']};s.update(verified=True,members=len(manifest));(Q/'seal-result.json').write_text(json.dumps(s,indent=2)+'\n');print(json.dumps(s,indent=2))
