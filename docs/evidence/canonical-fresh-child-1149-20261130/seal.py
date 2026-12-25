from pathlib import Path
import hashlib,json,tarfile,time,datetime
Q=Path(__file__).resolve().parent
P=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/evidence/canonical-fresh-child-1149-20261130');P.mkdir(exist_ok=True)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def guard():
 w=json.loads((Q/'worker.json').read_text());assert w['lease']['current'] and w['fence']==121
 assert datetime.datetime.fromisoformat(w['expires'][:26]+'+00:00').timestamp()>time.time()+20
assert json.loads((Q/'state.json').read_text())['phase']=='complete'
files=sorted(p for p in Q.rglob('*') if p.is_file() and p.name not in ['seal.stdout','seal.stderr','manifest.json','seal-result.json'])
manifest={str(p.relative_to(Q)):{'bytes':p.stat().st_size,'sha256':sha(p)} for p in files};guard()
archive=P/'observations.tar.gz'
with tarfile.open(archive,'w:gz',compresslevel=6) as t:
 for p in files:
  guard();t.add(p,arcname=str(p.relative_to(Q)),recursive=False)
seen=set();raw=0;images=[]
with tarfile.open(archive,'r:gz') as t:
 for m in t:
  guard();f=t.extractfile(m);h=hashlib.sha256();size=0;prefix=b''
  for b in iter(lambda:f.read(1024*1024),b''):
   if not prefix:prefix=b[:256]
   h.update(b);size+=len(b)
  assert manifest[m.name]=={'bytes':size,'sha256':h.hexdigest()};seen.add(m.name);raw+=size
  if prefix[:4]==b'\x7fELF':images.append({'path':m.name,'elf_type':int.from_bytes(prefix[16:18],'little'),'machine':int.from_bytes(prefix[18:20],'little'),'bytes':size})
assert seen==set(manifest)
r={'archive':str(archive),'bytes':archive.stat().st_size,'sha256':sha(archive),'members':manifest,'raw_bytes':raw,'elf_images_and_objects':images,'scope':'I bind both fresh source/provider profiles and actual observations. All134 original methods complete; full SAN still fails221992/5893. My normal original target deletes its final parent/helper after success, so I retain its same-profile helper and observer, not a claim of a captured final normal parent image.','controller_scope':'I execute only canonical94e6c9fef2a plus my three physical harness overlays. Prototype runtime changes are absent; both full original targets and all refusal controls execute once.'}
for base in [Q,P]:(base/'manifest.json').write_text(json.dumps(r,indent=2)+'\n')
summary={'verified':True,'bytes':r['bytes'],'sha256':r['sha256'],'members':len(manifest),'raw_bytes':raw,'elf_images_and_objects':len(images)}
(Q/'seal-result.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
