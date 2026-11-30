from pathlib import Path
import hashlib,json,tarfile,datetime,time
Q=Path(__file__).resolve().parent
P=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/evidence/result-helper-lifetime-1149-20261130');P.mkdir(exist_ok=True)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def guard():
 w=json.loads((Q/'worker.json').read_text());assert w['lease']['current'] and w['fence']==137
 assert datetime.datetime.fromisoformat(w['expires'][:26]+'+00:00').timestamp()>time.time()+20
for n in ['baseline-state.json','fixed-state.json','uaf-control-state.json','review-state.json','payload-baseline-state.json','payload-fixed/fixed-state.json','carrier-control/state.json','final-fixed/fixed-state.json','review-final-state.json','review-correction-state.json']:assert json.loads((Q/n).read_text())['phase']=='complete'
assert json.loads((Q/'claude-review.json').read_text())['result']
assert json.loads((Q/'claude-final-review.json').read_text())['result']
assert json.loads((Q/'claude-correction.json').read_text())['result']
files=sorted(p for p in Q.rglob('*') if p.is_file() and p.name not in ['seal.stdout','seal.stderr','manifest.json','seal-result.json'])
manifest={}
for p in files:
 guard();manifest[str(p.relative_to(Q))]={'bytes':p.stat().st_size,'sha256':sha(p)}
archive=P/'observations.tar.gz'
with tarfile.open(archive,'w:gz',compresslevel=3) as t:
 for p in files:
  guard();t.add(p,arcname=str(p.relative_to(Q)),recursive=False)
seen=set();raw=0;elf=0
with tarfile.open(archive,'r:gz') as t:
 for m in t:
  guard();h=hashlib.sha256();size=0;prefix=b'';f=t.extractfile(m)
  for b in iter(lambda:f.read(1048576),b''):
   if not prefix:prefix=b[:4]
   h.update(b);size+=len(b)
  assert manifest[m.name]=={'bytes':size,'sha256':h.hexdigest()};seen.add(m.name);raw+=size;elf+=prefix==b'\x7fELF'
assert seen==set(manifest)
r={'archive':str(archive),'bytes':archive.stat().st_size,'sha256':sha(archive),'members':manifest,'raw_bytes':raw,'elf_objects_and_images':elf,'whole_journal_not_accepted':True,'previous_provider_archive_sha256':'a83cb19ade53db4ac28d1d56a880ae1ba76f3869098e749870f788134905d9d7'}
for p in [Q,P]:(p/'manifest.json').write_text(json.dumps(r,indent=2)+'\n')
s={k:r[k] for k in ['archive','bytes','sha256','raw_bytes','elf_objects_and_images','whole_journal_not_accepted']};s.update(verified=True,members=len(manifest));(Q/'seal-result.json').write_text(json.dumps(s,indent=2)+'\n');print(json.dumps(s,indent=2))
