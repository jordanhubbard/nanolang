from pathlib import Path
import hashlib,json,tarfile,time
B=Path(__file__).resolve().parent;R=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/worktrees/default-shadow-1266-20261130');P=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/evidence/literal-call-inputs-1149-20261130')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
w=json.loads((B/'worker-fixed.json').read_text());assert w['lease']['current'] and w['fence']==116 and w['conservative_expires_ms']/1000>time.time()+20
files={};members={}
for phase,root in [('final',R),('candidate',B/'baseline-san-fixture-refused-source'),('corrected',B/'baseline-san-type-refused-source')]:
 overlay=json.loads((B/phase/'overlay.json').read_text())
 for n,h in overlay.items():
  if phase!='final' and n=='src/eval.c':continue
  p=root/n;assert sha(p)==h;key=phase+'/'+n;files[key]=p;members[key]={'sha256':h,'bytes':p.stat().st_size}
archive=P/'source-overlays.tar.gz'
with tarfile.open(archive,'w:gz') as t:
 for key,p in files.items():t.add(p,arcname=key,recursive=False)
with tarfile.open(archive) as t:
 ms=t.getmembers();assert len(ms)==len(members)
 for m in ms:
  raw=t.extractfile(m).read();assert members[m.name]=={'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)}
x={'archive':str(archive),'bytes':archive.stat().st_size,'sha256':sha(archive),'members':members,'scope':'I physically retain the exact final and refused-fixture source overlays, in addition to the Git base archive in observations.tar.gz.'}
(P/'source-overlays.json').write_text(json.dumps(x,indent=2)+'\n');(B/'source-overlays.json').write_text(json.dumps(x,indent=2)+'\n');print(json.dumps(x,indent=2))
