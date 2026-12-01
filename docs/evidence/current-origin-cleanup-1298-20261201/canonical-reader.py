from pathlib import Path
import subprocess,json,hashlib,os,platform
w=Path('/home/jkh/.worktrees/nanolang/carrier-field-stores-1213-20261201');q=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/origin-clear-phases-corrected-1298-20261201');r=q/'source';rev='1a1a03fd7c414ed6cc14e01560a94170d8b3bec5';proof=json.loads((q/'source-proof.json').read_text());roots=subprocess.check_output(['git','ls-tree','--name-only',rev],cwd=w,text=True).splitlines();entries=subprocess.check_output(['git','ls-tree','-rz',rev,'--']+[v for v in roots if v!='docs'],cwd=w).split(b'\0');n=0;changed=[]
for item in entries:
 if not item:continue
 meta,name=item.split(b'\t',1);mode,kind,oid=meta.split();name=os.fsdecode(name)
 if kind!=b'blob':continue
 p=r/name;raw=os.readlink(p).encode() if mode==b'120000' else p.read_bytes();n+=1;got=hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
 if got!=oid.decode():
  assert name in proof['derived'] and hashlib.sha256(raw).hexdigest()==proof['derived'][name],name
  changed.append(name)
assert sorted(changed)==sorted(proof['derived']);phases=json.loads((q/'phase-readback.json').read_text())['phases'];stderr=(q/'stderr').read_text();rows=[json.loads(l) for l in stderr.splitlines() if l.startswith('{"event":"cseed-shadow-phase"')];sup=rows[-1];assert all(x['clock_ok'] for x in rows) and sup['parent_start_clock_ok'];assert all(x['pid']==sup['child_pid'] for x in rows[:-1]);assert [x['seconds'] for x in phases]==sorted(x['seconds'] for x in phases);assert rows[1]['value']==1139
images={}
for p in [r/'bin/nanoc_c',q/'emitter']:
 raw=p.read_bytes();assert raw[:6]==b'\x7fELF\x02\x01' and int.from_bytes(raw[18:20],'little')==183;images[str(p.relative_to(q))]={'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest(),'architecture':'ELF64 ARM64'}
(q/'canonical-after.json').write_text(json.dumps({'revision':rev,'non_document_git_inputs_verified':n,'only_changed_tracked_files':changed,'actual_images':images,'host':list(platform.uname()),'phase_clock_and_reported_pid_consistency':True,'independent_launched_parent_pid_recorded':False,'qualification':False,'paired_speedup':False},indent=2)+'\n');print(n,'canonical Git inputs checked; only the two derivative files differ; both actual ELF64 ARM64 images verified.')
