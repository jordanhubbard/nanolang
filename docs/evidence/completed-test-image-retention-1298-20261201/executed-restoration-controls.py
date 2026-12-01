from pathlib import Path
import json,hashlib,subprocess,os
q=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/completed-test-image-retention-1298-20261201');inv=json.loads((q/'inventory.json').read_text());e=min(inv['entries'],key=lambda r:r['bytes']);dst=q/'restore-control';dst.mkdir(exist_ok=True);target=dst/e['relative'];cmd=['/usr/bin/python3',str(q/'restore.py'),'--inventory',str(q/'inventory.json'),'--worker',str(q/'worker.json'),'--only',e['relative'],'--destination-root',str(dst)];rows=[]
def run(label,expected):
 r=subprocess.run(cmd,capture_output=True,text=True,timeout=60);(q/(label+'.stdout')).write_text(r.stdout);(q/(label+'.stderr')).write_text(r.stderr);assert (r.returncode==0)==expected;rows.append({'case':label,'exit_code':r.returncode})
run('restore-valid',True)
with target.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==e['sha256']
s=target.stat();assert s.st_mode&0o777==e['mode'] and s.st_mtime_ns==e['mtime_ns'];inode=s.st_ino;run('restore-existing-matching',True);assert target.stat().st_ino==inode
with target.open('r+b') as f:f.write(b'WRONG')
before=target.read_bytes();run('restore-existing-mismatch',False);assert target.read_bytes()==before
target.unlink();packed=Path(inv['root'])/(e['relative']+'.retained.gz');bad=q/'wrong-archive';badpath=bad/(e['relative']+'.retained.gz');badpath.parent.mkdir(parents=True,exist_ok=True);badpath.write_bytes(packed.read_bytes()[:-1]+b'X');cmd.extend(['--archive-root',str(bad)]);run('restore-corrupt-archive',False);assert not target.exists()
(q/'restoration-controls.json').write_text(json.dumps({'selected':e['relative'],'bytes':e['bytes'],'mode_and_mtime_match':True,'matching_existing_inode_preserved':True,'mismatching_existing_bytes_preserved':True,'corrupt_archive_produces_no_output':True,'cases':rows,'images_executed':0},indent=2)+'\n');print(json.dumps(rows))
