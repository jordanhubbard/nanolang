"""I corrupt retained receipts without changing the native test evidence."""
import argparse,hashlib,json,subprocess,tempfile,zipfile
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--repo',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
reader=a.repo/'docs/evidence/packed-record-copy-1298-20261203/read-components.py';original=a.root/'15674627134.zip';metadata=json.loads((a.root/'15674627134.json').read_text());results=[]
for kind in ['run-id','head','profile','digest','stable-source-drift','missing-cohort']:
 with tempfile.TemporaryDirectory(prefix='reader-refusal-',dir=a.root) as tmp:
  tmp=Path(tmp);m=json.loads(json.dumps(metadata));archive=original
  if kind=='run-id':m['workflow_run']['id']+=1
  elif kind=='head':m['workflow_run']['head_sha']='0'*40
  elif kind=='profile':m['name']=m['name'].replace('gcc-normal','clang-normal')
  elif kind=='digest':m['digest']='sha256:'+'0'*64
  else:
   archive=tmp/'changed.zip'
   with zipfile.ZipFile(original) as source,zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as dest:
    for name in source.namelist():
     data=source.read(name)
     if kind=='stable-source-drift' and name in ['sources-before.json','sources-after.json']:
      row=json.loads(data);key=next(n for n in row['candidate'] if n.endswith('/src/env.c'));row['candidate'][key]='0'*64;data=json.dumps(row).encode()
     if kind=='missing-cohort' and name=='commands.json':data=json.dumps([r for r in json.loads(data) if not (r['role']=='candidate' and r['phase']=='original-components')]).encode()
     dest.writestr(name,data)
   m.update(size_in_bytes=archive.stat().st_size,digest='sha256:'+hashlib.sha256(archive.read_bytes()).hexdigest())
  meta=tmp/'meta.json';meta.write_text(json.dumps(m));output=tmp/'output.json'
  command=['python3',str(reader),'--archive',str(archive),'--metadata',str(meta),'--compiler','gcc','--profile','normal','--repo',str(a.repo),'--output',str(output)]
  r=subprocess.run(command,capture_output=True,text=True,timeout=60)
  assert r.returncode!=0 and not output.exists(),kind
  results.append(dict(control=kind,returncode=r.returncode,stderr=r.stderr))
a.output.write_text(json.dumps(results,indent=2)+'\n');print([r['control'] for r in results])
