"""I mutate retained evidence only; no native product executes."""
import hashlib,json,subprocess,sys,zipfile
from pathlib import Path
root=Path(__file__).resolve().parent;original=root/'census-15591819615.zip';base=json.loads((root/'fourth-artifact.json').read_text());results=[]
def refuse(label,archive,meta):
 path=root/('control-'+label+'.json');path.write_text(json.dumps(meta))
 r=subprocess.run([sys.executable,str(root/'read-census.py'),str(archive),str(path),'--repository','/home/jkh/.worktrees/nanolang/readonly-record-arguments-1298-20261202'],capture_output=True,text=True)
 assert r.returncode!=0,label
 results.append(dict(control=label,refused=True,exit_code=r.returncode,last_error=r.stderr.strip().splitlines()[-1]))
meta=json.loads(json.dumps(base));meta['digest']='sha256:'+'0'*64;refuse('wrong-digest',original,meta)
meta=json.loads(json.dumps(base));meta['workflow_run']['head_sha']='0'*40;refuse('wrong-source-head',original,meta)
with zipfile.ZipFile(original) as z:
 changed=root/'counter-mutation.zip'
 with zipfile.ZipFile(changed,'w',compression=zipfile.ZIP_STORED) as w:
  for name in z.namelist():
   body=z.read(name)
   if name.endswith('/command.stderr'):
    needle=b'"eligible_bindings":95655';assert body.count(needle)==1;body=body.replace(needle,b'"eligible_bindings":95656')
   if name.endswith('/census-readback.json'):
    r=json.loads(body);r['census']['eligible_bindings']+=1;body=json.dumps(r).encode()
   w.writestr(name,body)
meta=json.loads(json.dumps(base));meta['size_in_bytes']=changed.stat().st_size;meta['digest']='sha256:'+hashlib.sha256(changed.read_bytes()).hexdigest()
refuse('inconsistent-aggregate',changed,meta)
print(json.dumps(dict(native_product_execution=False,controls=results),indent=2))
