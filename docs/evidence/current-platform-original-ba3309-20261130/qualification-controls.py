import argparse,copy,hashlib,importlib.util,json,subprocess,sys,tempfile
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--capsule',type=Path,required=True);p.add_argument('--repo',type=Path,required=True);p.add_argument('--work',type=Path,required=True);args=p.parse_args()
root=args.capsule.resolve();work=args.work.resolve();work.mkdir(exist_ok=False)
loader=importlib.util.spec_from_file_location('receipt',root/'verify.py');v=importlib.util.module_from_spec(loader);loader.loader.exec_module(v)
m=json.loads((root/'manifest.json').read_bytes());results={}
changed=copy.deepcopy(m);changed['product']='0'*40
bad=work/'altered-manifest.json';bad.write_text(json.dumps(changed)+'\n')
p=subprocess.run([sys.executable,str(root/'verify.py'),'--manifest',str(bad)],capture_output=True,text=True,timeout=30)
(work/'altered-manifest.stdout').write_text(p.stdout);(work/'altered-manifest.stderr').write_text(p.stderr)
assert p.returncode and 'I refuse an altered or unpinned manifest before archive access' in p.stderr
results['altered_manifest_refused_before_archive_access']=True
spec=m['observations']['linux-bootstrap'];part=spec['parts'][0];raw=bytearray((root/part['name']).read_bytes());raw[-1]^=1
with tempfile.TemporaryDirectory(prefix='part-control-',dir=work) as directory:
    target=Path(directory).resolve();(target/part['name']).write_bytes(raw);original=v.ROOT;v.ROOT=target
    try:
        try:v.Archive(spec)
        except AssertionError:results['changed_actual_part_refused']=True
        else:raise AssertionError('I falsely accept a changed actual retained part.')
    finally:v.ROOT=original
profiles={}
for name,platform,other in [('linux-bootstrap','linux','darwin'),('darwin-bootstrap','darwin','linux')]:
    archive=v.Archive(m['observations'][name]);raw=archive.read('bin/nanoc');v.image(raw,platform,'executable')
    try:v.image(raw,other,'executable')
    except AssertionError:refused=True
    else:raise AssertionError('I falsely accept an actual Stage2 image as the other platform.')
    profiles[name]=dict(native_format_passed=True,wrong_platform_refused=refused,bytes=len(raw),sha256=v.sha(raw))
results['actual_installed_stage2_images']=profiles
p=subprocess.run([sys.executable,str(root/'verify.py'),'--repo',str(args.repo),'--current-inputs'],capture_output=True,text=True,timeout=240)
(work/'current-inputs.stdout').write_text(p.stdout);(work/'current-inputs.stderr').write_text(p.stderr)
assert p.returncode and 'I require fully materialized inputs without skip/assume-unchanged flags' in p.stderr
results['changed_sparse_current_checkout_refused']=True
results.update(manifest_sha256=v.sha((root/'manifest.json').read_bytes()),verifier_sha256=v.sha((root/'verify.py').read_bytes()),actual_refusals=5,whole_release=False,whole_platform_matrix=False,archived_products_executed=False)
(work/'controls.json').write_text(json.dumps(results,indent=2)+'\n');print(json.dumps(results,indent=2))
