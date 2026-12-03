"""I require my forensic reader to reject changed packet identities and bytes."""
import argparse,hashlib,json,subprocess,sys,tempfile
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--packets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();reader=Path('docs/evidence/prebound-record-read-1298-20261203/read-first-refusals.py').resolve();reports=[]
for case in ['run-head','job-attempt','archive-size','member-digest']:
 with tempfile.TemporaryDirectory(prefix='prebound-reader-',dir=a.out.parent) as d:
  root=Path(d)
  for path in a.packets.iterdir():
   if path.is_file():(root/path.name).symlink_to(path.resolve())
  name={'run-head':'run-terminal.json','job-attempt':'jobs-terminal.json','archive-size':'artifacts-terminal.json','member-digest':'15782928259-members.json'}[case];original=root/name;data=json.loads(original.read_text());original.unlink()
  if case=='run-head':data['head_sha']='0'*40
  if case=='job-attempt':data['jobs'][0]['run_attempt']=2
  if case=='archive-size':next(x for x in data['artifacts'] if x['id']==15782928259)['size_in_bytes']+=1
  if case=='member-digest':data['result.json']['sha256']='0'*64
  original.write_text(json.dumps(data));out=root/'report.json'
  argv=[sys.executable,str(reader),'--packets',str(root),'--out',str(out)];done=subprocess.run(argv,capture_output=True,timeout=90)
  assert done.returncode!=0 and b'AssertionError' in done.stderr and not out.exists(),case
  reports.append(dict(case=case,exit_code=done.returncode,refused=True,output_absent=True,stderr=done.stderr.decode()))
a.out.write_text(json.dumps(dict(controls=reports,reader_sha256=hashlib.sha256(reader.read_bytes()).hexdigest(),native_product_execution=False),indent=2)+'\n');print(len(reports),'reader corruption controls passed')
