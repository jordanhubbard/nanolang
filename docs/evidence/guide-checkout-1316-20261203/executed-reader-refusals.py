from pathlib import Path
import hashlib,json,subprocess,sys,tempfile
base=Path(__file__).resolve().parent;root=base/'guide-run-47240680497';repo=Path('/home/jkh/.worktrees/nanolang/guide-checkout-1316-20261203');reader=repo/'docs/evidence/guide-checkout-1316-20261203/read-guide-packets.py';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();source_sha=sha(reader)
names=['run.json','jobs.json','artifacts.json','15791367791.zip','15790962590.zip','15791367791-members.json','15790962590-members.json'];before={name:sha(root/name)for name in names};rows=[]
for kind,mutated,fragment in [('wrong-head','run.json',"==(RUN,HEAD,1,'pull_request','completed','success')"),('deploy-ran','jobs.json',"('deploy','completed','skipped')"),('existing-report',None,'assert not a.out.exists()')]:
 with tempfile.TemporaryDirectory(prefix='guide-reader-refusal-',dir=base)as directory:
  scratch=Path(directory)
  for name in names:
   if name!=mutated:(scratch/name).symlink_to((root/name).resolve())
  if mutated:
   data=json.loads((root/mutated).read_text())
   if kind=='wrong-head':data['head_sha']='0'*40
   else:
    job,=[j for j in data['jobs']if j['name']=='deploy'];job['conclusion']='success'
   (scratch/mutated).write_text(json.dumps(data))
  out=scratch/'report.json';sentinel=b'I preserve this existing report.\n'
  if kind=='existing-report':out.write_bytes(sentinel)
  done=subprocess.run([sys.executable,'-I',str(reader),'--root',str(scratch),'--repo',str(repo),'--out',str(out)],capture_output=True,timeout=30)
  stderr=done.stderr.decode();assert done.returncode==1 and fragment in stderr and stderr.splitlines()[-1]=='AssertionError'
  assert out.read_bytes()==sentinel if kind=='existing-report'else not out.exists()
  assert sha(reader)==source_sha and {name:sha(root/name)for name in names}==before
  rows.append(dict(case=kind,exit_code=done.returncode,expected_assertion_source=fragment,stderr=stderr,prior_report_preserved=kind=='existing-report',new_acceptance_report_absent=kind!='existing-report'))
report=dict(reader_sha256=source_sha,controls=rows,all_three_refusals_passed=True,immutable_inputs_unchanged=True,scope='I exercise only the three listed metadata/output guards.',reader_native_product_execution=False)
with(root/'reader-refusal-controls.json').open('x')as out:out.write(json.dumps(report,indent=2)+'\n')
print('I refuse a wrong source head, an executed deploy job and a pre-existing report.')
