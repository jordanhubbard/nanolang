import hashlib,json,os,shutil,subprocess,sys,tempfile
from pathlib import Path
root=Path('/var/tmp/nanolang-darwin-publication-qkk55gi3').resolve();b=Path(__file__).resolve().parent
old=subprocess.check_output(['git','show','948111535b:tests/test_release_workflow.sh'],cwd=root)
(b/'release-workflow-predecessor.sh').write_bytes(old)
r=subprocess.run(['bash',str(b/'release-workflow-predecessor.sh')],cwd=root,capture_output=True,text=True)
assert r.returncode==1 and 'missing release workflow step: gh issue list'in r.stderr
(b/'release-workflow-predecessor.stdout').write_text(r.stdout);(b/'release-workflow-predecessor.stderr').write_text(r.stderr)
rows=[{'name':'original-inline-check-baseline','exit_code':r.returncode,'script_sha256':hashlib.sha256(old).hexdigest()}]
source=(root/'skills/releasing/check_scope.py').read_text()
for name,before,after in [('lower-query-limit',"'--limit', '1000'","'--limit', '999'"),('omit-pr-query',"('issue', 'pr')","('issue',)"),('query-closed-work',"'--state', 'open'","'--state', 'closed'")]:
 assert source.count(before)==1
 with tempfile.TemporaryDirectory(prefix='scope-mutation-',dir=b)as temp:
  target=Path(temp)
  for path in ['docs/RELEASE_DELIVERY_PLAN.json','scripts/release.sh','skills/releasing/check_scope.py','skills/releasing/lib/scope.py']:
   p=target/path;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(root/path,p)
  (target/'skills/releasing/check_scope.py').write_text(source.replace(before,after))
  code="import sys,unittest;from pathlib import Path;from tests import test_release_gates as m;m.ROOT=Path(sys.argv[1]);unittest.main(module=m,argv=['scope-mutation','ApprovedDeliveryScopeTest.test_delegated_shell_queries_complete_open_issues_and_prs'])"
  r=subprocess.run([sys.executable,'-c',code,str(target)],cwd=root,capture_output=True,text=True,timeout=30)
  (b/(name+'.stdout')).write_text(r.stdout);(b/(name+'.stderr')).write_text(r.stderr)
  assert r.returncode==1 and 'AssertionError'in r.stderr,(name,r.stderr)
  rows.append({'name':name,'exit_code':r.returncode,'caught_by_complete_query_assertion':True})
(b/'release-scope-mutations.json').write_text(json.dumps(rows,indent=2)+'\n');print(json.dumps(rows))
