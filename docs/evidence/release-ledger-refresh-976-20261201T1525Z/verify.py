"""I verify my retained release-root refresh without writing to GitHub."""
from pathlib import Path
import argparse,copy,gzip,hashlib,json,sys
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',type=Path,required=True);args=p.parse_args();q=Path(__file__).resolve().parent
sha=lambda data:hashlib.sha256(data).hexdigest();manifest=json.loads((q/'manifest.json').read_text())
for n,h in manifest['files'].items():assert sha((q/n).read_bytes())==h,n
assert sha((args.repo/'skills/releasing/lib/scope.py').read_bytes())==manifest['classifier_sha256']
sys.path.insert(0,str(args.repo/'skills'));from releasing.lib.scope import blockers
load=lambda n:json.loads(gzip.decompress((q/n).read_bytes()))
header='<!-- approved-delivery-split-20261128 -->\n**Current delivery: v5.1.0**\n'
def root(before,after):
 assert after['body'].startswith(header),'header'
 assert after['body'].endswith(before['body']),'history'
 assert {k:v for k,v in before.items() if k not in ['body','updatedAt']}=={k:v for k,v in after.items() if k not in ['body','updatedAt']},'metadata'
receipt=json.loads((q/'verification.json').read_text());controls=[]
for n in ['976','1168']:
 before=load(n+'-before.json.gz');after=load(n+'-after.json.gz');root(before,after)
 assert {'number','title','body','state','url','labels','milestone','updatedAt'} <= before.keys() <= after.keys()
 if n=='1168':assert {'headRefOid','headRefName','baseRefName','isDraft'} <= before.keys()
 assert gzip.decompress((q/(n+'-prepared-body.txt.gz')).read_bytes()).decode()==after['body']
 expected=next(r for r in receipt['roots'] if r['number']==int(n))
 assert sha(before['body'].encode())==expected['old_body_sha256'] and sha(after['body'].encode())==expected['new_body_sha256']
 assert len(before['body'].encode())==expected['old_body_bytes_preserved']
 leading=after['body'][:-len(before['body'])]
 for required in ['current-release-readiness-20261201T1525Z','1a1a03fd7c414ed6cc14e01560a94170d8b3bec5','753ec5eadb99','5be26e7477bbca021c9d37b459a835bf267773c5','27.966081s','142 blocking records','pending']:
  assert required in leading,required

 for name,kind in [('wrong-header','header'),('missing-history','history'),('changed-title','metadata')]:
  bad=copy.deepcopy(after)
  if kind=='header':bad['body']='wrong'+bad['body']
  elif kind=='history':bad['body']=bad['body'][:-1]
  else:bad['title']+=' changed'
  try:root(before,bad)
  except AssertionError as error:assert str(error)==kind;controls.append(n+'-'+name)
  else:raise AssertionError('I accepted '+name)
plan_raw=(q/'plan.json').read_bytes();supp_raw=(q/'supplement.json').read_bytes();assert sha(plan_raw)=='989aa8288e7a78ee733a2ef0e355e0b8228e3ef0c5d4a3d925703f5d5bac251f';assert sha(supp_raw)=='152140a45e59a0b8cfd48892eaa51bdd77a0474883e9a7635def516c73d63e5f';plan=json.loads(plan_raw);supp=json.loads(supp_raw);found=[]
for phase in ['before','after']:
 issues=load(phase+'-issues.json.gz');prs=load(phase+'-prs.json.gz');assert len(issues)==141 and len(prs)==20
 result=blockers(issues,prs,'5.1.0',plan,'jordanhubbard/nanolang',supp,sha(plan_raw));assert len(result)==142;found.append(sorted(result,key=lambda r:(r['kind'],r['number'])))
assert found[0]==found[1]
refs={line.split()[1]:line.split()[0] for line in (q/'remote-branch-refs.txt').read_text().splitlines()}
assert refs['refs/heads/main']=='82c0f4f8097bfe41f4fc64f8f887865a43d85fa4' and refs['refs/heads/feat/5.1-service-module-integration']=='17eb29a50bcde959a9d0d7186d32d7db6d72f6c0'
assert json.loads((q/'pr1297-refs.json').read_text())['headRefOid']=='5be26e7477bbca021c9d37b459a835bf267773c5'
assert json.loads((q/'pr1301-refs.json').read_text())['headRefOid']=='1a1a03fd7c414ed6cc14e01560a94170d8b3bec5'
assert plan['counts']['primary_by_delivery']=={'Native lifecycle infrastructure':1,'v5.1.0':33,'v5.2.0':20,'v5.3.0':1}

print(json.dumps({'roots':2,'issue_count':141,'pr_count':20,'unchanged_release_blockers':142,'controls_refused':controls,'release_ready':False}))
