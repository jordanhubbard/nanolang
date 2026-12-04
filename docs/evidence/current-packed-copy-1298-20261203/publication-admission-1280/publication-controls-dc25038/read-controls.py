"""I verify exact integration-head publication controls without publishing."""
import argparse,hashlib,io,json,re,subprocess,zipfile
from pathlib import Path
parser=argparse.ArgumentParser(description=__doc__)
for n in ['root','repo','out']:parser.add_argument('--'+n,type=Path,required=True)
a=parser.parse_args();load=lambda n:json.loads((a.root/n).read_text());sha=lambda b:hashlib.sha256(b).hexdigest()
head='dc25038ca2c07f38bc514f1ea78998b95d7f409b';run=load('run.json');jobs=load('jobs.json')['jobs'];artifacts=load('artifacts.json')['artifacts'];merge=load('merge-api.json')
assert run['id']==47213061492 and run['event']=='pull_request' and run['head_sha']==head and run['status']=='completed' and run['conclusion']=='success'
assert merge['sha']==head and [p['sha'] for p in merge['parents']]==['944633283df4c37329014ece5716930c9b269d80','549681b9e606c70891bc3dec24a5fe5f95c1d34b']
git=lambda *argv:subprocess.check_output(['git',*argv],cwd=a.repo)
assert git('show','-s','--format=%T',head)==git('show','-s','--format=%T',merge['parents'][1]['sha'])
assert len(jobs)==len(artifacts)==2
platforms=[]
for artifact in artifacts:
 assert not artifact['expired'] and artifact['workflow_run']['id']==run['id'] and artifact['workflow_run']['head_sha']==head
 raw=(a.root/(str(artifact['id'])+'.zip')).read_bytes();assert len(raw)==artifact['size_in_bytes'] and 'sha256:'+sha(raw)==artifact['digest']
 with zipfile.ZipFile(io.BytesIO(raw)) as z:
  assert z.namelist()==['result.json','tests.log'] and z.testzip() is None
  result=json.loads(z.read('result.json'));log=z.read('tests.log').decode()
 assert result['head']==head and result['schema']==1 and result['passed'] and not result['release_acceptance']
 assert result['expected_methods']==result['executed_methods']==58 and result['failures']==result['errors']==0 and result['skipped']==[]
 assert re.search(r'Ran 58 tests in [^\n]+\n\nOK\s*$',log)
 assert len(result['source_sha256_before'])==10 and result['source_sha256_before']==result['source_sha256_after']
 for path,digest in result['source_sha256_before'].items():assert sha(git('show',head+':'+path))==digest
 os_name='xcode-27' if result['platform'].startswith('macOS-') else 'ubuntu-latest'
 job,=[j for j in jobs if j['name']=='Publication controls ('+os_name+')']
 assert job['run_id']==run['id'] and job['head_sha']==head and job['status']=='completed' and job['conclusion']=='success'
 assert artifact['name']=='publication-controls-'+os_name+'-'+head
 platforms.append(dict(platform=os_name,job=job['id'],artifact=artifact['id'],zip_bytes=len(raw),zip_sha256=sha(raw),methods=58,skipped=0,seconds=result['seconds'],all_ten_sources_match=True))
assert {r['platform'] for r in platforms}=={'ubuntu-latest','xcode-27'}
report=dict(integration_head=head,parents=[p['sha'] for p in merge['parents']],checked_source_tree_unchanged=True,run=run['id'],event='pull_request',platforms=platforms,paired_methods=116,complete_zip_bytes=sum(r['zip_bytes'] for r in platforms),helper_landed=True,real_final_candidate_qualified=False,real_publication_executed=False,release_accepted=False,root_closed=False,native_product_execution=False)
a.out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
