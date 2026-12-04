from pathlib import Path
import hashlib,json,subprocess,sys,time,zipfile
b=Path(__file__).resolve().parent;r=b/'publication-admission-run-47210196966';r.mkdir(exist_ok=True)
repo=Path('/home/jkh/.worktrees/nanolang/publication-component-admission-1280-20261203')
reader=repo/'docs/evidence/current-packed-copy-1298-20261203/publication-admission-1280/read-published-components.py'
run=47210196966;head='549681b9e606c70891bc3dec24a5fe5f95c1d34b'
api=lambda path:json.loads(subprocess.check_output(['gh','api','repos/jordanhubbard/nanolang/'+path],timeout=120))
artifacts=api(f'actions/runs/{run}/artifacts');jobs=api(f'actions/runs/{run}/jobs?per_page=100')
(r/'artifacts.json').write_text(json.dumps(artifacts,indent=2)+'\n');(r/'jobs.json').write_text(json.dumps(jobs,indent=2)+'\n')
assert artifacts['total_count']==len(artifacts['artifacts']) and jobs['total_count']==len(jobs['jobs'])
for meta in artifacts['artifacts']:
 if not meta['name'].startswith('packed-record-copy-'):continue
 name=meta['name'];compiler,profile=name.removeprefix('packed-record-copy-').removesuffix('-'+head).split('-')
 job=next(j for j in jobs['jobs'] if j['name']==f'My packed record copies ({compiler}, {profile})')
 assert job['head_sha']==head and job['run_id']==run and job['run_attempt']==1
 if job['status']!='completed':print(stem if 'stem' in locals() else name,'awaiting terminal job');continue
 assert job['conclusion']=='success'
 assert all(s['conclusion'] in ['success','skipped'] for s in job['steps'])
 stem=compiler+'-'+profile;archive=r/(str(meta['id'])+'.zip');metadata=r/(stem+'-metadata.json');jobfile=r/(stem+'-job.json');report=r/(stem+'-readback.json')
 metadata.write_text(json.dumps(meta,indent=2)+'\n');jobfile.write_text(json.dumps(job,indent=2)+'\n')
 if not archive.exists():
  partial=archive.with_suffix('.partial');assert not partial.exists()
  with partial.open('xb') as out:subprocess.run(['gh','api',f'repos/jordanhubbard/nanolang/actions/artifacts/{meta["id"]}/zip'],stdout=out,check=True,timeout=240)
  assert partial.stat().st_size==meta['size_in_bytes'] and 'sha256:'+hashlib.sha256(partial.read_bytes()).hexdigest()==meta['digest'];partial.rename(archive)
 assert archive.stat().st_size==meta['size_in_bytes'] and 'sha256:'+hashlib.sha256(archive.read_bytes()).hexdigest()==meta['digest']
 if report.exists():print(stem,'already independently read');continue
 with zipfile.ZipFile(archive) as z:
  assert z.testzip() is None;members=z.namelist();assert len(members)==len(set(members));manifest={n:{'bytes':z.getinfo(n).file_size,'sha256':hashlib.sha256(z.read(n)).hexdigest()} for n in members}
 (r/(stem+'-members.json')).write_text(json.dumps(manifest,indent=2)+'\n')
 argv=[sys.executable,'-I',str(reader),'--archive',str(archive),'--metadata',str(metadata),'--job',str(jobfile),'--repo',str(repo),'--out',str(report),'--head',head,'--run',str(run),'--compiler',compiler,'--profile',profile]
 started=time.time()
 with (r/(stem+'-reader.stdout')).open('xb') as out,(r/(stem+'-reader.stderr')).open('xb') as err:
  done=subprocess.run(argv,stdout=out,stderr=err,timeout=240)
 (r/(stem+'-reader-invocation.json')).write_text(json.dumps(dict(argv=argv,reader_sha256=hashlib.sha256(reader.read_bytes()).hexdigest(),exit_code=done.returncode,seconds=time.time()-started,native_product_execution=False),indent=2)+'\n')
 assert done.returncode==0,(stem,'reader refusal')
 result=json.loads(report.read_text());assert result['accepted_component'] and not result['release_accepted']
 print(json.dumps(dict(profile=stem,job=job['id'],artifact=meta['id'],bytes=archive.stat().st_size,source_hash_comparisons=result['source_hash_comparisons'],frozen_assertions_retained=result['frozen_assertions_retained'],accepted_component=True)))
