"""I retain actual static-readback exit/streams and seal this source checkpoint."""
import datetime,hashlib,json,subprocess,sys,time
from pathlib import Path
B=Path(__file__).resolve().parent;R=Path.cwd()
def sha(raw):return hashlib.sha256(raw).hexdigest()
def load(n):return json.loads((B/n).read_bytes())
names=set()
for kind in ('support-review','whole-main-renewed'):
    names.update(load(kind+'-inputs.json'))
    for suffix in ('-review.json','-started.json','-invocation.json'):names.add(str((B/(kind+suffix)).relative_to(R)))
for n in ['support-review-checkpoint.md','support-review-readback.py.txt','verify_support_review.py','native-readiness-github.json','native-readiness-provider-download.json','native-readiness-notes.md']:names.add(str((B/n).relative_to(R)))
names.add('docs/ROADMAP.md');names.add(load('native-readiness-provider-download.json')['path'])
def pins():
    result={}
    for n in sorted(names):
        with (R/n).open('rb') as stream:result[n]=hashlib.file_digest(stream,'sha256').hexdigest()
    return result
before=pins();argv=[sys.executable,'-I','-S','-B','-P',str(B/'support-review-readback.py.txt')];started=datetime.datetime.now(datetime.timezone.utc).isoformat();begin=time.monotonic()
with (B/'support-review-readback.stdout.json').open('xb') as out,(B/'support-review-readback.stderr.txt').open('xb') as err:child=subprocess.run(argv,stdout=out,stderr=err,timeout=60)
after=pins();record=dict(kind='actual_source_and_compressed_cache_readback_no_target_replay',argv=argv,started=started,seconds=time.monotonic()-begin,exit_code=child.returncode,source_before_sha256=before,source_after_sha256=after,sources_unchanged=before==after)
for stream,suffix in [('stdout','stdout.json'),('stderr','stderr.txt')]:
    raw=(B/('support-review-readback.'+suffix)).read_bytes();record[stream+'_bytes']=len(raw);record[stream+'_sha256']=sha(raw)
(B/'support-review-readback-invocation.json').write_text(json.dumps(record,sort_keys=True,indent=2)+'\n')
if not(child.returncode==0 and before==after and record['stderr_bytes']==0):raise RuntimeError('I refuse my source/cache checkpoint readback.')
report=load('support-review-readback.json');record['readback_report_sha256']=sha((B/'support-review-readback.json').read_bytes());record['readback_checks']=report['checks'];record['runtime_source_edited']=False;record['target_definition_executed']=False;record['whole_main_runtime_approved']=False;record['native_accepted']=False;record['release_accepted']=False
(B/'support-review-final-seal.json').write_text(json.dumps(record,sort_keys=True,indent=2)+'\n');print(json.dumps({k:record[k] for k in ('exit_code','sources_unchanged','readback_checks','readback_report_sha256','native_accepted')},sort_keys=True))
