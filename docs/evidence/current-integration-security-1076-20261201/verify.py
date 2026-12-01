"""I verify captured security checks and digest origins without printing values."""
from pathlib import Path
import argparse,collections,copy,gzip,hashlib,json,re,subprocess,sys
parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--repo',type=Path,required=True);args=parser.parse_args();q=Path(__file__).resolve().parent
sha=lambda b:hashlib.sha256(b).hexdigest();manifest=json.loads((q/'manifest.json').read_text())
for name,digest in manifest['files'].items():assert sha((q/name).read_bytes())==digest,name
captures=json.loads(gzip.decompress((q/'provider-checks.json.gz').read_bytes()));heads=json.loads((q/'pr-heads.json').read_text());rows=json.loads((q/'classification.json').read_text());payloads=json.loads((q/'object-payloads.json').read_text());assert len(captures)==len(heads)==20 and len(rows)==105
head_map={p['number']:p['headRefOid'] for p in heads};assert len(head_map)==20;statuses=collections.Counter();visible=[];reported_counts={}
def validate_check(check):
 assert check['status']=='completed'
 assert check['provider_app']=={'id':46505,'slug':'gitguardian'},'provider-binding'
 summary=check['output'].get('summary') or ''
 if 'skipped its scan' in summary:
  assert check['conclusion']=='neutral','skipped-is-not-success'
 if check['conclusion']=='neutral':assert 'exceeds the configured size limit' in summary and 'skipped its scan' in summary
 elif check['conclusion']=='success':assert not re.search(r'^\| \[\d+\]',check['output'].get('text') or '',re.M)
 else:assert check['conclusion']=='failure'
for capture in captures:
 assert capture['head']==head_map[capture['pr']] and capture['page_count']>=1 and capture['reported_check_count']==capture['observed_check_count'];assert len(capture['gitguardian'])==1
 identities=[r for page in capture['page_check_identities'] for r in page]
 assert len(capture['page_check_identities'])==capture['page_count'] and len(identities)==len({r['id'] for r in identities})==capture['observed_check_count']
 assert {r['id'] for r in identities if r['name']=='GitGuardian Security Checks'}=={r['id'] for r in capture['gitguardian']}

 for check in capture['gitguardian']:
  assert check['head_sha']==capture['head'];validate_check(check);statuses[check['conclusion']]+=1
  if check['conclusion']=='failure':
   number=int(re.search(r'\b(\d+) secrets?\b',check['output']['summary'])[1]);shown=len([l for l in (check['output'].get('text') or '').splitlines() if re.match(r'^\| \[\d+\]',l)])
   reported_counts[capture['pr']]=(number,shown)
   assert (number,shown)==(234,80) if capture['pr']==1068 else number==shown

  for line in (check['output'].get('text') or '').splitlines():
   if re.match(r'^\| \[\d+\]',line):visible.append((capture['pr'],check['id'],line.split('|')))
assert statuses=={'failure':8,'neutral':7,'success':5} and len(visible)==105
assert sum(c['current_release_in_prior_snapshot'] for c in captures)==18
assert {c['pr'] for c in captures if not c['current_release_in_prior_snapshot']}=={1040,1052}
cache={}
def blob(commit,path):
 assert re.fullmatch('[a-f0-9]{40}',commit) and not path.startswith('/') and '..' not in Path(path).parts
 key=(commit,path)
 if key not in cache:
  raw=subprocess.check_output(['git','show',commit+':'+path],cwd=args.repo);oid=subprocess.check_output(['git','rev-parse',commit+':'+path],cwd=args.repo,text=True).strip();assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==oid;cache[key]=(raw,oid)
 return cache[key]
def object_matches(raw,expected):
 assert sha(raw)==expected,'object-sha256'
 assert raw[:6]==b'\x7fELF\x02\x01' and int.from_bytes(raw[16:18],'little')==1 and int.from_bytes(raw[18:20],'little')==183,'object-architecture'
counts=collections.Counter();flagged=set();first=None;per_pr=collections.defaultdict(set);incident_values=collections.defaultdict(set)
for r,(pr,check_id,f) in zip(rows,visible):
 assert r['pr']==pr and r['check_id']==check_id and r['incident']==int(re.search(r'\[(\d+)\]',f[1])[1]) and r['commit']==f[4].strip() and r['path']==f[5].strip() and r['line']==int(re.search(r'R(\d+)\)',f[6])[1]);assert r['provider_status']==f[2].strip()=='Triggered' and r['detector']==f[3].strip()=='Generic High Entropy Secret'
 raw,oid=blob(r['commit'],r['path']);assert oid==r['source_blob_oid'];line=raw.decode().splitlines()[r['line']-1];m=re.fullmatch(r'\s*"((?:[^"\\]|\\.)*)"\s*:\s*"([a-fA-F0-9]{64})"\s*,?\s*',line);assert m;key=json.loads('"'+m[1]+'"');value=m[2];flagged.add(value);assert key==r['field_key'];per_pr[pr].add(r['incident']);incident_values[r['incident']].add(value)
 if r['classification']=='recomputed compiler-object SHA256':
  info=payloads[str(r['incident'])];relative=Path(info['path']);assert not relative.is_absolute() and '..' not in relative.parts;packed=(q/relative).read_bytes();assert sha(packed)==info['packed_sha256'] and len(packed)==info['packed_bytes'];data=gzip.decompress(packed);assert len(data)==info['bytes'] and r['payload']==info['path'];object_matches(data,value);assert (Path(key).stem+'.c').encode() in data;assert r['actual_object_recomputed'] and not r['actual_source_recomputed'];first=first or (data,value)
 elif r['classification']=='recomputed Git source SHA256':
  assert r['recomputed_source_path']=='src_nano/compiler/token_value_bytes.nano';source,_=blob(r['recomputed_source_commit'],r['recomputed_source_path']);assert sha(source)==value and r['actual_source_recomputed'] and not r['actual_object_recomputed']
 else:assert r['classification']=='declared object digest metadata' and key.endswith('.o') and not r['actual_object_recomputed'] and not r['actual_source_recomputed']
 counts[r['classification']]+=1
assert len(flagged)==10 and len({r['incident'] for r in rows})==10 and len(payloads)==6
assert set(per_pr)=={1301,1299,1132,1124,1122,1120,1111,1068}
for pr in [1132,1124,1122,1120,1111]:assert per_pr[pr]=={37472714}
for pr in [1301,1299]:assert per_pr[pr]==set(range(42490735,42490741))
assert per_pr[1068]=={37472714,38392193,38392194,38392195} and all(len(v)==1 for v in incident_values.values())

assert counts=={'recomputed compiler-object SHA256':12,'recomputed Git source SHA256':16,'declared object digest metadata':77}
ledger=args.repo/'docs/evidence/release-ledger-refresh-976-20261201T1525Z'
lm=json.loads((ledger/'manifest.json').read_text())
for name in ['plan.json','supplement.json','after-issues.json.gz','after-prs.json.gz']:assert sha((ledger/name).read_bytes())==lm['files'][name]
assert sha((args.repo/'skills/releasing/lib/scope.py').read_bytes())==lm['classifier_sha256']
sys.path.insert(0,str(args.repo/'skills'));from releasing.lib.scope import blockers
plan_raw=(ledger/'plan.json').read_bytes();scope=blockers(json.loads(gzip.decompress((ledger/'after-issues.json.gz').read_bytes())),json.loads(gzip.decompress((ledger/'after-prs.json.gz').read_bytes())),'5.1.0',json.loads(plan_raw),'jordanhubbard/nanolang',json.loads((ledger/'supplement.json').read_text()),sha(plan_raw))
assert {r['number'] for r in scope if r['kind']=='pr'}=={c['pr'] for c in captures if c['current_release_in_prior_snapshot']}
fallback=json.loads((q/'fallback-observations.json').read_text());assert fallback['code_scanning_response'][0]['status']=='404' and fallback['code_scanning_response'][0]['message']=='no analysis found'
assert fallback['native_secret_alert_metadata_rows']==0 and fallback['native_query_exit_code']==0 and (q/'native-secret-alert-metadata.jsonl').read_bytes()==b''
for f in q.rglob('*'):
 if not f.is_file() or f.parent.name=='objects':continue
 raw=f.read_bytes();text=(gzip.decompress(raw) if f.suffix=='.gz' else raw).decode()
 assert all(value not in text for value in flagged),f.name
controls=[]
try:object_matches(first[0]+b'changed',first[1])
except AssertionError as error:assert str(error)=='object-sha256';controls.append('changed-object-refused')
else:raise AssertionError('I accepted a changed object.')
neutral=copy.deepcopy(next(c['gitguardian'][0] for c in captures if c['gitguardian'][0]['conclusion']=='neutral'));neutral['conclusion']='success'
try:validate_check(neutral)
except AssertionError as error:assert str(error)=='skipped-is-not-success';controls.append('neutral-as-success-refused')
else:raise AssertionError('I accepted a skipped scan as success.')
fake=copy.deepcopy(captures[0]['gitguardian'][0]);fake['provider_app']={'id':0,'slug':'wrong'}
try:validate_check(fake)
except AssertionError as error:assert str(error)=='provider-binding';controls.append('wrong-provider-refused')
else:raise AssertionError('I accepted a different check producer.')
print(json.dumps({'heads':20,'success':5,'neutral':7,'failure':8,'visible_rows':105,'object_occurrences_recomputed':12,'source_occurrences_recomputed':16,'metadata_only':77,'closed_object_payloads':6,'controls':controls,'security_accepted':False}))
