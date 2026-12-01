"""I verify visible historical finding provenance without printing values."""
from pathlib import Path
import argparse,collections,hashlib,json,re,subprocess
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',type=Path,required=True);args=p.parse_args();q=Path(__file__).resolve().parent
rows=json.loads((q/'classification.json').read_text());check=json.loads((q/'provider-check.json').read_text());summary=json.loads((q/'summary.json').read_text());assert check['id']==128450637568 and check['conclusion']=='failure'
table=[l.split('|') for l in check['output']['text'].splitlines() if re.match(r'^\| \[\d+\]',l)];assert len(table)==len(rows)==80
cache={}
def blob(commit,path):
 assert re.fullmatch('[a-f0-9]{40}',commit) and not path.startswith('/') and '..' not in Path(path).parts
 key=(commit,path)
 if key not in cache:
  data=subprocess.check_output(['git','show',commit+':'+path],cwd=args.repo);oid=subprocess.check_output(['git','rev-parse',commit+':'+path],cwd=args.repo,text=True).strip();assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==oid;cache[key]=(data,oid)
 return cache[key]
counts=collections.Counter();identities=collections.defaultdict(set)
for r,f in zip(rows,table):
 assert r['incident']==int(re.search(r'\[(\d+)\]',f[1])[1]) and r['commit']==f[4].strip() and r['path']==f[5].strip() and r['line']==int(re.search(r'R(\d+)\)',f[6])[1]);assert r['provider_status']==f[2].strip()=='Triggered' and r['detector']==f[3].strip()=='Generic High Entropy Secret'
 data,oid=blob(r['commit'],r['path']);assert oid==r['source_blob_oid'] and hashlib.sha256(data).hexdigest()==r['source_blob_sha256'];line=data.decode().splitlines()[r['line']-1];m=re.fullmatch(r'\s*"((?:[^"\\]|\\.)*)"\s*:\s*"([a-fA-F0-9]{64})"\s*,?\s*',line);assert m
 key=json.loads('"'+m[1]+'"');value=m[2];assert key==r['field_key'];identities[r['incident']].add(value)
 if r['classification']=='recomputed Git source SHA256':
  source,source_oid=blob(r['recomputed_source_commit'],r['recomputed_source_path']);assert source_oid==r['recomputed_source_blob_oid'] and hashlib.sha256(source).hexdigest()==value and r['actual_source_bytes_recomputed'] is True
 else:assert r['classification']=='declared object digest metadata' and key.endswith('.o')
 assert r['actual_object_bytes_recomputed'] is False;counts[r['classification']]+=1
assert re.search(r'\b234 secrets\b.*\b250 commits\b',check['output']['summary'])
assert len({(r['commit'],r['path']) for r in rows})==29
assert {Path(r['field_key']).name for r in rows if r['classification']=='declared object digest metadata'}=={'list_LexerToken.o','list_token.o','token_helpers.o'}
assert {r['recomputed_source_path'] for r in rows if r['classification']=='recomputed Git source SHA256'}=={'src_nano/compiler/token_value_bytes.nano'}
for f in q.iterdir():
 if not f.is_file():continue
 text=f.read_text()
 for values in identities.values():assert all(value not in text for value in values),f.name
assert counts=={'declared object digest metadata':77,'recomputed Git source SHA256':3};assert sorted(identities)==[37472714,38392193,38392194,38392195] and all(len(v)==1 for v in identities.values())
assert summary['actual_object_recomputations']==0 and summary['actual_source_recomputations']==3 and summary['full_report_coverage_established'] is False and summary['security_gate_passed'] is False
print(json.dumps({'visible_rows':80,'distinct_incidents':4,'object_digest_metadata_rows':77,'recomputed_source_digest_rows':3,'full_report_coverage':False,'security_pass':False}))
