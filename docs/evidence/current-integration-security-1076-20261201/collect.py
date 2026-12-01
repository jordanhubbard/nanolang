from pathlib import Path
import subprocess,json,re,concurrent.futures,gzip
q=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/current-integration-security-1076-20261201');q.mkdir(exist_ok=True);raw=Path('/tmp/security-open-pr-heads.json').read_bytes();(q/'pr-heads.json').write_bytes(raw);prs=json.loads(raw)
query='[.[].check_runs[]|select(.name=="GitGuardian Security Checks")|{id,head_sha,status,conclusion,details_url,started_at,completed_at,output}]'
def get(pr):
 cmd=['gh','api','--paginate','--slurp',f'repos/jordanhubbard/nanolang/commits/{pr["headRefOid"]}/check-runs?per_page=100']
 with (q/(str(pr['number'])+'.stderr')).open('wb') as err:out=subprocess.check_output(cmd,stderr=err,timeout=60)
 pages=json.loads(out);assert isinstance(pages,list);(q/(str(pr['number'])+'-pages.json.gz')).write_bytes(gzip.compress(out,mtime=0));checks=[c for page in pages for c in page['check_runs'] if c['name']=='GitGuardian Security Checks'];assert isinstance(checks,list) and all(c['head_sha']==pr['headRefOid'] for c in checks);(q/(str(pr['number'])+'.json')).write_text(json.dumps(checks,indent=2)+'\n')
 record={'pr':pr['number'],'head':pr['headRefOid'],'checks':[]}
 for c in checks:
  text=c.get('output',{}).get('text') or '';rows=[l for l in text.splitlines() if re.match(r'^\| \[\d+\]',l)];ids=sorted({int(re.search(r'\[(\d+)\]',l)[1]) for l in rows});record['checks'].append({'id':c['id'],'status':c['status'],'conclusion':c['conclusion'],'visible_rows':len(rows),'incident_ids':ids,'summary':c.get('output',{}).get('summary')})
 return record
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as e:rows=list(e.map(get,prs))
(q/'summary.json').write_text(json.dumps(rows,indent=2)+'\n')
for r in rows:print(json.dumps({'pr':r['pr'],'checks':[{k:v for k,v in c.items() if k!='summary'} for c in r['checks']]}),flush=True)
