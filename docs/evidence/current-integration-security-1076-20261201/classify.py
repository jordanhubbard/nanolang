from pathlib import Path
import json,subprocess,re,hashlib,gzip,collections
w=Path('/home/jkh/.worktrees/nanolang/carrier-field-stores-1213-20261201');b=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp');q=b/'current-integration-security-1076-20261201';prior={r['incident']:r for r in json.loads((b/'journal-hosted-origin-1a1a-20261201/gitguardian-classification.json').read_text())};summary=json.loads((q/'summary.json').read_text());records=[];blobs={};payloads={};(q/'objects').mkdir(exist_ok=True)
for report in summary:
 for check in json.loads((q/(str(report['pr'])+'.json')).read_text()):
  for l in (check['output'].get('text') or '').splitlines():
   if not re.match(r'^\| \[\d+\]',l):continue
   f=l.split('|');incident=int(re.search(r'\[(\d+)\]',f[1])[1]);commit=f[4].strip();path=f[5].strip();line=int(re.search(r'R(\d+)\)',f[6])[1]);assert re.fullmatch('[a-f0-9]{40}',commit) and not path.startswith('/') and '..' not in Path(path).parts
   key=(commit,path)
   if key not in blobs:
    raw=subprocess.check_output(['git','show',commit+':'+path],cwd=w);oid=subprocess.check_output(['git','rev-parse',commit+':'+path],cwd=w,text=True).strip();assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==oid;blobs[key]=(raw,oid)
   raw,oid=blobs[key];target=raw.decode().splitlines()[line-1];m=re.fullmatch(r'\s*"((?:[^"\\]|\\.)*)"\s*:\s*"([a-fA-F0-9]{64})"\s*,?\s*',target);assert m,(report['pr'],path,line);field=json.loads('"'+m[1]+'"');value=m[2];r={'pr':report['pr'],'check_id':check['id'],'incident':incident,'commit':commit,'path':path,'line':line,'field_key':field,'source_blob_oid':oid,'provider_status':f[2].strip(),'detector':f[3].strip(),'actual_object_recomputed':False,'actual_source_recomputed':False}
   if incident in prior:
    old=prior[incident];assert field==old['object'];p=Path(old['recomputed_matching_files'][0]);data=p.read_bytes() if p.is_file() else gzip.decompress(Path(str(p)+'.retained.gz').read_bytes());assert hashlib.sha256(data).hexdigest()==value;assert data[:6]==b'\x7fELF\x02\x01' and int.from_bytes(data[16:18],'little')==1 and int.from_bytes(data[18:20],'little')==183
    packed=gzip.compress(data,mtime=0);name='objects/'+str(incident)+'.o.gz';dest=q/name
    if dest.exists():assert gzip.decompress(dest.read_bytes())==data
    else:dest.write_bytes(packed)
    payloads[incident]={'path':name,'bytes':len(data),'packed_bytes':len(packed),'packed_sha256':hashlib.sha256(packed).hexdigest(),'architecture':'ELF64 ARM64 relocatable'};r.update(classification='recomputed compiler-object SHA256',actual_object_recomputed=True,payload=name)
   elif (field.startswith('src_nano/') or '/src_nano/' in field) and field.endswith('.nano'):
    relative='src_nano/'+field.split('src_nano/',1)[1];data=subprocess.check_output(['git','show',commit+':'+relative],cwd=w);assert hashlib.sha256(data).hexdigest()==value;r.update(classification='recomputed Git source SHA256',actual_source_recomputed=True,recomputed_source_path=relative,recomputed_source_commit=commit)
   else:assert field.endswith('.o');r['classification']='declared object digest metadata'
   records.append(r)
assert len(records)==105 and len({r['incident'] for r in records})==10
counts=dict(collections.Counter(r['classification'] for r in records));assert counts=={'recomputed compiler-object SHA256':12,'recomputed Git source SHA256':16,'declared object digest metadata':77},counts
for name,data in [('classification.json',records),('object-payloads.json',payloads),('classification-summary.json',{'visible_occurrences':len(records),'unique_incidents':10,'classifications':counts,'locally_closed_object_payloads':len(payloads),'full_historical_report_coverage':False,'integrated_security_acceptance':False})]:(q/name).write_text(json.dumps(data,indent=2)+'\n')
print(json.dumps({'rows':len(records),'incidents':10,'counts':counts,'closed_object_payloads':len(payloads),'packed_object_bytes':sum(v['packed_bytes'] for v in payloads.values())}))
