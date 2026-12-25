"""I verify a frozen selector census without executing compilers or tests."""
from pathlib import Path
import argparse,ast,collections,gzip,hashlib,json,xml.etree.ElementTree as ET
SHA='b888a6999e3b1298ce0bd6b8ca06096b29cfa98ea33aed203016fc947521f5b9'
sha=lambda b:hashlib.sha256(b).hexdigest()

def load_capsule(root):
 raw=(root/'manifest.json').read_bytes();assert sha(raw)==SHA
 m=json.loads(raw);assert not any(m[k]for k in ['qualification','m1_3_complete','product_or_test_execution'])
 files={}
 for r in m['files']:
  n=Path(r['path']);assert not n.is_absolute()and '..'not in n.parts and str(n)not in files
  packed=(root/r['artifact']).read_bytes();assert len(packed)==r['compressed_bytes']and sha(packed)==r['compressed_sha256']
  b=gzip.decompress(packed);assert len(b)==r['bytes']and sha(b)==r['sha256'];files[str(n)]=b
 assert len(files)==331
 return files

def verify_inventory(q,files):
 assert q['product_revision']=='099e8db9af1cd5baddecf3b0e531c4a5c837830f'
 assert not any(q[k]for k in ['qualification','m1_3_complete','selection_disposition_complete','product_or_test_execution'])
 assert q['no_acceptance_inferred_from_discovery']and q['discovery']['no_process_attempts']
 d=json.loads(files['preparation/discovery.json']);assert not d['errors']and not d['refused_process_calls']and not d['product_or_test_execution']
 assert d['modules']==q['discovery']['methods']
 assert len(q['discovery']['methods'])==q['discovery']['modules']==26
 methods=[]
 for module,rows in q['discovery']['methods'].items():
  for r in rows:
   assert r['id'].startswith(module+'.');methods.append(r['id'])
   source=files['current/'+r['defined_in']];assert sha(source)==r['file_sha256']
   assert r['method_source']in source.decode()and sha(r['method_source'].encode())==r['method_sha256']
   node=ast.parse('if True:\n'+r['method_source']).body[0].body[0]
   assert isinstance(node,ast.FunctionDef)and node.name==r['id'].rsplit('.',1)[-1]
  owner=q['module_sources'][module];assert sha(files['current/'+owner['path']])==owner['sha256']
 assert len(methods)==len(set(methods))==q['discovery']['unique_method_ids']==416
 assert sum(r['skip_at_discovery']for rows in q['discovery']['methods'].values()for r in rows)==9
 assert {g['issue']:g['direct_discovered_methods']for g in q['groups']}=={978:10,979:12,980:284,981:24,985:20,986:37,987:25,1081:4}
 for g in q['groups']:
  assert sum(len(q['discovery']['methods'][m])for m in g['modules'])==g['direct_discovered_methods']
  issue=json.loads(files['preparation/issue-'+str(g['issue'])+'.json']);assert issue['number']==g['issue']and issue['state']=='open'
 assert len(q['make_query']['targets'])==18 and q['make_query']['exit_code']in [0,1]
 assert q['make_query']['argv'][:4]==['make','-f','Makefile.gnu','-qp']
 assert set(q['make_query']['environment_keys'])<={'HOME','PATH','USER','LOGNAME','LANG','LC_ALL','TMPDIR','PKG_CONFIG_PATH'}
 assert sha(files['current/Makefile.gnu'])==q['original_make_sha256']
 assert sha(files['current/tests/run_all_tests.sh'])==q['original_junit_runner_sha256']
 assert sha(files['preparation/product-source-tree.txt'])==q['product_source_tree_sha256']
 names=q['junit_selection'];assert len(names)==q['junit_count']==237 and len({r['id']for r in names})==237
 assert dict(collections.Counter(r['category']for r in names))==q['junit_categories']=={'nl':19,'app':179,'unit':39}
 for r in names:assert sha(files['current/'+r['source']])==r['sha256']and r['id']==r['category']+':'+r['source']
 original=json.loads(files['preparation/junit-original-source-identity.json']);assert original['all237_original_source_bytes_unchanged']and len(original['files'])==237
 for r in original['files']:
  b=files['current/'+r['source']];assert len(b)==r['bytes']and sha(b)==r['sha256']
  assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==r['git_blob']
 comparison=json.loads(files['preparation/junit-original-comparison.json']);assert not comparison['qualification']and not comparison['current_result_claimed']
 oldmanifest=json.loads(files['preparation/original-806-manifest.json'])
 assert sha(files['preparation/original-806-manifest.json'])==comparison['original_806_manifest_sha256']
 current=collections.Counter(('nanolang.'+r['category']+'.'+Path(r['source']).stem,Path(r['source']).stem)for r in names)
 for row,passed in zip(comparison['routes'],[237,237,215,215],strict=True):
  b=files['preparation/original-806-'+row['route']+'.xml'];assert sha(b)==row['xml_sha256']==row['record']['sha256']
  assert row['record']in oldmanifest['files']
  cases=list(ET.fromstring(b).iter('testcase'));assert len(cases)==237
  assert collections.Counter((c.attrib['classname'],c.attrib['name'])for c in cases)==current
  failed=[c.attrib['name']for c in cases if c.find('failure')is not None or c.find('error')is not None]
  assert len(cases)-len(failed)==passed==row['historical_passed']and failed==row['historical_failures']
  assert not any(c.find('skipped')is not None for c in cases)
 old=json.loads(files['preparation/original-64-summary.json']);assert old['failed']==len(old['failures'])==64
 assert all(sum(Path(r['source']).name==f['name']for r in names)==1 for f in old['failures'])
 assert len(q['runtime_sidecars'])==1
 for r in q['runtime_sidecars']:assert not r['symlink']and r['unchanged_from806']and sha(files['current/'+r['contract']])==r['sha256']
 assert q['producer_policy']['979']['native_compilers']==['nanoc_c','nanoc_stage1','nanoc_stage2']
 assert q['producer_policy']['979']['bytecode_producers']==['nano_virt','nanoc_stage1','nanoc_stage2']
 assert q['producer_policy']['987']['default_compilers']==['nanoc_c','nano_virt','nanoc_stage1','nanoc_stage2']
 assert q['producer_policy']['1081']['junit_compile_seconds']==120 and q['producer_policy']['1081']['junit_run_seconds']==60
 assert q['historical_junit_comparison']['whole237_seed_nanoisa_to_c_aot_receipt_missing']
 return {'unittest_methods':416,'junit_sources':237,'original_failures_retained':64,'qualification':False}

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--archive',type=Path,default=Path(__file__).resolve().parent);a=p.parse_args()
 files=load_capsule(a.archive);q=json.loads(files['preparation/inventory.json'])
 index=[line for line in (a.archive/'case-ids.txt').read_text().splitlines()if line and not line.startswith('#')]
 expected=sorted(r['id']for rows in q['discovery']['methods'].values()for r in rows)+[r['id']for r in q['junit_selection']]
 assert index==expected
 print(json.dumps(verify_inventory(q,files)))
if __name__=='__main__':main()
