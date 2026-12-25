"""I verify my recovered-source focused receipts without executing a product."""
import argparse,gzip,hashlib,json,re,subprocess
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[3]);p.add_argument('--archive',type=Path,default=Path(__file__).resolve().parent);a=p.parse_args()
sha=lambda b:hashlib.sha256(b).hexdigest()
raw=(a.archive/'report.json').read_bytes();assert sha(raw)=='004c56c44f49cbbc124b40e5ba1b9c42f47928728230eae53ef7acc862edb56a'
r=json.loads(raw);assert not r['qualification']and r['normal_make_exit_code']==0
logs={}
for n,row in r['logs'].items():
 b=gzip.decompress((a.archive/(n+'.gz')).read_bytes());assert len(b)==row['bytes']and sha(b)==row['sha256'];logs[n]=b.decode()
for row in r['files']:assert sha((a.repo/row['path']).read_bytes())==row['sha256'],row['path']
assert r['normal_target_count']==14 and r['sanitizer_target_count']==11
assert 'Shape constraints: 3890 passed, 0 failed'in logs['focused-normal.stdout']
for label in ['focused-normal','focused-sanitizers']:
 out=logs[label+'.stdout'];err=logs[label+'.stderr']
 assert 'I found 0 temporary-array ownership failures.'in out
 assert 'I preserve custody declarations through 6 allocation failures and recover.'in out
 rows=[json.loads(line)for line in out.splitlines()if line.startswith('{"case":')]
 cases=[c for c in rows if "expected_reclaims"in c and "actual_reclaims"in c]
 builtins=[c for c in rows if "evaluator_lookups"in c]
 assert len(rows)==23 and len(builtins)==13 and len(cases)==10
 expected={"scalar-argument","string-argument","nested-argument","empty-local-argument","repeated-arguments","early-return","returned-local-alias","global-escape-and-replacement","shadow-only-argument","global-shared-positive"}
 assert {c["case"]for c in cases}==expected and sum(c['actual_reclaims']for c in cases)==84
 assert next(c for c in builtins if c["case"]=="argument-order-once")["side_effects"]==2
 assert all(c['actual_reclaims']==c['expected_reclaims']for c in cases)
 assert not re.search(r'ERROR: (AddressSanitizer|LeakSanitizer)|runtime error:|make:.*Error',err)
assert len(re.findall(r'^Ran 4 tests in ',logs['focused-normal.stderr'],re.M))==2
assert 'Ran 3 tests in 16.458s'in logs['projection.stderr']and logs['projection.stderr'].rstrip().endswith('OK')
s=r['sanitizer_run'];assert s['terminal']and s['exit_code']==0 and not s['command_timeout']and s['ASAN_OPTIONS']=='detect_leaks=1'
assert s['elapsed_seconds']<s['deadline_seconds']==600
flags=' '.join(s['argv']);assert all(x in flags for x in ['-fsanitize=address,undefined','-fno-sanitize-recover=all','-fno-omit-frame-pointer'])
rev='ddd3b5a4ff35678d1906c07c08fc6bbc39b041de'
changed=subprocess.check_output(['git','diff','--name-only',rev,'--','src'],cwd=a.repo,text=True).splitlines();assert changed==['src/nanovirt/codegen.c'],changed
assert r['current_projection_preserved']and r['puck_module_builder_preserved']
print('I verified all11 recovered inputs,14 ordinary targets,11 focused leak-enabled sanitizer targets,3890 shape assertions and three projection methods. Full combined-source qualification remains open.')
