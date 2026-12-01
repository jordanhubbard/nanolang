from pathlib import Path
import json,subprocess,hashlib,shutil,time
q=Path(__file__).parent;p=q/'diagnostic/command/cpu-profile';perf=Path('/usr/lib/linux-nvidia-7.0-tools-7.0.0-1025/perf');sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
for name in ['script-no-inline.stdout','script-no-inline.stderr']:
 if not (p/(name+'.before-provenance-correction')).exists():shutil.copyfile(p/name,p/(name+'.before-provenance-correction'))
argv=[str(perf),'script','--no-inline','-i',str(p/'perf.data')];before={'perf':sha(perf),'data':sha(p/'perf.data')};started=time.monotonic()
with (p/'script-no-inline.stdout').open('wb') as out,(p/'script-no-inline.stderr').open('wb') as err:r=subprocess.run(argv,stdout=out,stderr=err,timeout=60)
record={'argv':argv,'exit_code':r.returncode,'seconds':time.monotonic()-started,'producer_script_sha256':sha(__file__),'inputs_before':before,'inputs_after':{'perf':sha(perf),'data':sha(p/'perf.data')},'stdout_sha256':sha(p/'script-no-inline.stdout'),'stderr_sha256':sha(p/'script-no-inline.stderr'),'analysis_only_no_product_reexecution':True}
(q/'no-inline-producer.json').write_text(json.dumps(record,indent=2)+'\n');assert r.returncode==0 and record['inputs_before']==record['inputs_after'];print('Actual offline no-inline producer recorded; perf executable and perf.data hashes unchanged.')
