from pathlib import Path
import hashlib,json,os,subprocess,time
from tests.native_process import run_captured
q=Path(__file__).resolve().parent/'fold-nanolang-diagnostic';q.mkdir(exist_ok=True);(q/'tmp').mkdir(exist_ok=True);(q/'cache').mkdir(exist_ok=True);w=Path.cwd()
paths=[w/n for n in subprocess.check_output(['git','ls-files','-z']).decode().split('\0') if n and (w/n).is_file()]
paths += [w/'bin'/n for n in ['nanoc_c','nano_virt','nanoisa','nano_vm','nvm2c']]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();before={str(p):sha(p) for p in paths};(q/'inputs-before.json').write_text(json.dumps(before,indent=2)+'\n');(q/'overlay.patch').write_bytes(subprocess.check_output(['git','diff','--','src','src_nano','tests/test_source_array_bounds.py','.github/workflows/source-array-bounds.yml']))
args=[w/'bin/nanoc_c',w/'src_nano/nanoisa_emit.nano','-o',q/'nanoisa_emit'];env={**os.environ,'NANO_SHADOW_TIMEOUT_SECONDS':'60','NANO_SHADOW_PHASE_TRACE':'1','NANO_MODULE_PATH':'modules','NANO_BUILD_CACHE':str(q/'cache'),'TMPDIR':str(q/'tmp')};start=time.monotonic();record={'argv':list(map(str,args)),'outer_limit_seconds':300,'shadow_limit_seconds':60,'qualification':False,'original_shadow10_passed':False,'all_cache_cold':False,'input_count':len(before)}
try:
 r=run_captured(args,timeout=300,cwd=w,env=env);record['returncode']=r.returncode;(q/'stdout').write_bytes(r.stdout);(q/'stderr').write_bytes(r.stderr)
except subprocess.TimeoutExpired as e:
 record['timed_out']=True;(q/'stdout').write_bytes(e.stdout or b'');(q/'stderr').write_bytes(e.stderr or b'')
finally:
 record['elapsed_seconds']=time.monotonic()-start;after={str(p):sha(p) for p in paths};(q/'inputs-after.json').write_text(json.dumps(after,indent=2)+'\n');record['guards_unchanged']=before==after
 if (q/'nanoisa_emit').exists():record['product_sha256']=sha(q/'nanoisa_emit')
 (q/'result.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record,indent=2),flush=True)
