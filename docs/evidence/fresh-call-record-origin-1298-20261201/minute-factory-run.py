from pathlib import Path
import sys,os,json,hashlib,time
w=Path('/home/jkh/.worktrees/nanolang/carrier-field-stores-1213-20261201');q=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/fresh-call-record-origin-1298-20261201');out=q/'cseed-minute-diagnostic';out.mkdir(exist_ok=True);(out/'tmp').mkdir(exist_ok=True)
sys.path.insert(0,str(w));from tests.test_native_shadow_emitter import NativeShadowEmitter
assert os.environ.get('NANO_SHADOW_TIMEOUT_SECONDS')=='60';assert 'NANO_SHADOW_TRACE' not in os.environ
os.chdir(w);NativeShadowEmitter.directory=out/'tmp';cmd=[w/'bin/nanoc_c',w/'tests/selfhost_shadow_emitter.nano','-o',out/'tmp/nanoc_c'];sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();guard={str(p):sha(p) for p in [w/'bin/nanoc_c',w/'tests/test_native_shadow_emitter.py',w/'tests/selfhost_shadow_emitter.nano',w/'src/eval.c',w/'src/env.c',w/'src/eval/evaluated_binding.h']};start=time.monotonic()
try:
 r=NativeShadowEmitter.run_command(cmd,300);code=r.returncode;(out/'stdout').write_text(r.stdout);(out/'stderr').write_text(r.stderr);error=None
except Exception as e:
 code=None;error=repr(e)
assert all(sha(Path(p))==v for p,v in guard.items());record={'command':list(map(str,cmd)),'outer_limit_seconds':300,'shadow_limit_seconds':60,'qualification':False,'original_release_gate_passed':False,'exit_code':code,'exception':error,'elapsed_seconds':time.monotonic()-start,'input_guards':guard,'unchanged_inputs':True,'stage2_factory_executed':False,'emitter_methods_executed':0,'full_native_acceptance':False};product=out/'tmp/nanoc_c'
if product.exists():record['product_sha256']=sha(product)
(out/'result.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record),flush=True)
