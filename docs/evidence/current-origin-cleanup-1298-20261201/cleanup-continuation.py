from pathlib import Path
import subprocess,shlex,json,hashlib,os,time,shutil
B=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp');Q=B/'origin-clear-phases-corrected-1298-20261201';R=Q/'source';N=B/'fresh-call-record-origin-1298-20261201/fresh-normal';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();save=lambda n,v:(Q/n).write_text(json.dumps(v,indent=2)+'\n');commands=json.loads((Q/'build.json').read_text())
line=(Q/'link-command.txt').read_text().strip();cmd=shlex.split(line)
for i,arg in enumerate(cmd):
 if arg=='bin/nanoc_c':cmd[i]=str(R/arg)
 elif arg in ['obj/env.o','obj/main.o']:cmd[i]=str(Q/(Path(arg).stem+'.o'))
 elif arg.endswith(('.o','.a')):cmd[i]=str(N/arg)
deps={p:sha(Path(p)) for p in cmd if p.endswith(('.o','.a'))};start=time.monotonic()
with (Q/'link.stdout').open('wb') as so,(Q/'link.stderr').open('wb') as se:run=subprocess.run(cmd,cwd=R,stdout=so,stderr=se,timeout=90)
commands.append({'command':cmd,'exit_code':run.returncode,'seconds':time.monotonic()-start});save('build.json',commands);assert run.returncode==0;save('link-inputs.json',deps)
for p in (N/'bin').glob('*.so'):shutil.copyfile(p,R/'bin'/p.name)
# I use the original Make exports and the original factory's pipes/session/TMPDIR.
runner=Q/'observe.py';runner.write_text('''from pathlib import Path
import os,sys,json,time
sys.path.insert(0,''' + repr(str(R)) + ''')
from tests.test_native_shadow_emitter import NativeShadowEmitter
q=Path('''+repr(str(Q))+''');r=Path('''+repr(str(R))+''');NativeShadowEmitter.directory=q/'tmp';assert os.environ['NANO_SHADOW_TIMEOUT_SECONDS']=='60'
cmd=[r/'bin/nanoc_c',r/'tests/selfhost_shadow_emitter.nano','-o',q/'emitter'];start=time.monotonic();out=NativeShadowEmitter.run_command(cmd,300);(q/'stdout').write_text(out.stdout);(q/'stderr').write_text(out.stderr);(q/'result.json').write_text(json.dumps({'command':list(map(str,cmd)),'exit_code':out.returncode,'seconds':time.monotonic()-start,'shadow_seconds':60,'command_seconds':300,'qualification':False,'original10_passed':False,'cache_context':'New empty private cache; changed observer source paths and two derived objects; no paired speedup.'},indent=2)+'\\n');print('Diagnostic exit',out.returncode,flush=True)
''');(Q/'observe.mk').write_text('.PHONY: __origin_cleanup_observe\n__origin_cleanup_observe:\n\t@/usr/bin/python3 '+str(runner)+'\n');env=dict(os.environ,TMPDIR=str(Q/'tmp'),NANO_BUILD_CACHE=str(Q/'cache'),NANO_SHADOW_TIMEOUT_SECONDS='60',NANO_SHADOW_PHASE_TRACE='1');env.pop('NANO_SHADOW_TRACE',None);run=subprocess.run(['make','-f','Makefile.gnu','-f',str(Q/'observe.mk'),'-j1','CC=/usr/bin/cc','__origin_cleanup_observe'],cwd=R,env=env,timeout=330);assert run.returncode==0
assert all(sha(Path(p))==h for p,h in deps.items());assert all(sha(R/n)==h for n,h in json.loads((Q/'source-proof.json').read_text())['derived'].items());save('terminal-guards.json',{'link_input_bytes_unchanged':True,'derived_source_bytes_unchanged':True})
