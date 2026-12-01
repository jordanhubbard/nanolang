from pathlib import Path
import subprocess,tarfile,shlex,json,hashlib,os,time,signal,shutil
W=Path('/home/jkh/.worktrees/nanolang/carrier-field-stores-1213-20261201');B=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp');Q=B/'origin-clear-phases-corrected-1298-20261201';Q.mkdir();R=Q/'source';R.mkdir();N=B/'fresh-call-record-origin-1298-20261201/fresh-normal';REV='1a1a03fd7c414ed6cc14e01560a94170d8b3bec5';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();save=lambda n,v:(Q/n).write_text(json.dumps(v,indent=2)+'\n')
names=subprocess.check_output(['git','ls-tree','--name-only',REV],cwd=W,text=True).splitlines();proc=subprocess.Popen(['git','archive',REV]+[n for n in names if n!='docs'],cwd=W,stdout=subprocess.PIPE)
with tarfile.open(fileobj=proc.stdout,mode='r|') as archive:archive.extractall(R,filter='data')
assert proc.wait()==0
changed=['src/env.c','src/main.c'];before={n:sha(R/n) for n in changed+['src/eval/value_journal.inc']};normal=json.loads((N/'source-before.json').read_text());assert all(sha(R/n)==h for n,h in normal.items() if n.startswith('src/'))
e=(R/'src/env.c').read_text();m=(R/'src/main.c').read_text();j=(R/'src/eval/value_journal.inc').read_text()
def section(s,a,b):assert s.count(a)==s.count(b)==1;return s[s.index(a):s.index(b,s.index(a))].rstrip()
def replace(s,a,b):assert s.count(a)==1,a;return s.replace(a,b)
a=section(e,'void env_reclaim_static_arrays(','/* I clear variable owners between evaluations');c=section(e,'void env_clear_variables(','/* Free environment */');jj=j[j.index('static void env_journal_clear('):].rstrip();assert jj.endswith('}')
ja=jj.replace('static void env_journal_clear(','static void origin_observe_journal_clear(',1);ja=replace(ja,'    for (size_t i = 0; i < journal->count; ++i) {','    origin_observe("cleanup-journal-start", journal->count);\n    for (size_t i = 0; i < journal->count; ++i) {');ja=replace(ja,'    JournalResourceChunk *chunk = journal->resource_chunks;','    origin_observe("cleanup-journal-retire-done", journal->count);\n    JournalResourceChunk *chunk = journal->resource_chunks;');ja=replace(ja,'    free(journal->array_refs); free(journal->slots); free(journal->values); free(journal);','    origin_observe("cleanup-journal-chunks-done", journal->count);\n    free(journal->array_refs); free(journal->slots); free(journal->values); free(journal);\n    origin_observe("cleanup-journal-free-done", 0);')
aa=a.replace('void env_reclaim_static_arrays(','static void origin_observe_reclaim_arrays(',1);aa=replace(aa,'    if (env->shadow_arrays) {\n        ctx.registered_only = true;','    origin_observe("cleanup-array-roots-done", env->symbol_count);\n    if (env->shadow_arrays) {\n        origin_observe("cleanup-array-registry-start", env->shadow_arrays->capacity);\n        ctx.registered_only = true;');aa=replace(aa,'        for (size_t i = 0; i < env->shadow_arrays->capacity; ++i)\n            env_shadow_array_detach(env, env->shadow_arrays->arrays[i].array);','        origin_observe("cleanup-array-retire-done", env->shadow_arrays->capacity);\n        for (size_t i = 0; i < env->shadow_arrays->capacity; ++i)\n            env_shadow_array_detach(env, env->shadow_arrays->arrays[i].array);\n        origin_observe("cleanup-array-detach-done", env->shadow_arrays->capacity);')
cc=c.replace('void env_clear_variables(','void origin_observe_clear(',1);cc=replace(cc,'    env_symbol_index_invalidate(env);\n    env_reclaim_static_arrays(env);','    origin_observe("cleanup-start", env->symbol_count);\n    env_symbol_index_invalidate(env);\n    origin_observe("cleanup-index-done", env->symbol_count);\n    origin_observe_reclaim_arrays(env);\n    origin_observe("cleanup-arrays-done", env->symbol_count);');cc=replace(cc,'    env->symbol_count = 0;\n    env_journal_clear(env);','    origin_observe("cleanup-bindings-done", env->symbol_count);\n    env->symbol_count = 0;\n    origin_observe_journal_clear(env);\n    origin_observe("cleanup-end", 0);')
def undo(s,oldname,newname):
 s='\n'.join(l for l in s.splitlines() if not l.strip().startswith('origin_observe("'))
 return s.replace(newname,oldname)
assert undo(ja,'env_journal_clear','origin_observe_journal_clear')==jj
assert undo(aa,'env_reclaim_static_arrays','origin_observe_reclaim_arrays').removeprefix('static ')==a
rest=undo(cc,'env_clear_variables','origin_observe_clear').replace('origin_observe_reclaim_arrays','env_reclaim_static_arrays').replace('origin_observe_journal_clear','env_journal_clear');assert rest==c
hooks='static void origin_observe(const char *phase, size_t count) { nl_shadow_observe_phase(true, phase, (int)count); }\n\n'+ja+'\n\n'+aa+'\n\n'+cc+'\n\n';e=replace(e,'#include <string.h>','#include <string.h>\n#include "runtime/shadow_observation.h"');e=replace(e,'/* Free environment */',hooks+'/* Free environment */');assert e.count(a)==e.count(c)==1
m=replace(m,'if (callback_status == 0) env_clear_variables(env);','if (callback_status == 0) {\n            extern void origin_observe_clear(Environment *);\n            if (observe) origin_observe_clear(env);\n            else env_clear_variables(env);\n        }');(R/'src/env.c').write_text(e);(R/'src/main.c').write_text(m);assert sha(R/'src/eval/value_journal.inc')==before['src/eval/value_journal.inc'];save('source-proof.json',{'revision':REV,'before':before,'derived':{n:sha(R/n) for n in changed},'ordinary_cleanup_bodies_unchanged':True,'derived_bodies_equal_after_removing_phase_calls_and_renames':True,'journal_include_unchanged':True,'no_per_constructor_or_loop_logging':True,'qualification':False})
(R/'bin').mkdir();(Q/'tmp').mkdir();(Q/'cache').mkdir();commands=[]
for n in ['env','main']:
 line=next(l for l in (N/'stdout').read_text().splitlines() if l.startswith('/usr/bin/cc ') and f' -c src/{n}.c -o obj/{n}.o' in l);cmd=shlex.split(line);cmd[cmd.index('-o')+1]=str(Q/(n+'.o'));start=time.monotonic()
 with (Q/(n+'.compile.stdout')).open('wb') as so,(Q/(n+'.compile.stderr')).open('wb') as se:run=subprocess.run(cmd,cwd=R,stdout=so,stderr=se,timeout=90)
 commands.append({'command':cmd,'exit_code':run.returncode,'seconds':time.monotonic()-start});save('build.json',commands);assert run.returncode==0
line=next(l for l in (N/'stdout').read_text().splitlines() if l.startswith('/usr/bin/cc ') and ' -o bin/nanoc_c ' in l);cmd=shlex.split(line)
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
