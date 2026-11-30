from pathlib import Path
import json,subprocess,hashlib,os,time,datetime,signal,re
Q=Path(__file__).resolve().parent
W=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/worktrees/default-shadow-1266-20261130')
F=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/fatal-child-1149-20261130')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d):p.write_text(json.dumps(d,indent=2)+'\n')
def guard():
 w=json.loads((Q/'worker.json').read_text());assert w['lease']['current'] and w['fence']==123
 assert datetime.datetime.fromisoformat(w['expires'][:26]+'+00:00').timestamp()>time.time()+20
state={'phase':'prepare','commands':[]};save(Q/'offset-state.json',state)
for n in ['ASAN_OPTIONS','LSAN_OPTIONS','UBSAN_OPTIONS','CC','CFLAGS','LDFLAGS','LD_PRELOAD','LD_AUDIT','MAKEFLAGS','MAKEFILES','CPATH','C_INCLUDE_PATH','LIBRARY_PATH','GCC_EXEC_PREFIX','COMPILER_PATH','NANO_CC','NANO_CFLAGS','NANO_LDFLAGS','NANOLANG_ROOT','NANO_ROOT']:assert n not in os.environ,n
def run(label,root,args):
 guard();out=Q/label;out.mkdir();start=time.monotonic()
 with (out/'stdout').open('wb') as so,(out/'stderr').open('wb') as se:
  p=subprocess.Popen(args,cwd=root,env=dict(os.environ,ASAN_OPTIONS='detect_leaks=1'),stdin=subprocess.DEVNULL,stdout=so,stderr=se,start_new_session=True);state.update(phase=label,pid=p.pid);save(Q/'offset-state.json',state)
  try:
   while p.poll() is None:
    guard();assert time.monotonic()-start<600
    try:p.wait(timeout=1)
    except subprocess.TimeoutExpired:pass
  except BaseException:
   try:os.killpg(p.pid,signal.SIGKILL)
   except ProcessLookupError:pass
   p.wait(timeout=5);raise
 t=(out/'stdout').read_text();e=(out/'stderr').read_text();m=re.search(r'SUMMARY: AddressSanitizer: (\d+) byte\(s\) leaked in (\d+) allocation',t+e)
 r={'argv':args,'cwd':str(root),'exit':p.returncode,'seconds':time.monotonic()-start,'deadline_seconds':600,'ASAN_OPTIONS':'detect_leaks=1','leaked_bytes':int(m[1]) if m else 0,'leaked_allocations':int(m[2]) if m else 0,'asan_or_ubsan_error':bool(re.search(r'ERROR: AddressSanitizer:|runtime error:',t+e))};save(out/'result.json',r);state['commands'].append(r);state.pop('pid',None);save(Q/'offset-state.json',state);return out,r
assert json.loads((Q/'fixed-state.json').read_text())['phase']=='complete'
fixture=(W/'tests/test_eval_record_binding_ownership.c').read_text();(Q/'offset-test.c').write_text(fixture);fixture_sha=sha(Q/'offset-test.c');runtime=(W/'src/eval.c').read_text();runtime_sha=sha(W/'src/eval.c');assert runtime_sha==json.loads((Q/'fixed-overlay.json').read_text())['src/eval.c']
old=json.loads((F/'results.json').read_text());guards={}
for profile in ['normal','san']:
 guard();root=Q/(profile+'-source');source=json.loads((Q/(profile+'-source-before.json')).read_text());assert source=={n:sha(root/n) for n in source}
 native={str(p.relative_to(root)):sha(p) for p in root.rglob('*') if p.is_file() and p.suffix in ['.o','.a','.so']};save(Q/(profile+'-offset-native-before.json'),native)
 # I change only the copied fixture's include path; its complete permanent main remains intact.
 full=Q/(profile+'-offset-full.c');full.write_text(fixture.replace('#include "test_eval.c"','#include "'+str(root/'tests/test_eval.c')+'"',1))
 argv=list(next(r for r in old if r.get('phase')==profile+'-build')['argv']);i=argv.index('-o');argv[i+1]=str(Q/(profile+'-offset-full'));argv[i+2]=str(full)
 out,r=run(profile+'-offset-full-build',root,argv);assert r['exit']==0,r
 out,r=run(profile+'-offset-full-run',root,[argv[i+1]]);assert r['exit']==0 and not r['asan_or_ubsan_error'] and not r['leaked_bytes'],r
 if profile=='san':
  # These controls deliberately remove the offset at one cleanup call site each.
  # Correct code and every fixture/assertion remain unchanged in the source checkout.
  driver=Q/'san-offset-driver.c';driver.write_text(full.read_text().replace('int main(void) {','int original_record_binding_suite_main(void) {',1)+'''\nint main(int argc,char **argv) { setvbuf(stdout,NULL,_IONBF,0); if(argc!=2)return 2; if(!strcmp(argv[1],"success"))spread_literal_inputs(); else if(!strcmp(argv[1],"unwind"))spread_literal_unwind(); else if(!strcmp(argv[1],"refusal"))spread_literal_refusal(); else return 2; return 0; }\n''')
  compile_lines=[x for x in (Q/'san-fixed-boundaries/stdout').read_text().splitlines() if ' -c src/eval.c -o obj/eval_frame_metadata_test.o' in x]
  assert len(compile_lines)==1,compile_lines
  import shlex
  compiler=shlex.split(compile_lines[0])
  for mode in ['success','unwind','refusal']:
   start=runtime.index('            if (expr->as.struct_literal.spread_source) {',runtime.index('/* Handle spread syntax'));end=runtime.index('            /* Get struct definition',start);part=runtime[start:end]
   counts={'unwind':'merged_count - borrowed_fields','refusal':'merged_count - borrowed_fields + 1','success':'merged_count - borrowed_fields'}
   if mode=='success':a=part.index('                Value result = eval_create_struct(')
   elif mode=='unwind':a=part.index('                    if (merged_values[merged_count].is_return) {')
   else:a=part.index('                    if (!eval_record_field_context(')
   a=part.index('discard_record_literal_inputs(',a);b=part.index(');',a)+2;call=part[a:b];assert call.count('merged_values + borrowed_fields')==1
   part=part[:a]+call.replace('merged_values + borrowed_fields','merged_values')+part[b:]
   modified=runtime[:start]+part+runtime[end:];src=Q/('wrong-offset-'+mode+'.c');src.write_text(modified);obj=Q/('wrong-offset-'+mode+'.o')
   cc=list(compiler);ci=cc.index('-c');oi=cc.index('-o');cc[ci+1]=str(src);cc[oi+1]=str(obj)
   out,r=run('san-wrong-offset-'+mode+'-compile',root,cc);assert r['exit']==0,r
   link=list(argv);link[i+1]=str(Q/('wrong-offset-'+mode));link[i+2]=str(driver);assert link.count('obj/eval_frame_metadata_test.o')==1;link[link.index('obj/eval_frame_metadata_test.o')]=str(obj)
   out,r=run('san-wrong-offset-'+mode+'-link',root,link);assert r['exit']==0,r
   out,r=run('san-wrong-offset-'+mode+'-refusal',root,[link[i+1],mode]);assert r['exit']!=0 and r['asan_or_ubsan_error'] and 'heap-use-after-free' in (out/'stderr').read_text(),r
 assert source=={n:sha(root/n) for n in source}
 assert native=={n:sha(root/n) for n in native};save(Q/(profile+'-offset-native-after.json'),native);guards[profile]={'source_inputs':len(source),'native_inputs':len(native),'unchanged_before_after':True,'fixture_sha256':fixture_sha}
assert fixture_sha==sha(W/'tests/test_eval_record_binding_ownership.c');assert runtime_sha==sha(W/'src/eval.c');save(Q/'offset-source-native-guards.json',guards);state['phase']='complete';save(Q/'offset-state.json',state);print(json.dumps(state,indent=2))
