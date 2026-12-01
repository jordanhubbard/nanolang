from pathlib import Path
import subprocess,json,signal,time,os,resource
q=Path(__file__).resolve().parent;rows=[]
def run(label,argv,expected):
 started=time.monotonic();p=subprocess.Popen(list(map(str,argv)),cwd=q,env={'PATH':'/usr/bin:/bin','HOME':'/home/jkh','LC_ALL':'C','TMPDIR':str(q),'ASAN_OPTIONS':'detect_leaks=1:abort_on_error=1','UBSAN_OPTIONS':'halt_on_error=1'},stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True);timeout=False
 try:out,err=p.communicate(timeout=60)
 except subprocess.TimeoutExpired:
  timeout=True;os.killpg(p.pid,signal.SIGKILL);out,err=p.communicate(timeout=5)
 (q/(label+'.stdout')).write_bytes(out);(q/(label+'.stderr')).write_bytes(err);row={'label':label,'argv':list(map(str,argv)),'exit_code':p.returncode,'expected':expected,'timeout':timeout,'seconds':time.monotonic()-started,'limit':60};rows.append(row);(q/'emitted-key-focused-result.json').write_text(json.dumps({'commands':rows,'qualification':False,'full_module_compilation':False,'vm_comparison':False,'exact_emitted_function_included':True},indent=2)+'\n');assert p.returncode==expected and not timeout,(label,p.returncode,err.decode(errors='replace')[-1200:]);return err
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
run('focused-build',['/usr/bin/cc','-std=c11','-O1','-g','-Wall','-Wextra','-Werror','-fsanitize=address,undefined','-fno-sanitize-recover=all','-fno-omit-frame-pointer',q/'emitted-key-focused.c','-o',q/'emitted-key-focused','-lm'],0)
for name in ['present','direct-string','absent','wrong-tag']:
 err=run('focused-'+name,[q/'emitted-key-focused',name],-signal.SIGABRT if name in ['absent','wrong-tag'] else 0)
 if name in ['absent','wrong-tag']:
  assert b'nvalue_require_string' in err and b'ERROR: AddressSanitizer' not in err and b'runtime error:' not in err
print(json.dumps(rows,indent=2))
