from pathlib import Path
import subprocess,time,json,os,signal,hashlib
q=Path(__file__).resolve().parent;output=q/'candidate-output.c';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();before=sha(output);commands=[]
def run(label,argv,limit):
 t=time.monotonic();p=subprocess.Popen(list(map(str,argv)),cwd=q,env={'PATH':'/usr/bin:/bin','HOME':'/home/jkh','LC_ALL':'C','TMPDIR':str(q)},stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True);timeout=False
 try:out,err=p.communicate(timeout=limit)
 except subprocess.TimeoutExpired:
  timeout=True;os.killpg(p.pid,signal.SIGKILL);out,err=p.communicate(timeout=5)
 (q/(label+'.stdout')).write_bytes(out);(q/(label+'.stderr')).write_bytes(err);row={'label':label,'argv':list(map(str,argv)),'limit':limit,'exit_code':p.returncode,'timeout':timeout,'seconds':time.monotonic()-t};commands.append(row);(q/'native-diagnostic-result.json').write_text(json.dumps({'commands':commands,'qualification':False,'full_original_corpus':False,'sanitizer_profile':False,'original_600_gate_executed':False,'generated_c_sha256':sha(output),'generated_c_unchanged':sha(output)==before},indent=2)+'\n');return p.returncode
code=run('native-compile',['/usr/bin/cc','-std=c11','-O1','-Wall','-Wextra','-Werror',output,'-o',q/'candidate-native','-lm'],60)
if code==0:run('native-entry',[q/'candidate-native'],60)
assert sha(output)==before
print((q/'native-diagnostic-result.json').read_text())
