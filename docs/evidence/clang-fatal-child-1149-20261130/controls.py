from pathlib import Path
import subprocess,json,time,os,signal,datetime,shutil
Q=Path(__file__).resolve().parent;root=Q/'source';state={'phase':'prepare','commands':[]}
def save():(Q/'controls-state.json').write_text(json.dumps(state,indent=2)+'\n')
flags='-Wall -Wextra -Werror -std=c99 -g -O1 -fPIC -Isrc -D_GNU_SOURCE -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer'
def run(label,argv):
 out=Q/label;out.mkdir();start=time.monotonic()
 with (out/'stdout').open('wb') as so,(out/'stderr').open('wb') as se:
  child=subprocess.Popen(argv,cwd=root,env=dict(os.environ,ASAN_OPTIONS='detect_leaks=1'),stdin=subprocess.DEVNULL,stdout=so,stderr=se,start_new_session=True);state.update(phase=label,pid=child.pid);save()
  try:
   while child.poll() is None:
    assert datetime.datetime.now(datetime.timezone.utc)<datetime.datetime.fromisoformat('2026-11-30T22:03:00+00:00')
    assert time.monotonic()-start<600
    try:child.wait(timeout=1)
    except subprocess.TimeoutExpired:pass
  except BaseException:os.killpg(child.pid,signal.SIGKILL);child.wait(timeout=5);raise
 state['commands'].append({'label':label,'argv':argv,'cwd':str(root),'exit':child.returncode,'seconds':time.monotonic()-start,'deadline_seconds':600,'ASAN_OPTIONS':'detect_leaks=1'});state.pop('pid',None);save()
 print(label,child.returncode,flush=True)
m=root/'Makefile.gnu';text=m.read_text();lines=text.splitlines()
header=next(l for l in lines if l.startswith('tests/test_eval_match_miss_child:')).replace('tests/test_eval_match_miss_child:','build-fatal-observer:',1)
recipe=next(l for l in lines if l.startswith('\t$(CC) $(CFLAGS) -o tests/test_eval_match_miss_child ')).replace('tests/test_eval_match_miss_child tests/test_eval_match_miss_child.c','tests/test_fatal_observer tests/test_fatal_observer.c')
m.write_text(text+'\n'+header+'\n'+recipe+'\n')
(root/'tests/test_fatal_observer.c').write_text('#define main original_eval_suite_main\n#include "test_eval.c"\n#undef main\nint main(void) { test_eval_match_miss_is_terminal(); return 0; }\n')
make=['make','-f','Makefile.gnu','-j2','CC=/usr/bin/clang-18','CFLAGS='+flags,'LDFLAGS=-fsanitize=address,undefined -lm -lcrypto']
run('controls-build',make+['tests/test_eval_match_miss_child','build-fatal-observer']);assert state['commands'][-1]['exit']==0
shutil.copy2(root/'tests/test_eval_match_miss_child',Q/'fixed-real-child')
shutil.copy2(root/'tests/test_fatal_observer',Q/'focused-observer')
run('fixed-direct-child',['./tests/test_eval_match_miss_child']);assert state['commands'][-1]['exit']==1
assert (Q/'fixed-direct-child/stderr').read_text()=='I cannot continue: a checked match reached no successful arm.\n'
run('fixed-observer',['./tests/test_fatal_observer']);assert state['commands'][-1]['exit']==0
negative=root/'tests/fatal_leak_control.c'
negative.write_text('#include <stdlib.h>\n#include <stdio.h>\n#include <string.h>\nstatic void *volatile lost;\nint main(void) { lost=malloc(123); if (!lost) return 90; memset((void *)lost, 7, 123); lost=NULL; fputs("I cannot continue: a checked match reached no successful arm.\\n", stderr); return 1; }\n')
run('negative-build',['/usr/bin/clang-18']+flags.split()+['-o','tests/test_eval_match_miss_child',str(negative),'-fsanitize=address,undefined','-lm','-lcrypto']);assert state['commands'][-1]['exit']==0
shutil.copy2(root/'tests/test_eval_match_miss_child',Q/'negative-leaking-child')
run('negative-direct-child',['./tests/test_eval_match_miss_child']);assert state['commands'][-1]['exit']==1
assert '123 byte(s) leaked in 1 allocation(s)' in (Q/'negative-direct-child/stderr').read_text()
run('negative-observer',['./tests/test_fatal_observer']);assert state['commands'][-1]['exit']==1
assert 'FAILED: !truncated' in (Q/'negative-observer/stdout').read_text()
shutil.copy2(Q/'fixed-real-child',root/'tests/test_eval_match_miss_child')
state['phase']='complete';save()
