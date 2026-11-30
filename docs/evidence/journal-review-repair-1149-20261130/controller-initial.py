from pathlib import Path
import json,os,time,datetime,signal,re,subprocess,hashlib,tarfile,shutil
Q=Path(__file__).resolve().parent
W=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/worktrees/default-shadow-1266-20261130')

import shutil
B=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/default-value-journal-1149-20261130/store-fix');overlays=['src/env.c','src/eval.c','src/nanolang.h','src/eval/value_journal.inc','tests/test_eval_value_journal.c'];overlay={n:sha(W/n) for n in overlays};save(Q/'fixed-overlay.json',overlay)
for profile in ['normal','san']:
 root=Q/(profile+'-source');shutil.copytree(B/(profile+'-source'),root,copy_function=shutil.copy2)
 for n in overlays:
  if sha(root/n)!=overlay[n]:(root/n).write_bytes((W/n).read_bytes())
 cmd=json.loads((B/(profile+'-make-command.json')).read_text());save(Q/(profile+'-make-command.json'),cmd)
 out,r=run(profile+'-fixed-units',root,cmd+['test-eval-value-journal','stage1','test-shadow-array-ownership','test-eval-record-binding-ownership','test-eval-public-temporary-arrays','test-eval-scalar-projection-ownership','test-eval-carrier-string-scopes']);assert r['exit']==0 and not r['asan_or_ubsan_error'],r
 for target in ['test-parser','test-eval-effect-metadata-ownership','test-eval']:
  out,r=run(profile+'-fixed-'+target,root,cmd+[target]);assert not r['asan_or_ubsan_error'],r
  if profile=='normal' or target in ['test-parser','test-eval-effect-metadata-ownership']:assert r['exit']==0,r
  else:assert r['exit']==2 and r['full_completion'] and (r['leaked_bytes'],r['leaked_allocations'])==(852,6),r
 assert overlay=={n:sha(root/n) for n in overlay}
assert overlay=={n:sha(W/n) for n in overlay}
state['phase']='complete';save(Q/'fixed-state.json',state);print(json.dumps(state,indent=2))
