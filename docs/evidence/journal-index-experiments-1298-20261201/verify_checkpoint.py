from pathlib import Path
import json,hashlib
p=Path(__file__).parent
metrics=json.loads((p/'journal-index-probes-1298-20261201/measurement-readback.json').read_text())
assert metrics['status']['entries']==262144 and metrics['status']['slots']==524288 and metrics['status']['current_table_match'] and metrics['status']['alternative_valid']
a,b=metrics['metrics'];assert (a['displacement'],a['maximum'],b['displacement'],b['maximum'])==(301619,31,132773,32)
rows=[]
for name,size in [('journal-gc-mixer-1298-20261201',120),('journal-compact-identity-1298-20261201',104),('journal-resource-tags-1298-20261201',120),('journal-combined-layout-1298-20261201',104)]:
 q=p/name;s=json.loads((q/'normal-state.json').read_text());r=json.loads((q/'normal-readback.json').read_text())
 assert s['phase']=='terminal' and s['failed_phase']=='original-untraced-emitter-setup' and s['error_type']=='CalledProcessError'
 assert len(s['commands'])==5 and all(c['exit']==0 and c['seconds']<c['limit'] for c in s['commands'])
 assert r['source_guards_equal'] and r['original_components_passed'] and not r['emitter_setup_passed'] and not r['whole_release'] and r['journal_value_bytes']==size
 assert len(r['method_order'])==134 and len(set(r['method_order']))==134 and len(r['images'])==10 and len(r['spread_rows'])==5
 assert all(i['ELF64_ARM64'] and not i['asan'] and not i['ubsan'] for i in r['images'].values())
 assert 'I stopped shadow execution after 10 seconds.' in (q/'emitter-command.stderr').read_text()
 review=json.loads((q/'review.json').read_text());assert review['session_id'] and review['result']
 rows.append({'candidate':name,'normal_components':True,'emitter_setup':False,'san_run':False,'claude_session':review['session_id']})
o=json.loads((p/'journal-combined-layout-1298-20261201/observer-verified.json').read_text());assert o['synthetic_control_passed'] and o['instrumented_main_syntax_passed'] and o['complete_row']['sizeof_resource']==16 and o['complete_row']['sizeof_value']==104
result={'uniform_snapshot_only':True,'candidates':rows,'observer_compatibility':True,'whole_release':False}
(p/'verified-checkpoint.json').write_text(json.dumps(result,indent=2)+'\n');print('Four negative emitter results, original normal component readbacks, probe statistics and actual observer compatibility agree')
