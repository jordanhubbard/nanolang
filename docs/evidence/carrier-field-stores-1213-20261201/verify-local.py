from pathlib import Path
import json,hashlib,re,gzip,subprocess,collections
q=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/carrier-string-field-stores-1213-20261201');w=Path('/home/jkh/.worktrees/nanolang/carrier-field-stores-1213-20261201');sha=lambda b:hashlib.sha256(b).hexdigest()
def raw(path):
 if path.exists():return path.read_bytes()
 with gzip.open(str(path)+'.retained.gz','rb') as f:return f.read()
def load(path):return json.loads(path.read_text())
def clean(s):assert not any(x in s for x in ['ERROR: AddressSanitizer:','ERROR: LeakSanitizer:','SUMMARY: AddressSanitizer:','runtime error:'])
source=subprocess.check_output(['git','show','HEAD:tests/test_eval.c'],cwd=w).decode();expected=re.findall(r'^\s*TEST\(([^)]+)\);',source.split('int main(void) {',1)[1],re.M);assert len(expected)==134
parser_source=subprocess.check_output(['git','show','HEAD:tests/test_parser.c'],cwd=w).decode();parser_expected=re.findall(r'^[ \t]*TEST\(([^)]+)\);',parser_source.split('int main(void) {',1)[1],re.M);assert len(parser_expected)==75 and not set(parser_expected)&set(expected)
images=['bin/nanoc_c','bin/nanoc-ffi','obj/test_parser_spread_ownership','obj/test_eval_record_binding_ownership','obj/test_env_shared_values','obj/test_eval_cross_environment','obj/test_eval_result_lifetime','obj/test_eval_value_journal','obj/test_eval_hashmap_ownership','obj/test_journal_resource_storage','obj/test_eval_fresh_record_returns'];profiles=[]
for mode in ['normal','san']:
 root=q/mode/'fresh-local';result=load(root/'result.json');assert result['exit_code']==0 and result['fresh_all_dependencies']
 before=load(root/'source-before.json');assert before==load(root/'source-after.json')
 assert before['tests/test_eval.c']==sha(source.encode())
 log=(root/'stdout').read_text();err=(root/'stderr').read_text();clean(log+err)
 actual=re.findall(r'^  Testing ([^.\n]+)\.\.\.',log,re.M);assert collections.Counter(actual)==collections.Counter(expected+parser_expected);assert [n for n in actual if n in expected]==expected;assert [n for n in actual if n in parser_expected]==parser_expected
 spread=[json.loads(s) for s in log.splitlines() if s.startswith('{"case":"spread-')];assert [x['case'] for x in spread]==['spread-'+x for x in ['identifier','nested','call','repeat','error']];assert [x['iterations'] for x in spread]==[1,1,1,128,1] and [x['rejected'] for x in spread]==[False,False,False,False,True]
 for marker in ['All parser tests passed!','All eval tests passed!','I preserve live keys and retired generations across relocation and rehash.','I refuse chunk, spill and shared-metadata allocation failures.']:assert marker in log
 neighbors=load(root/'neighbors/result.json');assert neighbors['exit_code']==0 and len([x for x in neighbors['command'] if x.startswith('test-')])==12;clean((root/'neighbors/stdout').read_text()+(root/'neighbors/stderr').read_text())
 measured={}
 for n in images:
  b=raw(root/n);assert b[:6]==b'\x7fELF\x02\x01' and int.from_bytes(b[18:20],'little')==183;assert (b'__asan_init' in b)==(mode=='san') and (b'__ubsan_handle_' in b)==(mode=='san');measured[n]={'bytes':len(b),'sha256':sha(b)}
 if mode=='normal':assert all(measured[n]['sha256']==load(root/'final-images.json')[n]['sha256'] for n in images)
 final=q/mode/'candidate-with-callable-fix';f=load(final/'result.json');assert f['exit_code']==0 and f['fresh_all_dependencies'] is False
 for n,h in f['source_sha256'].items():assert sha((w/n).read_bytes())==h,n
 b=(final/'restored-mutation-candidate').read_bytes();assert sha(b)==f['image_sha256'];assert (b'__asan_init' in b)==(mode=='san') and (b'__ubsan_handle_' in b)==(mode=='san')
 flog=(final/'stdout').read_text();clean(flog+(final/'stderr').read_text());rows=[json.loads(s) for s in flog.splitlines() if s.startswith('{"carrier":')];assert [r['carrier'] for r in rows]==[0,1] and [r['metadata'] for r in rows]==[433,433]
 assert rows[0]['journal_reclaimed']==288 and rows[0]['remaining_gc_objects']==418 and rows[0]['remaining_gc_bytes']==20462
 assert rows[1]['registered']==294 and rows[1]['destroyed']==290 and rows[1]['transferred']==4 and rows[1]['remaining_gc_objects']==rows[1]['remaining_gc_bytes']==0
 for marker in ['I preserve field references across 128 replacements, aliases, raw inputs and caller refusal before GC shutdown.','I preserve a mutated nested STRING field for my C caller after environment close.']:assert flog.count(marker)==1
 assert load(q/mode/'baseline/result.json')['exit_code']!=0 and load(q/mode/'callable-red/result.json')['exit_code']!=0
 profiles.append({'profile':mode,'string_only_full_fresh_components':result,'string_only_source_inputs':len(before),'string_only_actual_images':measured,'string_only_original_eval_methods':len(expected),'string_only_original_parser_methods':len(parser_expected),'string_only_original_neighbors':12,'final_combined_focused_rows':rows,'final_combined_focused_image_sha256':f['image_sha256'],'final_combined_all_dependencies_fresh':False})
assert 'attempting free on address which was not malloc()-ed' in (q/'san/baseline/stderr').read_text()
assert 'got 433, expected 431' in (q/'normal/callable-red/stdout').read_text()
assert '168 byte(s) leaked in 8 allocation(s)' in (q/'san/callable-red/stderr').read_text()
(q/'verification.json').write_text(json.dumps({'base':'5be26e7477bbca021c9d37b459a835bf267773c5','profiles':profiles,'final_whole_compiler_qualified':False,'hosted_ci_required':True,'release_accepted':False},indent=2)+'\n');print('Verified: both STRING-only original fresh cohorts/134+12, original failing mutation/callable controls, and final combined focused normal/SAN custodial controls; full final CI pending')
