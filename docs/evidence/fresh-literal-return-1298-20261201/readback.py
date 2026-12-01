from pathlib import Path
import json,re,hashlib,sys
q=Path(__file__).parent;label='normal';lane=q/label;root=lane/'source';san=False
state=json.loads((lane/'state.json').read_text());assert state['phase']=='terminal'
for stage in ['build-controls','corrected-controls','cohort','corrected-cohort','emitter']:
 assert json.loads((lane/(stage+'-source-before.json')).read_text())==json.loads((lane/(stage+'-source-after.json')).read_text())
def logs(name):return ''.join((lane/name/ext).read_text() for ext in ['stdout','stderr'])
for name in ['original-parser','original-spread','original-interpreter-ownership-after-space-recovery','original-storage']:
 assert any(c['label']==name and c['exit_code']==0 and c['seconds']<c['limit'] for c in state['commands']),name
 text=logs(name)
 for bad in ['ERROR: AddressSanitizer','ERROR: LeakSanitizer','SUMMARY: AddressSanitizer','runtime error:']:assert bad not in text,(name,bad)
assert 'All parser tests passed!' in logs('original-parser')
rows=[json.loads(line) for line in logs('original-spread').splitlines() if line.startswith('{"case":')]
assert [r['case'] for r in rows]==['spread-'+c for c in ['identifier','nested','call','repeat','error']]
assert [r['iterations'] for r in rows]==[1,1,1,128,1] and [r['rejected'] for r in rows]==[False,False,False,False,True]
source=(root/'tests/test_eval.c').read_text().split('int main(void) {',1)[1];expected=re.findall(r'^[ \t]*TEST\(([^)]+)\);',source,re.M);assert len(expected)==134
text=logs('original-interpreter-ownership-after-space-recovery');assert re.findall(r'^  Testing ([^.\n]+)\.\.\.',text,re.M)==expected
assert text.count('All eval tests passed!')==1 and 'I retire awaited internal records and preserve pending-task/C-return record custody.' in text
text=logs('original-storage')
for marker in ['I reuse retired metadata, preserve spill history and survive both shared clear orders;','I preserve live keys and retired generations across relocation and rehash.','I refuse chunk, spill and shared-metadata allocation failures.']:assert marker in text
size=int(re.search(r'JournalValue=(\d+) bytes',text).group(1));images={}
for name in ['bin/nanoc_c','bin/nanoc-ffi','obj/test_parser_spread_ownership','obj/test_eval_record_binding_ownership','obj/test_env_shared_values','obj/test_eval_cross_environment','obj/test_eval_result_lifetime','obj/test_eval_value_journal','obj/test_eval_hashmap_ownership','obj/test_journal_resource_storage']:
 data=(root/name).read_bytes();assert data[:6]==b'\x7fELF\x02\x01' and int.from_bytes(data[18:20],'little')==183
 assert (b'__asan_init' in data)==san and (b'__ubsan_handle_' in data)==san
 images[name]={'sha256':hashlib.sha256(data).hexdigest(),'bytes':len(data),'ELF64_ARM64':True,'asan':san,'ubsan':san}
result={'lane':label,'method_order':expected,'spread_rows':rows,'images':images,'journal_value_bytes':size,'source_guards_equal':True,'original_components_passed':True,'emitter_setup_passed':state.get('original_untraced_Cseed_setup_passed',False),'whole_release':False}
(lane/'readback.json').write_text(json.dumps(result,indent=2)+'\n');print(label,'134 ordered methods/spread/storage/source/10 actual images verified; JournalValue',size)
