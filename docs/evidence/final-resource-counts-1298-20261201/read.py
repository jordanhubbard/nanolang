from pathlib import Path
import json,copy,hashlib
q=Path(__file__).parent;decoder=json.JSONDecoder()
def scan(text,event):
    marker='{"event":"'+event+'"';rows=[];errors=[];start=0
    while True:
        offset=text.find(marker,start)
        if offset<0:break
        try:row,size=decoder.raw_decode(text[offset:]);rows.append(row);start=offset+size
        except json.JSONDecodeError as e:errors.append({'offset':offset,'error':e.msg});start=offset+len(marker)
    return rows,errors
scalar=['retire_calls','owned_entries','pooled_entries','resource_items','child_items','string_calls','managed_hits','unmanaged_misses','null_calls','ref_zero','ref_one','ref_many']
def validate(row,linked=True):
    assert all(type(row[k]) is int and row[k]>=0 for k in scalar)
    assert all(len(row[k])==32 and all(type(n) is int and n>=0 for n in row[k]) for k in ['owned','unowned'])
    assert sum(row['owned'])+sum(row['unowned'])==row['resource_items']
    assert row['owned_entries']<=row['retire_calls'] and row['pooled_entries']<=row['retire_calls']
    assert row['string_calls']==row['managed_hits']+row['unmanaged_misses']
    assert row['managed_hits']==row['ref_zero']+row['ref_one']+row['ref_many']
    assert row['null_calls']<=row['unmanaged_misses']
    if linked:assert row['string_calls']==sum(row['owned'][8:16])
    for stage in ['cleanup_start','journal_start','journal_end']:
        assert all(type(row[stage][k]) is int and row[stage][k]>=0 for k in ['num_objects','current_usage','total_freed'])
    assert row['cleanup_start']['total_freed']<=row['journal_start']['total_freed']<=row['journal_end']['total_freed']
controls,errors=scan((q/'control-v2/stderr').read_text(),'cseed-shadow-resource-counts');assert not errors and len(controls)==6
for c in controls:validate(c,False)
assert [r['retire_calls'] for r in controls[:-1]]==[1,0,1,0,1]
last=controls[-1];assert last['string_calls']==7 and last['managed_hits']==2 and last['unmanaged_misses']==5 and last['ref_one']==last['ref_many']==1 and last['null_calls']==1
assert scan('prefix-without-newline'+json.dumps(last,separators=(',',':')),'cseed-shadow-resource-counts')[0]==[last]
assert scan(json.dumps(last,separators=(',',':'))[:-3],'cseed-shadow-resource-counts')[1]
refused=[]
for label,key in [('resource-total','resource_items'),('release-total','string_calls'),('reference-total','managed_hits')]:
    bad=copy.deepcopy(last);bad[key]+=1
    try:validate(bad,False)
    except AssertionError:refused.append(label)
    else:raise AssertionError(label)
(q/'reader-controls.json').write_text(json.dumps({'known_control_reports':6,'all_valid':True,'prefix_without_newline_accepted':True,'truncated_row_refused':True,'wrong_totals_refused':refused},indent=2)+'\n')
text=(q/'command.stderr').read_text();phases,phase_errors=scan(text,'cseed-shadow-phase');reports,report_errors=scan(text,'cseed-shadow-resource-counts');parent=json.loads((q/'product-identity.json').read_text())['pid'];supervisors=[r for r in phases if r['phase']=='supervisor-status' and r['pid']==parent];assert len(supervisors)==1;s=supervisors[0];child=s['child_pid'];own=[r for r in reports if r['pid']==child];assert not phase_errors and not report_errors
result=json.loads((q/'result.json').read_text());guard=json.loads((q/'guard.json').read_text());assert result['terminal'] and guard['source_tool_image_equal']
if len(own)!=1:
    output={'counts_available':False,'matching_count_rows':len(own),'other_count_rows':len(reports)-len(own),'supervisor':s,'product':result,'qualification':False}
else:
    c=own[0];validate(c);assert result['returncode']==0 and s['completed'] and s['reaped'] and s['exit_code']==0 and s['signal']==0 and not s['parent_timeout'] and s['deadline_seconds']==60
    assert s['clock_ok'] and s['parent_start_clock_ok'];selected=[r for r in phases if r['pid']==child];by={r['phase']:r for r in selected if r['phase']!='cleanup-journal-progress'};assert by['report-start']['value']==1139 and by['dispatch-returned']['value']==1
    assert by['cleanup-journal-start']['value']==by['cleanup-journal-retire-done']['value'];assert c['ref_zero']==0
    per_release=[]
    for release,name in enumerate(['free','string','signature','hashmap']):per_release.append({'kind':name,'owned':sum(c['owned'][release*8:(release+1)*8]),'unowned':sum(c['unowned'][release*8:(release+1)*8])})
    output={'counts_available':True,'parent_pid':parent,'child_pid':child,'selected_tests':1139,'aggregate_shadow_success':True,'journal_handles':by['cleanup-journal-start']['value'],'counts':c,'per_release':per_release,'gc_objects_reclaimed_during_journal':c['journal_start']['num_objects']-c['journal_end']['num_objects'],'gc_bytes_reclaimed_during_journal':c['journal_end']['total_freed']-c['journal_start']['total_freed'],'gc_object_delta_equals_counted_ref_one':c['journal_start']['num_objects']-c['journal_end']['num_objects']==c['ref_one'],'other_count_rows':len(reports)-1,'source_tool_image_guard':guard,'supervisor':s,'qualification':False,'limits':['Counters add a metadata pass and second membership lookup; timing is not comparable to prior phase/profile observations','Resource categories are recorded release/part/field metadata, not inferred payload allocation roles','Public GC deltas cover the entire journal phase; equivalence to counted String releases is reported, not assumed','No payload graph walk, allocator-size introspection, payload pooling, source repair or original10-second gate acceptance']}
(q/'verified.json').write_text(json.dumps(output,indent=2)+'\n');print(json.dumps(output,indent=2))
