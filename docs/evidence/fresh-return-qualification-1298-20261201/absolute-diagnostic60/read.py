from pathlib import Path
import json,copy
q=Path(__file__).parent

def extract(text):
 rows=[];decoder=json.JSONDecoder();offset=0
 while True:
  offset=text.find('{"event":"cseed-shadow-phase"',offset)
  if offset<0:break
  row,size=decoder.raw_decode(text[offset:]);rows.append(row);offset+=size
 return rows

def verify(rows):
 status=[r for r in rows if r['phase']=='supervisor-status'];assert len(status)==1;status=status[0]
 assert status['completed'] and status['reaped'] and not status['parent_timeout'] and not status['clock_failure'] and status['exit_code']==0 and status['signal']==0 and status['deadline_seconds']==60
 assert status['parent_start_clock_ok'] and status['pid']==json.loads((q/'product-identity.json').read_text())['pid']
 child=status['child_pid'];assert child>0;events={}
 for row in rows:
  assert row['clock_ok']
  if row['phase']=='supervisor-status':continue
  assert row['pid']==child and row['phase'] not in events;events[row['phase']]=row
 for name in ['dispatch-start','report-start','report-returned','dispatch-returned','completion-written','flush-start','flush-end']:assert name in events
 assert events['report-start']['value']==1139 and events['report-returned']['value']==1 and events['dispatch-returned']['value']==1 and events['completion-written']['value']==1
 ns=lambda r:r['monotonic_seconds']*10**9+r['monotonic_nanoseconds'];start=status['parent_start_seconds']*10**9+status['parent_start_nanoseconds'];times={name:(ns(row)-start)/1e9 for name,row in events.items()};assert all(times[a]<=times[b] for a,b in zip(events,list(events)[1:]));assert ns(status)>=ns(events['flush-end'])
 return {'parent_pid':status['pid'],'child_pid':child,'selected_tests':1139,'aggregate_success':True,'times_from_parent_start_seconds':times,'reap_observed_seconds':(ns(status)-start)/1e9,'post_report_to_dispatch_return_seconds':(ns(events['dispatch-returned'])-ns(events['report-returned']))/1e9,'supervisor':status,'qualification':False,'original10_gate_passed':False}
rows=extract((q/'command.stderr').read_text());result=verify(rows);controls={}
for name,mutate in [('wrong-child',lambda r:r[0].__setitem__('pid',-1)),('wrong-parent',lambda r:r[-1].__setitem__('pid',-1)),('missing-parent-clock',lambda r:r[-1].__setitem__('parent_start_clock_ok',False)),('wrong-count',lambda r:next(x for x in r if x['phase']=='report-start').__setitem__('value',1138)),('false-aggregate',lambda r:next(x for x in r if x['phase']=='report-returned').__setitem__('value',0)),('timeout-status',lambda r:r[-1].__setitem__('parent_timeout',True))]:
 altered=copy.deepcopy(rows);mutate(altered)
 try:verify(altered)
 except AssertionError:controls[name]='refused'
 else:raise AssertionError('I accepted a corrupt diagnostic: '+name)
try:extract('{"event":"cseed-shadow-phase"')
except json.JSONDecodeError:controls['truncated-row']='refused'
else:raise AssertionError('I accepted a truncated row')
guard=json.loads((q/'guard.json').read_text());assert guard['source_tool_image_equal'] and guard['cache_equal'];result['guard']=guard;result['reader_controls']=controls;(q/'verified.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
