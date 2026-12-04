"""I check forced custody, lifecycle/report guards and the exact shared-body inverse."""
import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

BASE=Path(__file__).resolve().parent
_spec=importlib.util.spec_from_file_location('forced_data_body_models',BASE/'check_native_forced_control.py')
a=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(a)
n=a.n;f=n.forced_sampler
results=[]


def record(name,left,right):
    if left!=right:raise RuntimeError((name,left,right))
    results.append(dict(name=name,passed=True))


def refuses(name,action,error_type=(RuntimeError,ValueError,OSError),reason=None):
    try:action()
    except error_type as error:
        if reason is not None and reason not in str(error):raise
    else:raise RuntimeError('I lost refusal '+name)
    results.append(dict(name=name,passed=True))


def function(raw,name):
    node=next(node for node in ast.parse(raw).body if isinstance(node,ast.FunctionDef) and node.name==name)
    return ''.join(raw.splitlines(keepends=True)[node.lineno-1:node.end_lineno])


def main():
    pins=json.loads((BASE/'forced-pre-source-pins.json').read_text())
    for row in pins['files']:
        path=BASE/row['snapshot'] if 'snapshot' in row else BASE/Path(row['source']).name
        record('pinned original source bytes '+path.name,hashlib.sha256(path.read_bytes()).hexdigest(),row.get('sha256',row.get('unchanged_sha256')))
    before=function((BASE/'death-sampler.before-forced.py.txt').read_text(),'bind_finalized')
    current=function((BASE/'death_sampler.py').read_text(),'bind_finalized')
    block=before[before.index("    for name,pipe in record['pipes'].items():"):before.index('    return dict(finalized_sampler_metadata_checked')]
    helper=function((BASE/'sampler_custody.py').read_text(),'bind_streams')
    record('shared retained-stream body is byte identical',helper[helper.index("    for name,pipe in record['pipes'].items():"):],block.rstrip('\n')+'\n')
    call='    stream_custody.bind_streams(record,row,directory,require=require,status=status,sha=sha)\n'
    record('death binder exact whole-function inverse',current.replace(call,block),before)
    record('all prior report classes remain exact source prefix',(BASE/'observer_file.py').read_bytes().startswith((BASE/'observer-file.before-forced.py.txt').read_bytes()),True)
    record('actual forced contract binding verifies',f.verify_binding()['native_execution_approved'],False)
    row,forced,life,manifest=a.run_case()
    args=dict(sample_start_ns=forced['sample_start_ns'],startup=forced['startup'],refusal_ns=forced['refusal_ns'])
    cases={
        'exit refusal':lambda r:r['exit_refusals'].append('failure'),
        'I/O error':lambda r:r['io_errors'].append('failure'),
        'callback error':lambda r:r['callback_errors'].append('failure'),
        'setup error':lambda r:r.update(setup_error='failure'),
        'wrong returncode':lambda r:r.update(returncode=-15),
        'bool returncode':lambda r:r.update(returncode=True),
        'no owned session':lambda r:r.update(owned_session=False),
        'no cleanup decision':lambda r:r.update(cleanup_decided=False),
        'no forced flag':lambda r:r.update(forced_cleanup=False),
        'no finalizer policy':lambda r:r.update(reap_after_finalizers=False),
        'missing action':lambda r:r['forced_actions'].clear(),
        'extra action':lambda r:r['forced_actions'].append(copy.deepcopy(r['forced_actions'][0])),
        'failed signal':lambda r:r['forced_actions'][0].update(call_completed=False),
        'absent signal group':lambda r:r['forced_actions'][0].update(reserved_group_absent=True),
        'wrong reason':lambda r:r['forced_actions'][0].update(reason='other'),
        'non-group action':lambda r:r['forced_actions'][0].update(group=False),
        'early action':lambda r:r['forced_actions'][0].update(monotonic_ns=forced['refusal_ns']-1),
        'EOF before action':lambda r:r['channels']['stderr'].update(first_read_zero_ns=r['forced_actions'][0]['monotonic_ns']-1),
        'finalizer after reap':lambda r:r['channels']['stderr'].update(eof_processing_complete_ns=r['terminal_ns']+1),
        'late reap':lambda r:r.update(terminal_ns=forced['cleanup_deadline_ns']+1),
        'abandoned stream':lambda r:r['channels']['stdout'].update(end='capture_abandoned'),
        'wrong cap':lambda r:r['channels']['stdout'].update(retention_limit=8193),
        'overflow':lambda r:r['channels']['stderr'].update(limit_exceeded=True),
        'truncated count':lambda r:r['channels']['stderr'].update(total_bytes=999),
        'unexpected stdout':lambda r:(r['buffers']['stdout'].extend(b'X'),r['channels']['stdout'].update(total_bytes=1,retained_bytes=1)),
        'unknown stderr':lambda r:r['buffers']['stderr'].__setitem__(0,ord('X'))}
    for name,change in cases.items():
        bad=copy.deepcopy(row);change(bad)
        with patch.object(f.status,'record_from_row',side_effect=AssertionError('strict call reached invalid forced capture')) as probe:
            refuses('forced raw custody refuses '+name,lambda:f.record_from_row(bad,**args),f.status.StatusRefusal)
            record('forced raw refusal precedes strict '+name,probe.call_count,0)
    for name,key,value in [('early refusal','refusal_ns',forced['control_deadline_ns']-1),('changed startup','startup',dict(forced['startup'],stderr_sha256='0'*64))]:
        bad=dict(args);bad[key]=value;refuses(name,lambda:f.record_from_row(row,**bad),f.status.StatusRefusal)
    with patch.object(f.status,'record_from_row',side_effect=f.status.StatusRefusal('I refuse some other status.')):
        refuses('different strict refusal is not expected force',lambda:f.record_from_row(row,**args),f.status.StatusRefusal,'unrelated strict')
    with patch.object(f.status,'record_from_row',return_value={}):
        refuses('strict success cannot admit forced sample',lambda:f.record_from_row(row,**args),f.status.StatusRefusal,'passed strict')
    with patch.object(f.status,'record_from_row',side_effect=RuntimeError('unexpected strict bug')):
        refuses('unexpected strict exception propagates',lambda:f.record_from_row(row,**args),RuntimeError,'unexpected strict bug')
    refuses('positive validator rejects forced record kind',lambda:n.product.status.validate(forced),n.product.status.StatusRefusal)
    record('actual three-query/heartbeat binder baseline',f.bind_lifecycle(**life)['generation_and_progress_bound'],True)
    changes={
        'mid generation':('mid_packet.child.usage.start_absolute',7),
        'post generation':('post_packet.child.usage.start_absolute',7),
        'orphan target':('post_packet.child.first_bsd.ppid',1),
        'stopped target':('post_packet.child.first_bsd.status',4),
        'wrong policy':('ready.kind','nonfatal'),
        'wrong sampler target':('sampler.target_pid',1),
        'early post query':('post_context.outer_start_ns',forced['sampler_reap_observation_ns']-1),
        'late post query':('post_context.outer_end_ns',forced['sampler_reap_observation_ns']+n.product.phase.POST_NS+1),
        'reused helper':('post_context.helper_pid',life['pre_context']['helper_pid']),
        'startup after mid':('sampler.startup.observed_ns',life['mid_context']['outer_end_ns']+1)}
    for name,(path,value) in changes.items():
        bad=copy.deepcopy(life);target=bad;keys=path.split('.')
        for key in keys[:-1]:target=target[key]
        target[keys[-1]]=value
        refuses('forced lifecycle refuses '+name,lambda:f.bind_lifecycle(**bad))
    for name,change in {
        'extra heartbeat':lambda v:v['writes'].insert(2,copy.deepcopy(v['writes'][1])),
        'early heartbeat write':lambda v:v['writes'][1].update(before_ns=v['post_context']['outer_end_ns']-1),
        'late heartbeat receipt':lambda v:next(r for r in v['rows'] if r['row'].get('command')=='h').update(received_ns=v['post_context']['outer_end_ns']+n.product.phase.POST_NS+1),
        'failed heartbeat':lambda v:next(r for r in v['rows'] if r['row'].get('command')=='h')['row'].update(valid=False),
        'wrong reap':lambda v:next(r for r in v['rows'] if r['row'].get('command')=='r')['row'].update(wait_status=14),
        'wrong finish':lambda v:v['finished'].update(wait_status=14),
        'alarm command':lambda v:v['writes'][1].update(command='z')}.items():
        bad=copy.deepcopy(life);change(bad);refuses('forced lifecycle refuses '+name,lambda:f.bind_lifecycle(**bad))
    with tempfile.TemporaryDirectory(prefix='forced-data-') as tmp:
        root=Path(tmp).resolve();directory=root/'capture';directory.mkdir();base=copy.deepcopy(manifest)
        sample=next(r for r in base['processes'] if r['label']=='sample')
        for name,pipe in forced['pipes'].items():
            path=directory/('sample.'+name);path.write_bytes(bytes.fromhex(pipe['raw_hex']));sample['files'][name]['path']=str(path)
        exit_data=copy.deepcopy(sample['exit_observation'])
        # I isolate explicit metadata guards from the canonical owner check here.
        # The full-body suite above uses the real check_owner_manifest instead.
        owner=SimpleNamespace(_owner_closed=True,_pending_signal=None,final_manifest_storage=dict(published=True,error=None,temporary_cleanup_error=None),
            children={'sample':copy.deepcopy(row)},directory=directory,exit_evidence=lambda row:copy.deepcopy(exit_data))
        gate=SimpleNamespace(check_owner_manifest=lambda *args,**kwargs:None)
        record('isolated metadata baseline still binds real bytes',f.bind_finalized(forced,owner,base,owner_io=gate)['retained_sampler_bytes_checked'],True)
        owner_changes={
            'owner not closed':lambda p,m:setattr(p,'_owner_closed',False),
            'pending signal':lambda p,m:setattr(p,'_pending_signal',15),
            'interrupted manifest':lambda p,m:m['controller_owner'].update(interrupted=True),
            'restoration error':lambda p,m:m['controller_owner'].update(handler_restoration_errors=['failure']),
            'incomplete finalization':lambda p,m:m['controller_owner'].update(finalization_complete=False),
            'unpublished storage':lambda p,m:p.final_manifest_storage.update(published=False),
            'storage error':lambda p,m:p.final_manifest_storage.update(error='failure'),
            'dirty non-sampler':lambda p,m:m['processes'][0].update(capture_complete=False),
            'sampler marked complete':lambda p,m:next(r for r in m['processes'] if r['label']=='sample').update(capture_complete=True),
            'sampler callback':lambda p,m:next(r for r in m['processes'] if r['label']=='sample')['callback_errors'].append('failure'),
            'wrong sampler PID':lambda p,m:next(r for r in m['processes'] if r['label']=='sample').update(pid=1),
            'wrong sampler returncode':lambda p,m:next(r for r in m['processes'] if r['label']=='sample').update(returncode=0),
            'wrong retained digest':lambda p,m:next(r for r in m['processes'] if r['label']=='sample')['files']['stderr'].update(sha256='0'*64),
            'wrong retained count':lambda p,m:next(r for r in m['processes'] if r['label']=='sample')['files']['stderr'].update(bytes=1),
            'wrong exit observation':lambda p,m:next(r for r in m['processes'] if r['label']=='sample')['exit_observation'].update(forced_cleanup=False),
            'cached unowned session':lambda p,m:p.children['sample'].update(owned_session=False)}
        for name,change in owner_changes.items():
            p=copy.deepcopy(owner);m=copy.deepcopy(base);change(p,m)
            refuses('explicit finalized forced guard '+name,lambda:f.bind_finalized(forced,p,m,owner_io=gate))
        path=directory/'sample.stderr';raw=path.read_bytes();path.write_bytes(b'X'+raw[1:])
        refuses('forced retained-byte tamper after close',lambda:f.bind_finalized(forced,owner,base,owner_io=gate),reason='retained bytes')
        path=root/'empty';path.write_bytes(b'')
        normal=n.files.NegativeReportFile(path,64);refuses('death report still rejects empty',normal.after_negative_sampler);normal.close()
        report=n.files.ForcedReportFile(path,64);report.after_negative_sampler();record('forced forensic report accepts empty bytes',report.read_negative_after_fixture(),b'')
        report.verify_negative_after_finalization();record('empty forensic report hash',report.negative_evidence()['report']['sha256'],f.sha(b''));report.close()
        absent=n.files.ForcedReportFile(root/'absent',64);record('forced absent report explicit',absent.after_negative_sampler(),'absent-after-sampler')
        absent.verify_negative_after_finalization();absent.path.write_bytes(b'late');refuses('late forced report refuses absence',absent.verify_negative_after_finalization)
        link=root/'link';link.symlink_to(path);report=n.files.ForcedReportFile(link,64);refuses('forced report rejects symlink',report.after_negative_sampler);report.close()
        binding=json.loads((BASE/'forced-sampler-contract-binding.json').read_text())
        names=['forced-sampler-contract-binding.json',*binding['files'],binding['approved_review'],binding['approved_invocation']]
        for damaged in names:
            folder=root/('binding-'+str(len(results)));folder.mkdir()
            for name in names:shutil.copyfile(BASE/name,folder/name)
            p=folder/damaged;p.write_bytes(p.read_bytes()+b' ')
            refuses('forced binding rejects changed '+damaged,lambda:f.verify_binding(folder))
        indirect=root/'indirect';indirect.symlink_to(root,target_is_directory=True)
        with patch.object(n.owner,'OwnedPump',side_effect=AssertionError('owner created for indirect output')) as probe:
            refuses('indirect output refuses before owner',lambda:n.forced_fixture_control({},indirect/'new'),reason='indirect forced-control output parent')
            record('indirect output creates no owner',probe.call_count,0)
    all_results=a.results+results
    print(json.dumps(dict(kind='forced_sampler_data_and_source_inverse_controls',count=len(all_results),controls=all_results,
        isolated_metadata_tests_stub_canonical_owner_check=True,full_body_owner_checks_stubbed=False,native_execution=False,
        native_controls_qualified=False,release_accepted=False),indent=2))


if __name__=='__main__':main()
