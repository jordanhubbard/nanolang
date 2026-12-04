"""I qualify negative sampler/lifecycle/report data and the exact launch inverse."""
import ast
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import tempfile
from unittest.mock import patch

BASE=Path(__file__).resolve().parent
_spec=importlib.util.spec_from_file_location('alarm_data_body_models',BASE/'check_native_alarm_control.py')
a=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(a)
n=a.n;d=n.death_sampler;checks=n.io.protocol.checks
results=[]


def record(name,actual,expected):
    if actual!=expected:raise RuntimeError((name,actual,expected))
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
    baseline=(BASE/'product-controller.before-alarm-launch.py.txt').read_text();current=(BASE/'product_controller.py').read_text()
    old=function(baseline,'collect_sample');new=function(current,'collect_sample');helper=function(current,'start_sample')
    prefix=old[old.index('    argv=status.argv_for'):old.index('    try:\n')]
    record('shared launch inlines to exact original bytes',helper[helper.index('    argv=status.argv_for'):helper.index('    return row,start,deadline')],prefix)
    call=new[new.index('    row,start,deadline='):new.index('    try:\n')]
    record('exact whole-collector inverse projection',new.replace(call,prefix),old)
    record('strict collector tail remains byte identical',new[new.index('    try:\n'):],old[old.index('    try:\n'):])
    invocation=json.loads((BASE/'current-postreport-alarm-control-design-fixed-1298-invocation.json').read_text())
    pinned=next(v for p,v in invocation['source_before_sha256'].items() if p.endswith('/sample_status.py'))
    record('entire strict status source remains byte identical',hashlib.sha256((BASE/'sample_status.py').read_bytes()).hexdigest(),pinned)
    for before,after in [('fixture-checks.before-alarm.py.txt','fixture_checks.py'),('observer-file.before-alarm.py.txt','observer_file.py')]:
        record('original live behavior source prefix unchanged '+after,(BASE/after).read_bytes().startswith((BASE/before).read_bytes()),True)
    record('actual design contract binding verifies',d.verify_binding()['native_execution_approved'],False)
    row,start,life,manifest=a.run_case()
    strict=d.status.record_from_row
    cases={
        'bool returncode':lambda r:r.update(returncode=True),
        'signal returncode':lambda r:r.update(returncode=-14),
        'missing returncode':lambda r:r.pop('returncode'),
        'missing finalizer policy':lambda r:r.update(reap_after_finalizers=False),
        'setup error':lambda r:r.update(setup_error='failure'),
        'I/O error':lambda r:r['io_errors'].append({'error':'failure'}),
        'callback error':lambda r:r['callback_errors'].append({'error':'failure'}),
        'exit refusal':lambda r:r['exit_refusals'].append({'error':'failure'}),
        'forced action':lambda r:r['forced_actions'].append({'action':'kill'}),
        'cleanup decision':lambda r:r.update(cleanup_decided=True),
        'forced cleanup':lambda r:r.update(forced_cleanup=True),
        'late terminal':lambda r:r.update(terminal_ns=start+d.status.SAMPLE_NS+1),
        'missing terminal':lambda r:r.update(terminal_ns=None),
        'reap before spawn return':lambda r:r.update(terminal_ns=r['spawn_returned_ns']),
        'missing EOF':lambda r:r['channels']['stderr'].update(end=None),
        'missing finalizer':lambda r:r['channels']['stderr'].update(eof_processing_complete_ns=None),
        'reap before finalizer':lambda r:r['channels']['stderr'].update(eof_processing_complete_ns=r['terminal_ns']+1),
        'overflow':lambda r:r['channels']['stderr'].update(limit_exceeded=True),
        'invalid retention':lambda r:r['channels']['stderr'].update(retention_valid=False),
        'wrong cap':lambda r:r['channels']['stderr'].update(retention_limit=8193),
        'truncation':lambda r:r['channels']['stderr'].update(total_bytes=999),
        'wrong stream schema':lambda r:r['channels'].update(extra={}),
        'wrong argv':lambda r:r['argv'].__setitem__(2,'2'),
        'invalid label':lambda r:r.update(label='unsafe_label')}
    for name,change in cases.items():
        bad=copy.deepcopy(row);change(bad)
        with patch.object(d.status,'record_from_row',side_effect=AssertionError('strict validation reached malformed capture')) as probe:
            refuses('raw refusal before strict attempt: '+name,lambda:d.record_from_row(bad,sample_start_ns=start),d.status.StatusRefusal)
            record('no strict attempt on malformed raw row: '+name,probe.call_count,0)
    with patch.object(d.status,'record_from_row',side_effect=RuntimeError('unexpected strict implementation failure')):
        refuses('unexpected strict error propagates',lambda:d.record_from_row(row,sample_start_ns=start),RuntimeError,'unexpected strict implementation failure')
    record('nonzero natural exit retains strict refusal only after sound capture',d.record_from_row(row,sample_start_ns=start)['strict_attempt']['accepted'],False)
    record('actual alarm lifecycle baseline',checks.bind_alarm_lifecycle(**life)['generation_and_order_bound'],True)
    mutations={
        'changed mid generation':('mid_packet.child.usage.start_absolute',7),
        'changed zombie generation':('zombie_packet.child.first_bsd.start_seconds',7),
        'changed absent parent generation':('absent_packet.parent.usage.start_absolute',7),
        'wrong kind':('ready.kind','live'),
        'nonfatal kind':('ready.nonfatal_fixture',True),
        'wrong arm':('arm.command','h'),
        'wrong signal':('reap.wait_status',9),
        'reused helper':('absent_context.helper_pid',life['pre_context']['helper_pid']),
        'changed path':('mid_context.executable','/wrong'),
        'early zombie query':('zombie_context.outer_start_ns',life['sample_end_ns']-1),
        'late zombie query':('zombie_context.outer_end_ns',life['sample_end_ns']+n.product.phase.POST_NS+1),
        'late mid query':('sampler_spawn_returned_ns',life['mid_context']['outer_end_ns']-n.product.phase.REACTION_NS-1),
        'absent before reap':('absent_context.outer_start_ns',life['reap']['before_ns']-1),
        'finish before absent':('finish_request_ns',life['absent_context']['outer_start_ns']-1),
        'wrong finish':('finished.wait_status',0)}
    for name,(path,value) in mutations.items():
        bad=copy.deepcopy(life);target=bad;keys=path.split('.')
        for key in keys[:-1]:target=target[key]
        target[keys[-1]]=value
        refuses('alarm lifecycle refuses '+name,lambda:checks.bind_alarm_lifecycle(**bad),checks.identity.Refusal)
    with tempfile.TemporaryDirectory(prefix='alarm-data-') as tmp:
        root=Path(tmp).resolve()
        capture=root/'capture';capture.mkdir()
        negative=d.record_from_row(row,sample_start_ns=start)
        base_manifest=copy.deepcopy(manifest)
        sample=next(value for value in base_manifest['processes'] if value['label']=='sample')
        for name,pipe in negative['pipes'].items():
            path=capture/('sample.'+name);path.write_bytes(bytes.fromhex(pipe['raw_hex']))
            sample['files'][name]['path']=str(path)
        record('negative finalized sampler metadata binds',d.bind_finalized(negative,base_manifest,capture)['retained_sampler_bytes_checked'],True)
        changes={
            'stdout digest':lambda r:r['files']['stdout'].update(sha256='0'*64),
            'stderr digest':lambda r:r['files']['stderr'].update(sha256='0'*64),
            'stdout byte count':lambda r:r['files']['stdout'].update(bytes=1),
            'stderr byte count':lambda r:r['files']['stderr'].update(bytes=1),
            'PID':lambda r:r.update(pid=r['pid']+1),
            'bool PID':lambda r:r.update(pid=True),
            'returncode':lambda r:r.update(returncode=0),
            'argv':lambda r:r['argv'].__setitem__(1,'1'),
            'path':lambda r:r['files']['stderr'].update(path=str(root/'foreign')),
            'finalizer stamp':lambda r:r['channels']['stderr'].update(eof_processing_complete_ns=1),
            'incomplete capture':lambda r:r.update(capture_complete=False),
            'duplicate row':lambda r:None}
        for name,change in changes.items():
            bad=copy.deepcopy(base_manifest);target=next(value for value in bad['processes'] if value['label']=='sample');change(target)
            if name=='duplicate row':bad['processes'].append(copy.deepcopy(target))
            refuses('negative finalized sampler refuses '+name,lambda:d.bind_finalized(negative,bad,capture),d.status.StatusRefusal)
        path=capture/'sample.stderr';raw=path.read_bytes();path.write_bytes(b'X'+raw[1:])
        refuses('retained-byte change after finalization refuses',lambda:d.bind_finalized(negative,base_manifest,capture),d.status.StatusRefusal,'retained bytes')
        report=n.files.NegativeReportFile(root/'absent',64);report.require_absent()
        record('explicit negative report absence',report.after_negative_sampler(),'absent-after-sampler')
        report.read_negative_after_fixture();report.verify_negative_after_finalization()
        record('absence rechecked after finalization',report.negative_evidence()['absence_rechecked_after_finalization'],True)
        report.path.write_bytes(b'late')
        refuses('late-created report refuses absent mode',report.verify_negative_after_finalization,n.files.FileRefusal)
        path=root/'present';path.write_bytes(b'negative report')
        report=n.files.NegativeReportFile(path,64);record('explicit negative report presence',report.after_negative_sampler(),'present')
        report.read_negative_after_fixture();report.verify_negative_after_finalization()
        path.rename(root/'original');path.write_bytes(b'negative report')
        refuses('replaced report refuses after finalization',report.verify_negative_after_finalization,n.files.FileRefusal);report.close()
        for kind in ('empty','symlink','hardlink','directory','oversize'):
            path=root/kind
            if kind=='empty':path.write_bytes(b'')
            if kind=='symlink':path.symlink_to(root/'present')
            if kind=='hardlink':os.link(root/'present',path)
            if kind=='directory':path.mkdir()
            if kind=='oversize':path.write_bytes(b'x'*65)
            report=n.files.NegativeReportFile(path,64)
            refuses('invalid negative report refuses '+kind,report.after_negative_sampler);report.close()
        binding=json.loads((BASE/'alarm-control-contract-binding.json').read_text())
        names=['alarm-control-contract-binding.json',*binding['files'],binding['approved_review'],binding['approved_invocation']]
        for damaged in names:
            folder=root/('binding-'+str(len(results)));folder.mkdir()
            for name in names:shutil.copyfile(BASE/name,folder/name)
            (folder/damaged).write_bytes((folder/damaged).read_bytes()+b' ')
            refuses('alarm binding refuses changed '+damaged,lambda:d.verify_binding(folder))
    all_results=a.results+results
    print(json.dumps(dict(kind='alarm_negative_data_and_launch_inverse_controls',count=len(all_results),controls=all_results,
        body_support_checks=len(a.results),native_execution=False,native_controls_qualified=False,release_accepted=False),indent=2))


if __name__=='__main__':main()
