"""I add report/metadata refusals and my complete death-source inverse."""
import ast
import copy
import importlib.util
import json
import hashlib
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

BASE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('control_report_body_models',BASE/'check_native_forced_control.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
n=a.n;f=n.forced_sampler
results=[]


def check(name,value):
    if not value:raise RuntimeError('I lost '+name)
    results.append(dict(name=name,passed=True))


def refuses(name,action,*,error=(ValueError,RuntimeError,OSError),reason=None):
    try:action()
    except error as caught:
        if reason is not None and reason not in str(caught):raise
    else:raise RuntimeError('I lost refusal '+name)
    results.append(dict(name=name,passed=True))


def source_inverse():
    raw=(BASE/'death-sampler.before-forced.py.txt').read_bytes();before=raw.decode();current=(BASE/'death_sampler.py').read_text()
    check('death baseline exact SHA256',hashlib.sha256(raw).hexdigest()=='84aee8ae91e8621d3782053f38399697ce9d009e942efd9df0606bb71fa04806')
    check('death baseline exact Git blob identity',hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()=='e8d8b0f5a350e74ef3080a12ad0e5cf17ce195bc')
    node=next(node for node in ast.parse(before).body if isinstance(node,ast.FunctionDef) and node.name=='bind_finalized')
    body=''.join(before.splitlines(keepends=True)[node.lineno-1:node.end_lineno])
    block=body[body.index("    for name,pipe in record['pipes'].items():"):body.index('    return dict(finalized_sampler_metadata_checked')]
    replacements=[("_stream_spec=importlib.util.spec_from_file_location('negative_sampler_stream_custody',BASE/'sampler_custody.py')\n",''),
        ('stream_custody=importlib.util.module_from_spec(_stream_spec);_stream_spec.loader.exec_module(stream_custody)\n',''),
        ('    stream_custody.bind_streams(record,row,directory,require=require,status=status,sha=sha)\n',block)]
    restored=current
    for index,(old,new) in enumerate(replacements):
        check('death inverse exact replacement anchor '+str(index),restored.count(old)==1)
        restored=restored.replace(old,new,1)
    check('complete death source inverse preserves all prior bytes',restored==before)


def reports(root):
    for kind in ('oversized','hardlinked','directory','fifo'):
        path=root/kind
        if kind=='directory':path.mkdir()
        elif kind=='fifo':os.mkfifo(path)
        else:path.write_bytes(b'123456789' if kind=='oversized' else b'x')
        if kind=='hardlinked':os.link(path,root/'other-link')
        report=n.files.ForcedReportFile(path,8)
        try:refuses('forced report refuses '+kind,report.after_negative_sampler,reason='invalid forced report file')
        finally:report.close()
    path=root/'raced';path.write_bytes(b'initial');report=n.files.ForcedReportFile(path,64);original=n.files.os.open;called=[]
    def raced(target,flags,*args,**kwargs):
        if Path(target)==path and not called:
            called.append(True);path.unlink()
        return original(target,flags,*args,**kwargs)
    try:
        with patch.object(n.files.os,'open',raced):refuses('present-to-ENOENT is a refusal, not absence',report.after_negative_sampler,error=FileNotFoundError)
        check('raced report retains unclassified state',called==[True] and report.negative_state is None and report.descriptor is None)
    finally:report.close()


def metadata(root):
    row,forced,life,manifest=a.run_case();directory=root/'capture';directory.mkdir();baseline=copy.deepcopy(manifest)
    sample=next(r for r in baseline['processes'] if r['label']=='sample')
    for channel,pipe in forced['pipes'].items():
        path=directory/('sample.'+channel);path.write_bytes(bytes.fromhex(pipe['raw_hex']));sample['files'][channel]['path']=str(path)
    gate=SimpleNamespace(check_owner_manifest=lambda *args,**kwargs:None)
    def owner(document):return SimpleNamespace(_owner_closed=True,_pending_signal=None,
        final_manifest_storage=dict(published=True,error=None,temporary_cleanup_error=None),children={'sample':copy.deepcopy(row)},
        directory=directory,exit_evidence=lambda ignored:copy.deepcopy(next(r for r in document['processes'] if r['label']=='sample')['exit_observation']))
    check('isolated metadata baseline binds real status bytes',f.bind_finalized(forced,owner(baseline),baseline,owner_io=gate)['retained_sampler_bytes_checked'])
    changes={
        'duplicate sampler':lambda m:m['processes'].append(copy.deepcopy(next(r for r in m['processes'] if r['label']=='sample'))),
        'missing query':lambda m:m['processes'].pop(0),
        'wrong label':lambda m:next(r for r in m['processes'] if r['label']!='sample').update(label='other'),
        'non-sampler callback':lambda m:next(r for r in m['processes'] if r['label']!='sample')['callback_errors'].append('I retain a modeled callback failure.'),
        'sampler exit refusal':lambda m:next(r for r in m['processes'] if r['label']=='sample')['exit_observation']['exit_refusals'].append(dict(message='I retain refusal.',monotonic_ns=1))}
    for name,change in changes.items():
        bad=copy.deepcopy(baseline);change(bad)
        refuses('explicit metadata refuses '+name,lambda:f.bind_finalized(forced,owner(bad),bad,owner_io=gate),error=f.status.StatusRefusal)
    # I deliberately change trusted record values to isolate type from equality.
    for field,key,value in [('pid','sampler_pid',True),('returncode','returncode',False),('terminal_ns','sampler_reap_observation_ns',True)]:
        bad=copy.deepcopy(baseline);record=copy.deepcopy(forced);record[key]=int(value)
        next(r for r in bad['processes'] if r['label']=='sample')[field]=value
        refuses('explicit metadata refuses bool-as-int '+field,lambda:f.bind_finalized(record,owner(bad),bad,owner_io=gate),
            error=f.status.StatusRefusal,reason='changed finalized forced sampler '+field)


def main():
    source_inverse()
    with tempfile.TemporaryDirectory(prefix='control-report-data-') as temp:
        root=Path(temp).resolve();reports(root);metadata(root)
    controls=[*a.results,*results]
    print(json.dumps(dict(kind='control_report_metadata_and_death_inverse',count=len(controls),controls=controls,
        real_pipe_owner_IO_for_supporting_body=True,all_native_processes_queries_signals_queues_modeled=True,
        isolated_metadata_stubs_owner_check_and_changes_trusted_record_values=True,
        native_execution=False,native_controls_qualified=False,release_accepted=False),indent=2))


if __name__=='__main__':main()
