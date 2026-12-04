"""I exercise report file custody with temporary data only; I run no child."""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

BASE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('observer_file_controls',BASE/'observer_file.py')
f=importlib.util.module_from_spec(spec);spec.loader.exec_module(f)
results=[]


def check(name,fn,error=False):
    try:fn()
    except (OSError,ValueError,RuntimeError):
        if not error:raise
    else:
        if error:raise RuntimeError('I missed refusal: '+name)
    results.append(dict(name=name,passed=True))


def equal(a,b):
    if a!=b:raise RuntimeError((a,b))


def main():
    with tempfile.TemporaryDirectory(prefix='observer-file-data-') as root:
        root=Path(root);path=root/'sample.txt';report=f.ReportFile(path,8192)
        check('missing report before spawn',report.require_absent)
        path.write_bytes(b'report bytes')
        check('stale report refuses before spawn',report.require_absent,True)
        report.open_after_sampler();check('retained descriptor reads exact bytes',lambda:equal(report.read(),b'report bytes'))
        report.verify_after_finalization();check('same finalized file verifies',lambda:equal(report.verified_after_finalization,True))
        report.close();check('descriptor closes idempotently',report.close)
        for case in ('symlink','hardlink','FIFO','directory','empty','oversize','missing'):
            target=root/case
            if case=='symlink':target.symlink_to(path)
            elif case=='hardlink':os.link(path,target)
            elif case=='FIFO':os.mkfifo(target)
            elif case=='directory':target.mkdir()
            elif case=='empty':target.touch()
            elif case=='oversize':target.write_bytes(b'x'*8193)
            r=f.ReportFile(target,8192)
            check(case+' refuses bounded nonblocking open',r.open_after_sampler,True)
            if case=='hardlink':target.unlink()
        for case in ('replace','modify','symlink-after-read','unlink-after-read','hardlink-after-read'):
            target=root/('guard-'+case);target.write_bytes(b'original report')
            r=f.ReportFile(target,8192);r.open_after_sampler();r.read()
            if case=='replace':
                target.unlink();target.write_bytes(b'original report')
            elif case=='modify':target.write_bytes(b'changed! report')
            elif case=='symlink-after-read':target.unlink();target.symlink_to(path)
            elif case=='unlink-after-read':target.unlink()
            elif case=='hardlink-after-read':os.link(target,root/'late-link')
            check(case+' refuses after owner finalization',r.verify_after_finalization,True);r.close()
        target=root/'mutated-descriptor';target.write_bytes(b'first')
        r=f.ReportFile(target,8192);r.open_after_sampler();target.write_bytes(b'second')
        check('held descriptor metadata refuses mutation before read',r.read,True);r.close()
        # A secondary close failure cannot replace the primary custody failure.
        fd,metadata=f.open_regular(path,8192);original=f.os.close
        primary=RuntimeError('original custody refusal')
        try:
            try:raise primary
            except RuntimeError:
                with patch.object(f.os,'close',side_effect=OSError('secondary close failure')):f.close_descriptor(fd)
                raise
        except RuntimeError as error:
            check('cleanup preserves primary exception identity',lambda:equal(error is primary,True))
            check('cleanup attaches secondary close evidence',lambda:equal('secondary close failure' in error.observer_descriptor_close_error,True))
        finally:original(fd)
        fd,_=f.open_regular(path,8192)
        try:
            with patch.object(f.os,'close',side_effect=OSError('standalone close failure')):
                check('close failure without primary propagates',lambda:f.close_descriptor(fd),True)
        finally:original(fd)
    print(json.dumps(dict(kind='observer_file_data_controls',count=len(results),controls=results,
        native_execution=False,artifact_readback_checked=False,release_accepted=False),indent=2))


if __name__=='__main__':main()
