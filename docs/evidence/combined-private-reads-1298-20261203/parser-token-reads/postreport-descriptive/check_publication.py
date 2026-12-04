"""I exercise shared JSON publication with temporary data, not native children."""
import hashlib
import copy
import importlib.util
import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

BASE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('shared_publication_controls',BASE/'publication.py')
p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p)
results=[]


def equal(a,b):
    if a!=b:raise RuntimeError((a,b))


def check(name,fn,error=False):
    try:fn()
    except (ValueError,RuntimeError,OSError,TypeError):
        if not error:raise
    else:
        if error:raise RuntimeError('I missed refusal: '+name)
    results.append(dict(name=name,passed=True))


def main():
    with tempfile.TemporaryDirectory(prefix='publication-data-') as root:
        root=Path(root);path=root/'packet.json';storage={};value=dict(kind='source_data',acceptance=False)
        p.publish(value,path,storage)
        raw=path.read_bytes()
        check('clean publication reads exact caller outcome',lambda:p.readback(value,path,storage))
        check('different caller outcome refuses byte custody',lambda:p.readback(dict(kind='different'),path,storage),True)
        check('normal exact payload retained',lambda:equal(json.loads(raw),value))
        check('independent length and digest match file',lambda:equal((len(raw),hashlib.sha256(raw).hexdigest()),(storage['bytes'],storage['sha256'])))
        check('source-host published identity matches',lambda:equal((path.stat().st_dev,path.stat().st_ino),(storage['device'],storage['inode'])))
        check('published file is private one-link regular data',lambda:equal((path.stat().st_mode & 0o777,path.stat().st_nlink),(0o600,1)))
        check('publication refuses overwrite',lambda:p.publish(dict(changed=True),path,{}),True)
        check('refused overwrite preserves exact previous bytes',lambda:equal(path.read_bytes(),raw))
        target=root/'indirect.json';target.symlink_to(path)
        check('publication refuses existing symlink target',lambda:p.publish(value,target,{}),True)
        check('symlink refusal preserves foreign file',lambda:equal(path.read_bytes(),raw))
        check('invalid JSON value refuses before publication',lambda:p.publish(dict(bad=b'x'),root/'invalid.json',{}),True)
        for limit in (True,0,-1,len(raw)-1):
            check('invalid or exceeded byte bound '+str(limit),lambda limit=limit:p.publish(value,root/'bounded.json',{},limit=limit),True)
        check('inclusive publication byte limit',lambda:p.publish(value,root/'exact.json',{},limit=len(raw)))
        with patch.object(p.os,'fsync',side_effect=OSError('modeled fsync failure')):
            check('fsync failure refuses publication',lambda:p.publish(value,root/'fsync.json',{}),True)
        check('failed fsync leaves no destination',lambda:equal((root/'fsync.json').exists(),False))
        original=p.tempfile.NamedTemporaryFile
        class ShortWrite:
            def __init__(self,**kwargs):self.stream=original(**kwargs)
            def __enter__(self):self.stream.__enter__();return self
            def __exit__(self,*args):return self.stream.__exit__(*args)
            def __getattr__(self,name):return getattr(self.stream,name)
            def write(self,raw):return 0
        with patch.object(p.tempfile,'NamedTemporaryFile',ShortWrite):
            check('short write refuses before publication',lambda:p.publish(value,root/'short.json',{}),True)
        check('short write leaves no destination',lambda:equal((root/'short.json').exists(),False))
        check('temporary files cleaned after ordinary failures',lambda:equal(list(root.glob('.owned-capture-*')),[]))
        dirty=root/'dirty.json';dirty_storage={}
        with patch.object(p.Path,'unlink',side_effect=OSError('modeled post-link unlink failure')):
            check('real post-link unlink failure propagates',lambda:p.publish(value,dirty,dirty_storage),True)
        check('post-link failure retains durable original bytes',lambda:equal(dirty.read_bytes(),raw))
        check('post-link storage records two links and leftover temporary',lambda:equal(
            (dirty_storage['published'],dirty_storage['error'],dirty_storage['temporary_removed'],dirty_storage['nlink'],dirty.stat().st_nlink),
            (True,None,False,2,2)))
        check('leftover path is retained',lambda:equal(Path(dirty_storage['temporary_path']).is_file(),True))
        check('post-link failed result cannot pass publication readback',lambda:p.readback(value,dirty,dirty_storage),True)
        # Even after removing the leftover, the rejected caller outcome cannot
        # be confused with bytes written before that rejection.
        Path(dirty_storage['temporary_path']).unlink()
        adjusted=dict(dirty_storage,temporary_removed=True,nlink=1)
        adjusted.pop('temporary_cleanup_error')
        check('different returned refusal remains refused after leftover removal',lambda:p.readback(dict(kind='refused'),dirty,adjusted),True)
        check('same data with repaired storage is only byte custody',lambda:p.readback(value,dirty,adjusted))
        # Source-host identity and actual link count remain independent guards.
        os.link(dirty,root/'extra-link')
        check('actual multiply linked destination refuses',lambda:p.readback(value,dirty,adjusted),True)
        (root/'extra-link').unlink()
        replacement=root/'replacement.json';replacement.write_bytes(raw);replacement.replace(dirty)
        check('same-byte replacement inode refuses',lambda:p.readback(value,dirty,adjusted),True)

    print(json.dumps(dict(kind='shared_publication_source_data_controls',count=len(results),controls=results,
        native_execution=False,release_accepted=False),indent=2))


if __name__=='__main__':main()
