"""I test old/current/mutant authored source; I execute no capture-artifact code."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import types
from unittest.mock import patch

BASE=Path(__file__).resolve().parent
OLD='1850d20ec75c22ab9a98ee5f4a87f8da58f8deeea480c44320c4cb7fdd460b4a'


def load(name,raw):
    module=types.ModuleType(name);module.__file__=str(BASE/'reader_tree.py')
    exec(compile(raw,module.__file__,'exec',dont_inherit=True,optimize=0),module.__dict__)
    return module


def probe(module,when):
    with tempfile.TemporaryDirectory(prefix='reader-reentry-') as directory:
        root=Path(directory).resolve();(root/'file').write_bytes(b'abc');after=[];fired=[];caught=False
        with module.Tree(str(root)) as tree:
            def fire():
                if not fired:
                    fired.append(True)
                    try:tree.close()
                    except module.TreeRefusal:pass
                    else:raise RuntimeError('I accept a reentrant close.')
            def note(name):
                if tree._failed:after.append(name)
            def uid():
                if when=='uid':fire()
                return os.geteuid()
            originals={name:getattr(os,name) for name in ('open','stat','fstat','read','scandir')}
            class Entry:
                def __init__(self,entry):self.entry=entry;self.name=entry.name
                def stat(self,**kwargs):note('entry.stat');return self.entry.stat(**kwargs)
            class Scanner:
                def __init__(self,stream):self.stream=stream
                def __iter__(self):return self
                def __next__(self):
                    note('readdir');entry=next(self.stream)
                    if when=='iterator-next':fire()
                    return Entry(entry)
                def close(self):self.stream.close()
            def wrapped(name):
                def call(*args,**kwargs):
                    note(name);value=originals[name](*args,**kwargs)
                    if name=='scandir':
                        if when=='iterator-create':fire()
                        return Scanner(value)
                    return value
                return call
            with patch.object(module,'_uid',uid):
                with patch.object(os,'open',wrapped('open')),patch.object(os,'stat',wrapped('stat')),patch.object(os,'fstat',wrapped('fstat')),patch.object(os,'read',wrapped('read')),patch.object(os,'scandir',wrapped('scandir')):
                    try:tree.index()
                    except module.TreeRefusal:caught=True
            if not caught or fired!=[True] or tree._root_fd is None:raise RuntimeError('I lose my reentry precondition.')
        return after


if __name__=='__main__':
    old=(BASE/'reader-before-io-guard.reader_tree.py.txt').read_bytes();current=(BASE/'reader_tree.py').read_bytes()
    if hashlib.sha256(old).hexdigest()!=OLD:raise RuntimeError('I refuse changed red source.')
    controls=[]
    with patch.object(subprocess,'Popen',side_effect=AssertionError('I forbid process/native launches.')):
        for when in ('uid','iterator-create','iterator-next'):
            before=probe(load('reader_before_io_guard',old),when);after=probe(load('reader_after_io_guard',current),when)
            if not before or after:raise RuntimeError('I lose old-red/new-green file query behavior: '+when)
            controls.append(dict(when=when,old_queries_after_latch=before,new_queries_after_latch=after,passed=True))
        text=current.decode()
        mutations=[('iterator-create','            while True:\n                _need(not self._failed)\n                try:entry=next(stream)',
            '            while True:\n                try:entry=next(stream)'),
            ('iterator-next','                _need(not self._failed)\n                status=entry.stat(', '                status=entry.stat(')]
        for when,needle,replacement in mutations:
            if text.count(needle)!=1:raise RuntimeError('I lose my explicit query-guard mutation anchor.')
            exposed=probe(load('deliberate_reader_guard_mutant',text.replace(needle,replacement,1).encode()),when)
            if not exposed:raise RuntimeError('I fail to detect a removed directory-query guard.')
            controls.append(dict(when='removed-guard:'+when,queries_after_latch=exposed,passed=True))
    print(json.dumps(dict(kind='reader_reentry_source_regression',count=len(controls),controls=controls,
        old_source_sha256=OLD,current_source_sha256=hashlib.sha256(current).hexdigest(),
        old_source_violates_contract=True,new_source_preserves_contract=True,removed_guards_are_detected=True,
        native_execution=False,independent_full_reader_checked=False,release_accepted=False),indent=2))
