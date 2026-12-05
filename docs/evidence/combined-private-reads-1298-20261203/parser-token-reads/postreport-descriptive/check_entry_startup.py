"""I exercise entry startup refusals/help and descriptors, never a positive run."""
import contextlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

BASE=Path(__file__).resolve().parent
ENTRY=BASE/'observer_entry.py'
SECRET='STARTUP_PRIVATE_NEVER_PRINT'
rows=[]


def check(name,value):
    if not value:raise RuntimeError('I fail my entry startup control: '+name)
    rows.append(dict(name=name,passed=True))


def subprocess_cases():
    for label,flags,args,expected,stderr,closed in [
        ('no arguments',['-I','-S','-B'],[],2,b'I refuse my entry arguments.\n',()),
        ('private bad argument',['-I','-S','-B'],[SECRET],2,b'I refuse my entry arguments.\n',()),
        ('unsafe',[],[SECRET],70,b'',()),
        ('site',['-I','-B'],[SECRET],70,b'',()),
        ('bytecode',['-I','-S'],[SECRET],70,b'',()),
        ('optimized',['-I','-S','-B','-O'],[SECRET],70,b'',()),
        ('closed stdin',['-I','-S','-B'],[SECRET],70,b'',(0,)),
        ('closed stdout',['-I','-S','-B'],[SECRET],70,b'',(1,)),
        ('closed stderr',['-I','-S','-B'],[SECRET],70,b'',(2,)),
        ('static help',['-I','-S','-B'],['--help'],0,b'',()),
    ]:
        def close_descriptors():
            for fd in closed:os.close(fd)
        value=subprocess.run([sys.executable,*flags,str(ENTRY),*args],stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,stderr=subprocess.PIPE,preexec_fn=close_descriptors if closed else None,timeout=15)
        check(label+' code',value.returncode==expected)
        check(label+' literal stderr',value.stderr==stderr)
        check(label+' no private text/trace',SECRET.encode() not in value.stdout+value.stderr and b'Traceback' not in value.stderr)
        if label!='static help':check(label+' stdout empty',value.stdout==b'')
        else:check('static help contract',b'--manifest-sha256' in value.stdout and b'pending trusted outer exit' in value.stdout)
    with tempfile.TemporaryDirectory(prefix='entry-stderr-') as directory:
        path=Path(directory)/'custody';path.write_bytes(b'KEEP')
        with path.open('ab') as stream:
            value=subprocess.run([sys.executable,'-I','-S','-B',str(ENTRY),SECRET],stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,stderr=stream,timeout=15)
        check('regular stderr silent70',value.returncode==70 and value.stdout==b'' and path.read_bytes()==b'KEEP')


def builtins_and_writer():
    hook=sys.excepthook
    try:
        spec=importlib.util.spec_from_file_location('actual_entry_startup_model',ENTRY)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        source=ENTRY.read_bytes()
        cases=[('old version',sys,'version_info',(3,10)),('builtin missing',sys,'builtin_module_names',()),
            ('empty path',sys,'path',['']),('relative path',sys,'path',['relative']),
            ('raw thread',module._thread,'_count',lambda:1),
            ('frames',sys,'_current_frames',lambda:{-1:None})]
        for label,obj,name,value in cases:
            with patch.object(obj,name,value):
                caught=None
                try:exec(compile(source,str(ENTRY),'exec'),dict(__file__=str(ENTRY),__name__='startup_negative_model'))
                except SystemExit as error:caught=error
                check(label+' silent70 without context',caught is not None and caught.code==70 and caught.__context__ is None)
        captured=[]
        with patch.object(module.posix,'write',lambda fd,raw:(captured.append(raw[:1]),1)[1]):module._diagnostic(b'literal')
        check('actual writer short writes',b''.join(captured)==b'literal')
        def bad_write(*args):raise KeyboardInterrupt(SECRET)
        with patch.object(module.posix,'write',bad_write):module._diagnostic(b'literal')
        check('actual writer raising BaseException swallowed',True)
        for value in (0,-1,True,None,999):
            with patch.object(module.posix,'write',lambda *args:value):module._diagnostic(b'literal')
            check('actual writer invalid count '+repr(value),True)
        with tempfile.TemporaryDirectory(prefix='entry-fd-reuse-') as directory:
            path=Path(directory)/'custody';path.write_bytes(b'KEEP')
            saved=os.dup(2)
            try:
                os.close(2);opened=os.open(path,os.O_WRONLY|os.O_APPEND)
                check('model deliberately reuses closed2',opened==2)
                module._diagnostic(b'UNEXPECTED')
            finally:os.dup2(saved,2);os.close(saved)
            check('changed/reused stderr never written',path.read_bytes()==b'KEEP')
    finally:sys.excepthook=hook


if __name__=='__main__':
    subprocess_cases()
    if not sys.flags.optimize:builtins_and_writer()
    print(json.dumps(dict(kind='actual_entry_startup_controls',count=len(rows),controls=rows,
        positive_observer_run=False,native_execution=False,whole_main_approved=False,release_accepted=False),indent=2))
