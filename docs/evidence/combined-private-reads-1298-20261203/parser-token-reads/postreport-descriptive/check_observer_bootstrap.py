"""I check bootstrap source/data and mocked fatal boundaries, without native work."""
import ast
import __future__
import copy
import errno
import hashlib
import importlib.util
import json
import marshal
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
from unittest.mock import patch

BASE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('bootstrap_under_test',BASE/'observer_bootstrap.py')
h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)
results=[]


def check(name,value):
    if not value:raise RuntimeError('I fail my bootstrap control: '+name)
    results.append(dict(name=name,passed=True))


def refuses(name,action,reason=None,kind=None):
    expected=h.BootstrapRefusal if kind is None else kind
    try:action()
    except BaseException as error:
        check(name+' exact refusal type',type(error) in (expected if type(expected) is tuple else (expected,)))
        if reason is not None:check(name+' intended cause',reason in str(error))
        return error
    raise RuntimeError('I lose my bootstrap negative: '+name)


def throw(error):raise error


class Fixture:
    def __init__(self,parent,entry=b'answer="reviewed"\n',extra=None,code=None):
        self.root=parent/'bundle';self.root.mkdir(mode=0o700);self.manifest=parent/'manifest.json'
        self.bodies={name:b'proof' for name in h.PROOF_INPUTS};self.bodies[h.ENTRY]=entry
        self.bodies.update(extra or {})
        for name,raw in self.bodies.items():(self.root/name).write_bytes(raw)
        self.document=dict(schema=1,entry=h.ENTRY,python_files=sorted(code or [h.ENTRY]),
            files={name:dict(bytes=len(raw),sha256=h.sha(raw)) for name,raw in sorted(self.bodies.items())})
        self.write()
    def write(self,raw=None):
        raw=(json.dumps(self.document,sort_keys=True)+'\n').encode() if raw is None else raw
        self.manifest.write_bytes(raw);self.digest=h.sha(raw)
    def bundle(self):return h.VerifiedBundle(self.root,self.manifest,self.digest)
    def enter(self):
        with self.bundle():pass


def manifest_controls():
    mutations={
        'schema bool':lambda d:d.update(schema=True),
        'foreign entry':lambda d:d.update(entry='other.py'),
        'unknown top field':lambda d:d.update(unknown=1),
        'missing proof':lambda d:d['files'].pop(next(iter(h.PROOF_INPUTS))),
        'bool byte count':lambda d:d['files'][h.ENTRY].update(bytes=True),
        'negative byte count':lambda d:d['files'][h.ENTRY].update(bytes=-1),
        'oversize byte count':lambda d:d['files'][h.ENTRY].update(bytes=h.MAX_FILE+1),
        'invalid digest':lambda d:d['files'][h.ENTRY].update(sha256='g'*64),
        'changed digest':lambda d:d['files'][h.ENTRY].update(sha256='0'*64),
        'changed count':lambda d:d['files'][h.ENTRY].update(bytes=d['files'][h.ENTRY]['bytes']+1),
        'unknown file field':lambda d:d['files'][h.ENTRY].update(mode=0o600),
        'nonlocal filename':lambda d:d['files'].update({'../outside':dict(bytes=0,sha256=h.sha(b''))}),
        'missing code role':lambda d:d.update(python_files=[]),
        'duplicate code role':lambda d:d.update(python_files=[h.ENTRY,h.ENTRY]),
        'nonstring code role':lambda d:d.update(python_files=[True]),
        'undeclared code role':lambda d:d.update(python_files=['absent.py',h.ENTRY]),
        'non-Python code role':lambda d:d.update(python_files=sorted([h.ENTRY,next(iter(h.PROOF_INPUTS))]))}
    for name,mutate in mutations.items():
        with tempfile.TemporaryDirectory() as directory:
            fixture=Fixture(Path(directory));mutate(fixture.document);fixture.write();refuses(name,fixture.enter)
            check(name+' installs no hook',importlib.util.spec_from_file_location is h.ORIGINAL_SPEC and h._ACTIVE is None)
    for name,body in [('duplicate JSON',b'{"schema":1,"schema":1}'),('invalid JSON',b'{'),('nonfinite JSON',b'{"schema":NaN}')]:
        with tempfile.TemporaryDirectory() as directory:
            fixture=Fixture(Path(directory));fixture.write(body);refuses(name,fixture.enter)
    for name,constant,value in [('file count','MAX_FILES',2),('manifest bytes','MAX_MANIFEST',8),('total bytes','MAX_TOTAL',1)]:
        with tempfile.TemporaryDirectory() as directory:
            fixture=Fixture(Path(directory))
            with patch.object(h,constant,value):refuses(name,fixture.enter)
    with tempfile.TemporaryDirectory() as directory:
        fixture=Fixture(Path(directory));fixture.digest='0'*64
        refuses('external digest',fixture.enter,'externally pinned')
        fixture.digest=True;refuses('external digest bool',fixture.enter,'external manifest digest')


def file_controls():
    for fault in ('symlink','directory','fifo','hardlink','missing','writable','owner','manifest-owner','unstable','source-size'):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);fixture=Fixture(root);target=fixture.root/h.ENTRY
            if fault in ('symlink','directory','fifo','missing'):target.unlink()
            if fault=='symlink':
                (root/'outside').write_bytes(fixture.bodies[h.ENTRY]);target.symlink_to(root/'outside')
            if fault=='directory':target.mkdir()
            if fault=='fifo':os.mkfifo(target)
            if fault=='hardlink':os.link(target,root/'alias')
            if fault=='writable':target.chmod(0o666)
            if fault=='source-size':
                with target.open('wb') as stream:stream.truncate(h.MAX_FILE+1)
            original_stat=h.os.fstat;original_read=h.os.read;changed=[];uid_faults=[]
            uid_target=(fixture.manifest if fault=='manifest-owner' else target).lstat() if fault in ('owner','manifest-owner') else None
            def status(fd):
                value=original_stat(fd)
                if uid_target is not None and (value.st_dev,value.st_ino)==(uid_target.st_dev,uid_target.st_ino):
                    uid_faults.append((value.st_dev,value.st_ino))
                    fields={name:getattr(value,name) for name in ('st_dev','st_ino','st_mode','st_nlink','st_uid','st_gid','st_size','st_mtime_ns','st_ctime_ns')}
                    fields['st_uid']+=1;return SimpleNamespace(**fields)
                return value
            def read(fd,size):
                raw=original_read(fd,size)
                if fault=='unstable' and raw==fixture.bodies[h.ENTRY] and not changed:
                    changed.append(True);target.write_bytes(b'changed')
                return raw
            bundle=fixture.bundle();opened=[];closed=[];original_open=h.os.open;original_close=h.os.close
            def open_file(*args,**kwargs):
                fd=original_open(*args,**kwargs);opened.append(fd);return fd
            def close_file(fd):closed.append(fd);return original_close(fd)
            def enter():
                with bundle:pass
            reason={'directory':'nonregular or linked','fifo':'nonregular or linked','hardlink':'nonregular or linked',
                'writable':'foreign or writable','owner':'foreign or writable','manifest-owner':'foreign or writable','unstable':'changed bootstrap input during read','source-size':'oversized bootstrap input'}
            with patch.object(h.os,'fstat',status),patch.object(h.os,'read',read),patch.object(h.os,'open',open_file),patch.object(h.os,'close',close_file):
                error=refuses('input file '+fault,enter,reason.get(fault),kind=OSError if fault=='symlink' else FileNotFoundError if fault=='missing' else h.BootstrapRefusal)
            if fault in ('symlink','missing'):check('exact file open errno '+fault,error.errno==(errno.ELOOP if fault=='symlink' else errno.ENOENT))
            if uid_target is not None:check('UID fault isolates exact file '+fault,uid_faults==[(uid_target.st_dev,uid_target.st_ino)])
            check('all opened descriptors close on failure '+fault,sorted(opened)==sorted(closed) and bundle._root_fd is None)
            check('file failure closes root and restores hook '+fault,h._ACTIVE is None and importlib.util.spec_from_file_location is h.ORIGINAL_SPEC)
    for fault in ('root-symlink','root-mode','manifest-link','manifest-symlink','manifest-in-source','noncanonical'):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);fixture=Fixture(root);bundle=fixture.bundle()
            if fault=='root-symlink':
                (root/'alias').symlink_to(fixture.root,target_is_directory=True);bundle.root_argument=root/'alias'
            if fault=='root-mode':fixture.root.chmod(0o777)
            if fault=='manifest-link':os.link(fixture.manifest,root/'manifest-alias')
            if fault=='manifest-symlink':
                (root/'manifest-alias').symlink_to(fixture.manifest);bundle.manifest_argument=root/'manifest-alias'
            if fault=='manifest-in-source':
                path=fixture.root/'index.json';path.write_bytes(fixture.manifest.read_bytes());bundle.manifest_argument=path
            if fault=='noncanonical':bundle.root_argument=fixture.root/'..'/'bundle'
            def enter():
                with bundle:pass
            refuses(fault,enter);check(fault+' closes failed context',bundle._root_fd is None)


def import_controls():
    with tempfile.TemporaryDirectory() as directory:
        root=Path(directory);fixture=Fixture(root,entry=b'answer="reviewed"\ncomparison=(1 != 2)\n',extra={'helper.py':b'class Refusal(Exception):pass\n','data.py':b'answer="never"\n'},code=[h.ENTRY,'helper.py'])
        cached=fixture.root/'__pycache__';cached.mkdir()
        pyc=Path(importlib.util.cache_from_source(str(fixture.root/h.ENTRY)))
        code=compile('answer="cached-evil"',str(fixture.root/h.ENTRY),'exec');stamp=int((fixture.root/h.ENTRY).stat().st_mtime)&0xffffffff
        pyc.write_bytes(importlib.util.MAGIC_NUMBER+struct.pack('<III',0,stamp,len(fixture.bodies[h.ENTRY]))+marshal.dumps(code));before=pyc.read_bytes()
        bundle=fixture.bundle()
        with bundle:
            (fixture.root/'undeclared.txt').write_bytes(b'allowed extra entry')
            first=bundle.load('first_entry');second=bundle.load('second_entry')
            check('verified loader ignores valid hostile pyc',first.answer==second.answer=='reviewed' and pyc.read_bytes()==before)
            check('fresh modules preserve private identity',first is not second)
            check('real declared __file__',Path(first.__file__).resolve()==fixture.root/h.ENTRY and Path(first.__file__).parent==bundle.root)
            check('verified loader type',type(first.__loader__) is h.VerifiedLoader)
            check('no module aliases inserted',not {'first_entry','second_entry'}&sys.modules.keys())
            check('immutable retained-byte accessor',bundle.verified_bytes(h.ENTRY) is bundle.verified_bytes(h.ENTRY) and type(bundle.verified_bytes(h.ENTRY)) is bytes)
            refuses('undeclared accessor',lambda:bundle.verified_bytes('undeclared.txt'),'undeclared retained')
            for name,action in [('data-role code',lambda:bundle.load('data_code','data.py')),
                ('outside code',lambda:importlib.util.spec_from_file_location('outside',root/'foreign.py')),
                ('main alias',lambda:bundle.load('__main__')),
                ('custom loader',lambda:importlib.util.spec_from_file_location('custom',fixture.root/h.ENTRY,loader=object())),
                ('package loader',lambda:importlib.util.spec_from_file_location('pkg',fixture.root/h.ENTRY,submodule_search_locations=[])),
                ('context reentry',bundle.__enter__)]:refuses(name,action)
            original_code=h.VerifiedLoader.exec_module.__code__
            future_code=original_code.replace(co_flags=original_code.co_flags|__future__.barry_as_FLUFL.compiler_flag)
            # I model a future flag in the loader frame without changing any input file.
            h.VerifiedLoader.exec_module.__code__=future_code
            try:value=bundle.load('future_flag_entry')
            finally:h.VerifiedLoader.exec_module.__code__=original_code
            check('loader frame future flags do not leak',value.answer=='reviewed')
            a=bundle.load('helper_first','helper.py');b=bundle.load('helper_second','helper.py')
            check('private exception classes are not coalesced',a.Refusal is not b.Refusal)
            with patch.object(h,'MAX_MODULES',len(bundle._modules)):
                refuses('module instance bound',lambda:bundle.load('too_many'),'too many')
        check('normal exit restores hook and closes FD',importlib.util.spec_from_file_location is h.ORIGINAL_SPEC and bundle._root_fd is None)
        refuses('closed bundle load',lambda:bundle.load('closed'),'inactive')
    for fault in ('missing-dependency','cycle'):
        with tempfile.TemporaryDirectory() as directory:
            entry=b'import importlib.util\nfrom pathlib import Path\ns=importlib.util.spec_from_file_location("nested",Path(__file__).with_name("helper.py"))\nm=importlib.util.module_from_spec(s)\ns.loader.exec_module(m)\n'
            extra={} if fault=='missing-dependency' else {'helper.py':entry.replace(b'helper.py',b'native_controller.py')}
            fixture=Fixture(Path(directory),entry,extra=extra,code=[h.ENTRY] if not extra else [h.ENTRY,'helper.py'])
            with fixture.bundle() as bundle:
                refuses('nested '+fault,lambda:bundle.load('nested_root'))
                check('failed recursive frames release active markers',not bundle._executing)
    with tempfile.TemporaryDirectory() as directory:
        fixture=Fixture(Path(directory),b'from pathlib import Path\ndef observer_paths():return [Path(__file__).with_name("outside.txt")]\n')
        with fixture.bundle() as bundle:refuses('actual observer inventory must be preverified',bundle.controller,'outside my preverified')


def mutation_controls():
    for fault in ('input','replace-input','manifest','replace-manifest','root','hook'):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);fixture=Fixture(root);bundle=fixture.bundle();original=fixture.bodies[h.ENTRY]
            try:
                with bundle:
                    if fault=='input':
                        (fixture.root/h.ENTRY).write_bytes(b'answer="unreviewed"\n')
                        check('verified accessor stays a snapshot',bundle.verified_bytes(h.ENTRY)==original)
                        refuses('changed disk cannot change executed bytes',lambda:bundle.load('retained_entry'),'changed bootstrap input custody')
                        check('retained source executed before post-import refusal',bundle._modules[-1]['module'].answer=='reviewed')
                    elif fault=='replace-input':
                        target=fixture.root/h.ENTRY;raw=target.read_bytes();target.unlink();target.write_bytes(raw)
                    elif fault=='manifest':fixture.manifest.write_bytes(fixture.manifest.read_bytes()+b' ')
                    elif fault=='replace-manifest':
                        raw=fixture.manifest.read_bytes();fixture.manifest.unlink();fixture.manifest.write_bytes(raw)
                    elif fault=='root':
                        fixture.root.rename(root/'moved');fixture.root.mkdir()
                    else:importlib.util.spec_from_file_location=lambda *a,**k:None
                    refuses('postchange custody '+fault,bundle.verify_disk,kind=(h.BootstrapRefusal,FileNotFoundError))
            except h.BootstrapRefusal:pass
            check('mutation context restores exact original hook '+fault,importlib.util.spec_from_file_location is h.ORIGINAL_SPEC and bundle._root_fd is None)
    with tempfile.TemporaryDirectory() as directory:
        fixture=Fixture(Path(directory));bundle=fixture.bundle();primary=ValueError('I retain this exact primary.')
        try:
            with bundle:
                importlib.util.spec_from_file_location=lambda *a,**k:None
                raise primary
        except ValueError as error:
            check('context cleanup preserves exact primary',error is primary and error.bootstrap_cleanup_secondary=='BootstrapRefusal')
        check('cleanup failure still restores hook',importlib.util.spec_from_file_location is h.ORIGINAL_SPEC)
    with tempfile.TemporaryDirectory() as directory:
        fixture=Fixture(Path(directory));bundle=fixture.bundle();hit=[];ready=threading.Event();finish=threading.Event()
        with bundle:
            def worker():
                ready.set()
                try:bundle.load('wrong_thread')
                except BaseException as error:hit.append(error)
                finish.wait(2)
            thread=threading.Thread(target=worker);thread.start();ready.wait(2)
            try:refuses('main refuses concurrent worker',lambda:bundle.load('with_worker'),'sole Python main thread')
            finally:finish.set();thread.join(2)
            check('worker refuses before code',len(hit)==1 and type(hit[0]) is h.BootstrapRefusal and not bundle._modules)


def syntax_controls():
    bodies=[b'from importlib.util import spec_from_file_location\n',b'import importlib.machinery\n',b'import ctypes\n',
        b'from . import local\n',b'import foreign_product\n',b'copy=compile\n',b'exec("x=1")\n',b'eval("1")\n',
        b'__import__("os")\n',b'import os\nx=os.SourceFileLoader\n',b'import os\nx=os.__import__\n']
    for index,body in enumerate(bodies):refuses('unreviewed direct syntax '+str(index),lambda: h.scan_python('test.py',body))
    check('re.compile is a permitted module attribute',h.scan_python('test.py',b'import re\np=re.compile("x")\n')==[])
    for name in ('native_controller.py','provider_binding.py'):
        raw=(BASE/name).read_bytes();sites=h.scan_python(name,raw)
        check('known pinned syntax '+name,len(sites)==(2 if name=='native_controller.py' else 4))
        refuses('moved pinned node '+name,lambda:h.scan_python(name,b'\n'+raw),'unreviewed direct')
        refuses('extra pinned node '+name,lambda:h.scan_python(name,raw+b'\nexec("x=1")\n'),'unreviewed direct')
    with tempfile.TemporaryDirectory() as directory:
        fixture=Fixture(Path(directory),extra={'helper.py':b'answer=1\n'},code=[h.ENTRY,'helper.py'])
        fixture.document['files']['helper.py']['sha256']='0'*64;fixture.write();bundle=fixture.bundle()
        refuses('all files verify before first import',lambda:bundle.__enter__(),'changed declared')
        check('bad later file executes no entry module',bundle._modules==[])


def graph_controls():
    class Fatal(BaseException):pass
    fatal=Fatal();ordinary=ValueError('ordinary');cause=RuntimeError('cause');cause.__cause__=fatal
    context=RuntimeError('context');context.__context__=fatal
    group=BaseExceptionGroup('group',[ordinary,ExceptionGroup('nested',[ValueError('nested')]),fatal])
    for name,error in [('direct',fatal),('cause',cause),('context',context),('group',group)]:
        check('actual fatal graph '+name,h.fatal_match(error,(Fatal,)) is fatal)
    shared=ValueError('shared');dag=RuntimeError('dag');dag.__cause__=dag.__context__=shared
    check('shared DAG is not a cycle',h.fatal_match(dag,(Fatal,)) is None)
    cycle=ValueError('cycle');cycle.__context__=cycle
    refuses('real active-path exception cycle',lambda:h.fatal_match(cycle,(Fatal,)),'cyclic')
    with patch.object(h,'MAX_ERRORS',1):refuses('exception node bound',lambda:h.fatal_match(dag,(Fatal,)),'oversized')
    repeated=ExceptionGroup('duplicate edges',[ordinary]*(h.MAX_ERROR_EDGES+1))
    refuses('duplicate group edges bound before copying',lambda:h.fatal_match(repeated,(Fatal,)),'too many fatal exception graph edges')


def real_graph_and_fatal_controls():
    audit=json.loads((BASE/'bootstrap-entry-before-import-audit.json').read_bytes())
    with tempfile.TemporaryDirectory() as directory:
        manifest=Path(directory)/'actual-manifest.json'
        document=dict(schema=1,entry=h.ENTRY,python_files=sorted(audit['aliases']),
            files={name:dict(bytes=len((BASE/name).read_bytes()),sha256=h.sha((BASE/name).read_bytes())) for name in audit['files']})
        raw=(json.dumps(document,sort_keys=True)+'\n').encode();manifest.write_bytes(raw)
        bundle=h.VerifiedBundle(BASE,manifest,h.sha(raw))
        with patch.object(subprocess,'Popen',side_effect=AssertionError('I forbid a real launch during import.')) as launch:
            with bundle:
                core=bundle.controller()
                check('actual module instance count stays40',len(bundle._modules)==40)
                check('actual code file count stays25',len({row['file'] for row in bundle._modules})==25)
                check('all six separately admitted syntax nodes seen',len(bundle.ast_sites)==6)
                check('actual import launches no process',launch.call_count==0)
                check('actual private identity classes stay distinct',core.product.identity.Refusal is not core.product.reports.identity.Refusal)
                refusal=core.product.identity.Refusal('I retain the private identity refusal.')
                value=h.call_owned_stage(bundle,lambda:core.expected_refusal(lambda:throw(refusal),'private identity'))
                check('actual private expected-refusal path',value['expected_refusal'] is True)
                foreign=core.product.reports.identity.Refusal('I retain a foreign private refusal.')
                error=refuses('foreign private refusal stays exact',lambda:h.call_owned_stage(bundle,lambda:core.expected_refusal(lambda:throw(foreign),'private')),kind=type(foreign))
                check('ordinary foreign private error is unchanged',error is foreign)
                second=bundle.load('second_verified_owner','controller_owner.py')
                check('separate owner instances stay distinct',second.UnclosedOwnership is not core.owner.UnclosedOwnership)
                owner=SimpleNamespace(final_manifest={'retained':'owner'});primary=ValueError('I retain my exact primary.')
                fatal=core.ForcedSamplerUnresolved(owner,primary)
                events=[]
                def exit_observed(code):
                    events.append((code,bundle._entered,bundle._root_fd,bundle._fatal,
                        bundle._fatal_record['matched'],bundle._fatal_record['error']))
                with patch.object(h.os,'_exit',side_effect=exit_observed):
                    error=refuses('real verified fatal subtype cannot return',lambda:h.call_owned_stage(bundle,lambda:throw(fatal)),kind=h.FatalBoundaryFailure)
                    check('mocked fatal retains exact original',error.primary is fatal and error.record['matched'] is fatal)
                    check('mocked exit swallowed no harness error',error.exit_error is None)
                    check('one immediate hard exit',len(events)==1 and events[0][0]==70)
                    observed=events[0]
                    check('exit occurs while context and root FD live',observed[1] is True and observed[2] is not None)
                    check('exit latch already set',observed[3] is True)
                    check('exit holds exact owner and primary',observed[4] is fatal and observed[4].owner is owner and observed[5] is fatal)
                    refuses('fatal latch blocks load',lambda:bundle.load('later'),kind=h.FatalBoundaryFailure)
                    refuses('fatal latch blocks controller',bundle.controller,kind=h.FatalBoundaryFailure)
                    ran=[];refuses('fatal latch blocks another stage',lambda:h.call_owned_stage(bundle,lambda:ran.append(True)),kind=h.FatalBoundaryFailure)
                    check('latched stage never executes action',ran==[])
                    check('latched stage makes no second exit call',len(events)==1)
                # I deliberately leave the latched context through its preserved BaseException.
                raise error


def fatal_case_controls():
    owner_source=b'class UnclosedOwnership(BaseException):\n def __init__(self,owner,primary):self.owner=owner;self.primary=primary\n'
    cases=('direct','cause','context','group','second-owner','subclass','impostor','cycle','bound','classification','exit-raises')
    for case in cases:
        with tempfile.TemporaryDirectory() as directory:
            fixture=Fixture(Path(directory),extra={'controller_owner.py':owner_source},code=[h.ENTRY,'controller_owner.py'])
            bundle=fixture.bundle();events=[];ran=[];captured=[]
            try:
                with bundle:
                    first=bundle.load('first_owner','controller_owner.py');second=bundle.load('other_owner','controller_owner.py')
                    owner=SimpleNamespace(final_manifest={});primary=ValueError('I retain the owned primary.')
                    cls=second.UnclosedOwnership if case=='second-owner' else first.UnclosedOwnership
                    if case=='subclass':cls=type('DerivedFatal',(cls,),{})
                    fatal=cls(owner,primary);error=fatal
                    if case=='cause':error=RuntimeError('wrapped');error.__cause__=fatal
                    if case=='context':error=RuntimeError('wrapped');error.__context__=fatal
                    if case=='group':error=BaseExceptionGroup('wrapped',[ValueError('ordinary'),BaseExceptionGroup('nested',[fatal])])
                    if case=='impostor':error=type('UnclosedOwnership',(BaseException,),{})()
                    if case=='cycle':error=ValueError('cycle');error.__context__=error
                    if case in ('bound','classification'):error=RuntimeError('top');error.__cause__=ValueError('nested')
                    classification=OSError('I model failed fatal classification.')
                    def exit_observed(code):
                        events.append((code,bundle._entered,bundle._root_fd,bundle._fatal))
                        if case=='exit-raises':raise OSError('I model an impossible exit failure.')
                    with patch.object(h.os,'_exit',side_effect=exit_observed):
                        if case=='impostor':
                            caught=refuses('same-name impostor is ordinary',lambda:h.call_owned_stage(bundle,lambda:throw(error)),kind=type(error))
                            check('impostor exact original re-raised',caught is error and events==[] and not bundle._fatal)
                            continue
                        with patch.object(h,'MAX_ERRORS',1 if case=='bound' else h.MAX_ERRORS):
                            if case=='classification':
                                with patch.object(bundle,'fatal_types',side_effect=classification):
                                    caught=refuses('classification failure hard exits',lambda:h.call_owned_stage(bundle,lambda:throw(error)),kind=h.FatalBoundaryFailure)
                            else:caught=refuses('fatal graph exits '+case,lambda:h.call_owned_stage(bundle,lambda:throw(error)),kind=h.FatalBoundaryFailure)
                        captured.append(caught)
                        check('exact top fatal retained '+case,caught.primary is error)
                        check('one hard exit per initial fatal '+case,len(events)==1 and events[0][0]==70)
                        check('fatal exit precedes context cleanup '+case,events[0][1] is True and events[0][2] is not None)
                        check('fatal latch is set before exit '+case,events[0][3] is True)
                        if case!='exit-raises':check('no swallowed harness error '+case,caught.exit_error is None)
                        if case in ('cycle','bound','classification'):
                            check('classification error retained '+case,bundle._fatal_record['classification'] is not None)
                            if case=='classification':check('exact classification object retained',bundle._fatal_record['classification'] is classification)
                        else:check('nested ownership error retained '+case,caught.record['matched'] is fatal and caught.record['matched'].owner is owner)
                        if case=='exit-raises':check('impossible exit error retained',type(caught.exit_error) is OSError)
                        refuses('permanent fatal load latch '+case,lambda:bundle.load('never'),kind=h.FatalBoundaryFailure)
                        refuses('permanent fatal stage latch '+case,lambda:h.call_owned_stage(bundle,lambda:ran.append(True)),kind=h.FatalBoundaryFailure)
                        check('no later stage runs '+case,ran==[])
                        check('no redundant exit on latched stage '+case,len(events)==1)
                    raise caught
            except h.FatalBoundaryFailure as caught:
                check('latched failure survives context exit '+case,captured and caught is captured[0])
            check('fatal model restores only after mocked exit '+case,importlib.util.spec_from_file_location is h.ORIGINAL_SPEC and bundle._root_fd is None)
    with tempfile.TemporaryDirectory() as directory:
        fixture=Fixture(Path(directory));bundle=fixture.bundle();ran=[]
        with bundle:
            result=h.call_owned_stage(bundle,lambda:42)
            check('ordinary successful stage returns unchanged',result==42)
            primary=KeyboardInterrupt('I model ordinary controller interruption.')
            error=refuses('nonowned BaseException abort is unchanged',lambda:h.call_owned_stage(bundle,lambda:throw(primary)),kind=KeyboardInterrupt)
            check('nonowned interruption exact identity',error is primary and not bundle._fatal)
            def changed():
                (fixture.root/h.ENTRY).write_bytes(b'answer=2\n');return 42
            refuses('post-action custody failure is ordinary abort',lambda:h.call_owned_stage(bundle,changed),'changed bootstrap input custody')
            check('normal-return close contract is not an owner registry',not bundle._fatal)
            # I model the fixed main's required abort by propagating an ordinary error.
            raise primary


def startup_controls():
    keys=('isolated','no_site','no_user_site','ignore_environment','dont_write_bytecode','optimize','inspect','interactive')
    actual={key:getattr(sys.flags,key) for key in keys}
    for key in keys:
        values=dict(actual);values[key]=0 if key not in ('optimize','inspect','interactive') else 1
        with patch.object(h.sys,'flags',SimpleNamespace(**values)):
            refuses('startup flag '+key,h.runtime,'startup')
    with patch.dict(sys.modules,{'site':SimpleNamespace()}):refuses('already imported site',h.runtime,'startup')
    with tempfile.TemporaryDirectory() as directory:
        fixture=Fixture(Path(directory));bundle=fixture.bundle();foreign=lambda *args,**kwargs:None
        with patch.object(importlib.util,'spec_from_file_location',foreign):
            refuses('preexisting foreign hook',bundle.__enter__,'foreign import hook')
            check('preexisting foreign hook remains untouched',importlib.util.spec_from_file_location is foreign)


def main():
    if sys.flags.optimize:
        refuses('actual optimized startup',h.runtime,'startup')
        bundle=h.VerifiedBundle('/nonexistent','/also-nonexistent','0'*64)
        refuses('optimized context stops before file reads',bundle.__enter__,'startup')
        check('optimized refusal opens no root descriptor',bundle._root_fd is None and bundle._modules==[])
        mode='optimized-admission-refusal-only'
    else:
        h.runtime();mode='real-isolated-startup-source-data-and-modeled-exit'
        with patch.object(h.os,'_exit',side_effect=AssertionError('I forbid actual hard exit in source/data controls.')):
            manifest_controls();file_controls();import_controls();mutation_controls();syntax_controls();graph_controls();startup_controls()
            try:real_graph_and_fatal_controls()
            except h.FatalBoundaryFailure as error:check('actual graph fatal control preserves original exception',type(error.primary).__name__=='ForcedSamplerUnresolved')
            try:fatal_case_controls()
            except KeyboardInterrupt as error:check('fixed-main abort model retains interruption',str(error)=='I model ordinary controller interruption.')
    print(json.dumps(dict(kind='verified_observer_bootstrap_source_data_controls',mode=mode,count=len(results),controls=results,
        actual_python_version=sys.version.split()[0],actual_startup_flags={key:getattr(sys.flags,key) for key in ('isolated','no_site','dont_write_bytecode','optimize')},
        existing_native_runtime_unchanged=True,actual_controller_import_only=True,all_owner_instances_and_process_exit_modeled=True,
        no_actual_os_exit=True,native_execution=False,whole_main_approved=False,release_accepted=False),indent=2))


if __name__=='__main__':main()
