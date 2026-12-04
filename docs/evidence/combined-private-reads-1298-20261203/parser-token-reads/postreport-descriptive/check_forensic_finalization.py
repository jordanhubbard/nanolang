"""I check failed-finalization custody with modeled ownership and real pipe/files."""
import importlib.util
import json
from pathlib import Path
from contextlib import contextmanager

BASE=Path(__file__).resolve().parent

def load(name,file):
    spec=importlib.util.spec_from_file_location(name,BASE/file)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

owner=load('forensic_finalization_owner','controller_owner.py')
w=load('forensic_finalization_models','check_watched_pump.py')
results=[]


def check(name,fn,error=False):
    try:fn()
    except (ValueError,RuntimeError,OSError):
        if not error:raise
    else:
        if error:raise RuntimeError('I missed refusal: '+name)
    results.append(dict(name=name,passed=True))


def equal(a,b):
    if a!=b:raise RuntimeError((a,b))


@contextmanager
def model():
    with w.model(pump_type=owner.OwnedPump) as m:
        yield m
        # The outer harness uses terminal_ns to decide whether to clean up.
        # My forensic case deliberately lacks it. After all assertions, I let
        # it forget ONLY independently cached-reaped, closed-output test owners.
        # I synthesize no clock and change no retained manifest/file.
        if m.pump._owner_closed:
            for row in m.pump.children.values():
                equal(row['process'] is None or row['process'].returncode is not None,True)
                equal(all(stream.closed for stream in row['outputs'].values()),True)
            m.pump.children={}


def main():
    old=w.p;w.p=owner.io.capture
    try:
        with model() as m:
            path=Path(m.root)/'missing-stamp.json';row=m.pump.spawn('helper',['modeled'],cwd=m.root,env={})
            row['process'].finish();m.pump.tick(0)
            row['terminal_ns']=None  # I model a failed timestamp after the actual owned returning poll.
            manifest=m.pump.close_terminal_forensics('modeled missing reap clock',manifest_path=path);m.finalized=True
            check('missing reap timestamp never invented',lambda:equal(manifest['processes'][0]['terminal_ns'],None))
            check('cached reaping retained',lambda:equal(manifest['processes'][0]['returncode'],0))
            check('terminal forensics closes only as unproved',lambda:equal(
                (manifest['kind'],manifest['controller_owner']['finalization_complete'],manifest['terminal_capture_not_proved']),
                ('owned_process_capture_forensic_only',False,True)))
            check('forensic file is exact cached payload',lambda:equal(json.loads(path.read_bytes()),m.pump.final_manifest))
            check('source-host forensic storage published',lambda:equal(m.pump.final_manifest_storage['published'],True))
            check('forensic owner restored handlers',lambda:equal(manifest['controller_owner']['handler_restoration_errors'],[]))
            check('forensic data cannot satisfy final manifest custody',lambda:owner.io.check_owner_manifest(m.pump,manifest,require_published=True),True)
        with model() as m:
            row=m.pump.spawn('helper',['modeled'],cwd=m.root,env={})
            check('live cached process prevents forensic close',lambda:m.pump.close_terminal_forensics('live',manifest_path=Path(m.root)/'bad.json'),True)
            row['process'].finish();m.pump.tick(0)
            row['outputs']['stdout']=open(Path(m.root)/'unrelated','xb')
            check('open output prevents forensic close',lambda:m.pump.close_terminal_forensics('open',manifest_path=Path(m.root)/'bad.json'),True)
            row['outputs']['stdout'].close()
        with model() as m:
            row=m.pump.spawn('helper',['modeled'],cwd=m.root,env={});row['process'].finish();m.pump.tick(0)
            blocked=Path(m.root)/'already-exists.json';blocked.write_bytes(b'foreign manifest')
            check('normal final publication refuses overwrite',lambda:m.pump.close(allow_incomplete=True,manifest_path=blocked),True)
            check('failed publication still restores owner',lambda:equal(m.pump._owner_closed,True));m.finalized=True
            manifest=m.pump.publish_forensics('publication failed',manifest_path=Path(m.root)/'fallback.json')
            check('post-close forensic fallback is not successful finalization',lambda:equal(
                manifest['controller_owner']['finalization_complete'],False))
            check('forensic fallback preserves foreign destination',lambda:equal(blocked.read_bytes(),b'foreign manifest'))
            check('forensic fallback published after owner close',lambda:equal(m.pump.final_manifest_storage['published'],True))
        with model() as m:
            row=m.pump.spawn('helper',['modeled'],cwd=m.root,env={});row['process'].finish();m.pump.tick(0);row['terminal_ns']=None
            m.pump._receive(owner.signal.SIGINT,None)
            manifest=m.pump.close_terminal_forensics('interrupted missing clock',manifest_path=Path(m.root)/'interrupted.json');m.finalized=True
            check('forensic close retains deferred signal',lambda:equal(
                (manifest['controller_owner']['interrupted'],manifest['controller_owner']['first_signal']),(True,owner.signal.SIGINT)))
            check('forensic close is never accepted after signal',lambda:equal(manifest['acceptance'],False))
    finally:w.p=old
    print(json.dumps(dict(kind='failed_finalization_source_data_controls',count=len(results),controls=results,
        native_execution=False,release_accepted=False),indent=2))


if __name__=='__main__':main()
