"""I model refused teardown at the original pre-spawn 300-second boundary."""
from contextlib import nullcontext
import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

BASE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('teardown_deadline_controller',BASE/'product_controller.py')
d=importlib.util.module_from_spec(spec);spec.loader.exec_module(d)


def run_case(offset):
    now=[300*d.NS+offset];start=0
    class Owner:
        def __init__(self):
            self.children={d.LABEL:dict(spawn_start_ns=start,spawn_returned_ns=100*d.NS,exit_notice=None,cleanup_decided=False)}
            self.terminal=False;self._owner_closed=False;self.ticks=0;self.cleanup_moments=[]
        def done(self,label):return self.terminal
        def failure_drain(self):return nullcontext()
        def tick(self,timeout):self.ticks+=1;now[0]=500*d.NS+1
        def cleanup_owned(self,label,reason,deadline):self.cleanup_moments.append(now[0]);self.terminal=True
        def close(self,**kwargs):
            self._owner_closed=True;return dict(kind='modeled_finalization',controller_owner={})
    owner=Owner()
    with patch.object(d.capture,'now_ns',lambda:now[0]),patch.object(d,'cleanup_clock',lambda:now[0]):
        d.finish_owned(owner,owner.children[d.LABEL],dict(manifest_path='/not-written.json',forensic_path='/not-written-forensic.json'))
    expected=1 if offset<0 else 0
    if owner.ticks!=expected:raise RuntimeError(('I extended the original command budget by spawn latency.',offset,owner.ticks,expected))
    if not owner.cleanup_moments:raise RuntimeError('I skipped refused ownership cleanup.')
    return dict(name='original300second cleanup boundary offset '+str(offset),passed=True)


if __name__=='__main__':
    rows=[run_case(offset) for offset in (0,1,-1)]
    print(json.dumps(dict(kind='refused_teardown_deadline_data_controls',count=len(rows),controls=rows,
                         native_execution=False,release_accepted=False),indent=2))
