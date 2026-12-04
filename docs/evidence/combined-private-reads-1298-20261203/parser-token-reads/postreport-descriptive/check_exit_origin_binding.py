"""I corrupt binding copies to check refusal; I grant no execution approval."""
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile

BASE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('exit_binding_replay',BASE/'verify-exit-origin-binding.py')
v=importlib.util.module_from_spec(spec);spec.loader.exec_module(v)
results=[]


def check(name,fn,error=None):
    try:fn()
    except RuntimeError as exc:
        if error is None or error not in str(exc):raise
    else:
        if error is not None:raise RuntimeError('I expected a binding refusal: '+name)
    results.append(dict(name=name,passed=True))


def main():
    check('actual approved projection replays',v.verify)
    names=['design.md','sample-identity-design-binding.json','sample-identity-amendment.md',
           'exit-origin-amendment.md','exit-origin-design-projection.json','exit-origin-design-binding.proposed.json',
           'design-with-exit-origin.proposed.md','design-with-exit-origin.md','exit-origin-design-binding.json',
           'current-postreport-exit-amendment-schema-fixed-1298-review.json',
           'current-postreport-exit-amendment-schema-fixed-1298-invocation.json']
    cases=[('exit-origin-amendment.md','append','exit amendment drift'),
           ('design-with-exit-origin.proposed.md','append','unreviewed projected design difference'),
           ('design-with-exit-origin.md','append','bound projection differing'),
           ('exit-origin-design-binding.json','bool-int','changed or unreviewed final binding'),
           ('exit-origin-design-binding.json','claim','changed or unreviewed final binding'),
           ('current-postreport-exit-amendment-schema-fixed-1298-review.json','verdict','without actual approval'),
           ('current-postreport-exit-amendment-schema-fixed-1298-invocation.json','changed','failed or changed-source review'),
           ('exit-origin-design-binding.json','duplicate','duplicate binding JSON keys')]
    with tempfile.TemporaryDirectory(prefix='exit-binding-data-') as temporary:
        for index,(name,mutation,message) in enumerate(cases):
            root=Path(temporary)/str(index);root.mkdir()
            for filename in names:shutil.copyfile(BASE/filename,root/filename)
            path=root/name
            if mutation=='append':path.write_bytes(path.read_bytes()+b'\n')
            elif mutation=='duplicate':path.write_text('{"kind":0,"kind":0}')
            else:
                data=json.loads(path.read_bytes())
                if mutation=='bool-int':data['applied_exact_reviewed_projection']=1
                if mutation=='claim':data['original_gate_passed']=True
                if mutation=='verdict':data['structured_output']['verdict']='changes_requested'
                if mutation=='changed':data['sources_unchanged']=False
                path.write_text(json.dumps(data))
            check(name+':'+mutation,lambda:v.verify(root),message)
    print(json.dumps(dict(kind='exit_origin_binding_controls',passed=len(results),
                          native_execution=False,controls=results),indent=2))


if __name__=='__main__':main()
