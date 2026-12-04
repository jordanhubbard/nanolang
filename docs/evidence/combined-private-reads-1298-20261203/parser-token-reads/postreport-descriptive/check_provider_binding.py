"""I check frozen source/provider data with Git reads; I run no native product."""
import argparse
import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import zipfile

base=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('current_provider_binding',base/'provider_binding.py')
p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p)
results=[]


def equal(a,b):
    if a!=b:raise RuntimeError(repr(a)+' != '+repr(b))


def check(name,fn,error=None):
    try:fn()
    except p.ProviderRefusal as exc:
        if error is None or error not in str(exc):raise
    else:
        if error is not None:raise RuntimeError(name+': missing refusal')
    results.append(dict(name=name,passed=True))


def git_sources(root,names):
    lookup={}
    for item in subprocess.check_output(['git','ls-tree','-r','-z',p.PRODUCT],cwd=root).split(b'\0'):
        if not item:continue
        meta,path=item.split(b'\t');mode,kind,oid=meta.split()
        if kind==b'blob':lookup[path.decode()]=oid.decode()
    keys=sorted(names)
    request=''.join(lookup[name]+'\n' for name in keys).encode()
    raw=subprocess.run(['git','cat-file','--batch'],cwd=root,input=request,stdout=subprocess.PIPE,check=True).stdout
    cursor=0;rows={}
    for name in keys:
        end=raw.index(b'\n',cursor);oid,kind,size=raw[cursor:end].split();size=int(size)
        equal((oid.decode(),kind),(lookup[name],b'blob'))
        body=raw[end+1:end+1+size];equal(len(body),size);equal(raw[end+1+size:end+2+size],b'\n')
        equal(hashlib.sha1(b'blob '+str(size).encode()+b'\0'+body).hexdigest(),lookup[name])
        rows[name]=dict(git_blob=lookup[name],sha256=hashlib.sha256(body).hexdigest(),size=size)
        cursor=end+2+size
    equal(cursor,len(raw))
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path.cwd())
    parser.add_argument('--provider-directory',type=Path)
    parser.add_argument('--retained-readback-out',type=Path)
    args=parser.parse_args()
    controller=(args.root/'scripts/ci_current_emitter_cpu.py').read_bytes()
    guard=(args.root/'scripts/ci_selfhosted_compound_audit.py').read_bytes()
    if not __debug__:
        check('optimized provider admission refuses before loading',lambda:p.ProviderBinding(controller,guard),
              'optimized provider admission with disabled assertions')
        print(json.dumps(dict(kind='provider_binding_controls',passed=len(results),optimized_refusal=True,
                              native_execution=False,controls=results),indent=2));return
    binding=p.ProviderBinding(controller,guard)
    check('exact frozen guard source is retargeted to current product',lambda:equal(binding.guard.PRODUCT,p.PRODUCT))
    check('changed controller source refuses',lambda:p.ProviderBinding(controller+b'\n',guard),'changed frozen provider-controller')
    check('changed guard source refuses',lambda:p.ProviderBinding(controller,guard+b'\n'),'changed frozen provider-guard')
    check('non-byte controller source refuses',lambda:p.ProviderBinding(controller.decode(),guard),'changed frozen provider-controller')
    original=next(n for n in ast.parse(controller).body if isinstance(n,ast.FunctionDef) and n.name=='provider_bytes')
    check('admitted provider function AST is verbatim',lambda:equal(binding._function_ast_sha256,
        hashlib.sha256(ast.dump(original,include_attributes=False).encode()).hexdigest()))
    check('portable frozen function source fingerprint is exact',lambda:equal(binding._function_source_sha256,
        hashlib.sha256(ast.get_source_segment(controller.decode(),original).encode()).hexdigest()))
    check('old CPU execution imports and entry points are absent',lambda:equal(
        {'cpu','main','prepare','communicate_observed','result'} & set(binding._read.__globals__),set()))
    check('six current provider bindings are exact',lambda:equal(
        tuple(binding._read.__globals__[name] for name in ['PRODUCT','RUN','JOB','ARTIFACT','ZIP_BYTES','ZIP_SHA']),
        ('9d7ce352cabbc374fae0e3d7bfbe5f21908f66c3',47308684183,144958147517,15830416017,73993603,
         'f2b8ca59e9a943d4f28d46808cb66af62fd2fce5ddd9ea76560ebcfd804cdca3')))
    check('missing independent tree refuses before file access',lambda:binding.read('unread',{}, {},{},expected_source_tree=b''),
          'require an independent Git source tree')
    if args.provider_directory:
        if args.retained_readback_out is None:raise RuntimeError('I require an exclusive retained-data output.')
        folder=args.provider_directory
        archive=folder/(str(p.ARTIFACT)+'.zip')
        with archive.open('rb') as stream:equal(hashlib.file_digest(stream,'sha256').hexdigest(),p.ZIP_SHA)
        metadata=json.loads((folder/'darwin-bootstrap.artifact.json').read_bytes())
        job=json.loads((folder/'darwin-bootstrap.job.json').read_bytes())
        with zipfile.ZipFile(archive) as z:
            marker=next(n for n in z.namelist() if n.endswith('/bin/nanoc_bootstrap.json'))
            receipt=json.loads(z.read(marker))
        sources=git_sources(args.root,set(receipt['sources'])-{'modules/index.json'})
        tree=subprocess.check_output(['git','ls-tree','-r',p.PRODUCT],cwd=args.root)
        result=binding.read(archive,metadata,job,sources,expected_source_tree=tree)
        check('retained original provider verifies1394Git sources and generated index',lambda:equal(
            (len(sources),len(result['bootstrap']['sources']),hashlib.sha256(result['generated_index']).hexdigest()),
            (1394,1395,result['bootstrap']['sources']['modules/index.json'])))
        check('retained provider verifies six images and six hosts',lambda:equal((len(result['images']),len(result['hosts'])),(6,6)))
        check('provider-data result retains failed original outcome and no native acceptance',lambda:equal(
            (job['conclusion'],result['custody']['native_execution_not_checked'],result['custody']['descriptive_raw_report_valid'],
             result['custody']['original_gate_passed'],result['custody']['adopted'],result['custody']['release_accepted']),
            ('failure',True,False,False,False,False)))
        for label,field,value in [('artifact-id','id',1),('expired','expired',True),('archive-size','size_in_bytes',1),
                                  ('digest','digest','sha256:'+'0'*64)]:
            bad=copy.deepcopy(metadata);bad[field]=value
            check('changed '+label+' refuses',lambda bad=bad:binding.read(archive,bad,job,sources,expected_source_tree=tree),
                  'refuse the current original-provider packet: AssertionError')
        bad=copy.deepcopy(job);bad['conclusion']='success'
        check('success relabeling of failed provider refuses',lambda:binding.read(archive,metadata,bad,sources,expected_source_tree=tree),
              'refuse the current original-provider packet: AssertionError')
        bad=copy.deepcopy(sources);key='src/main.c';bad[key]['sha256']='0'*64
        check('changed expected Git source hash refuses',lambda:binding.read(archive,metadata,job,bad,expected_source_tree=tree),
              'refuse the current original-provider packet: AssertionError')
        check('changed independent Git tree refuses',lambda:binding.read(archive,metadata,job,sources,expected_source_tree=b'foreign tree'),
              'mismatched provider Git source tree')
        with tempfile.TemporaryDirectory(prefix='provider-data-refusal-') as scratch:
            short=Path(scratch)/'short.zip';short.write_bytes(b'not the provider')
            check('short provider bytes refuse',lambda:binding.read(short,metadata,job,sources,expected_source_tree=tree),
                  'refuse the current original-provider packet: AssertionError')
        with archive.open('rb') as stream:equal(hashlib.file_digest(stream,'sha256').hexdigest(),p.ZIP_SHA)
        summary=dict(result['custody'],provider_archive_unchanged_after_controls=True,
            Git_source_rows=len(sources),bootstrap_source_rows=len(receipt['sources']),
            generated_index_bytes=len(result['generated_index']),generated_index_sha256=hashlib.sha256(result['generated_index']).hexdigest(),
            images={name:dict(bytes=len(body),sha256=hashlib.sha256(body).hexdigest()) for name,body in result['images'].items()},
            hosts={name:dict(bytes=len(body),sha256=hashlib.sha256(body).hexdigest()) for name,body in result['hosts'].items()})
        with args.retained_readback_out.open('x') as stream:stream.write(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(dict(kind='provider_binding_controls',passed=len(results),
                          native_execution=False,controls=results),indent=2))


if __name__=='__main__':main()
