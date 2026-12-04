"""I bind my unchanged Stage2 data reader to the current four retained packets."""
import ast,hashlib,json,os,subprocess,sys
from pathlib import Path
def argument(name):
    assert sys.argv.count('--'+name)==1
    return sys.argv[sys.argv.index('--'+name)+1]
options={'--archive','--metadata','--job','--repo','--out','--head','--run','--role','--stage2-product','--platform','--provider-run','--provider-job','--provider-archive'}
assert len(sys.argv)==1+2*len(options) and set(sys.argv[1::2])==options, 'I require each exact full option once.'
assert all(not value.startswith('--') for value in sys.argv[2::2])
repo=Path(argument('repo')).resolve()
assert not os.path.lexists(argument('out')), 'I refuse an existing Stage2 report.'
assert argument('head')=='ab51da055c437ef059caf240b34d09029a7ac925'
assert argument('run')=='47317495322'
assert argument('stage2-product')=='9d7ce352cabbc374fae0e3d7bfbe5f21908f66c3'
platform,role=argument('platform'),argument('role')
identities={('linux','raw'):(144988150280,15832640003,144958147395),('linux','native'):(144988150253,15830453724,144958147395),('darwin','raw'):(144988149938,15832380419,144958147517),('darwin','native'):(144988150256,15830319330,144958147517)}
job,artifact,provider=identities[platform,role]
assert json.loads(Path(argument('job')).read_text())['id']==job
assert json.loads(Path(argument('metadata')).read_text())['id']==artifact
assert argument('provider-run')=='47308684183' and argument('provider-job')==str(provider)
provider_sizes={'linux':(129371099,'f2d02d5bfd9332e51ef46d75ea229717d5468952489586c0b1340641549aa6ba'),'darwin':(73993603,'f2b8ca59e9a943d4f28d46808cb66af62fd2fce5ddd9ea76560ebcfd804cdca3')}
size,digest=provider_sizes[platform]
provider_archive=Path(argument('provider-archive'))
assert provider_archive.stat().st_size==size
with provider_archive.open('rb') as stream:assert hashlib.file_digest(stream,'sha256').hexdigest()==digest
PINS = {'revision': '95e13b7962f7daf619a637ac060d21f222baa65c', 'path': 'docs/evidence/selfhosted-compound-audit-1322-20261203/read-candidate.py', 'sha256': 'e1944814efc12da8b027724178073220f5eeb2951ac5ea85af83c0cffd7bca7b', 'helper': 'docs/evidence/compound-list-portable-1322-20261202/readback.py', 'helper_sha256': '4e34250f5ec9a9383241b430e38b1e081c08e691bcad0723c190726d43c7f9d0'}
source=subprocess.check_output(['git','show',PINS['revision']+':'+PINS['path']],cwd=repo)
assert hashlib.sha256(source).hexdigest()==PINS['sha256']
assert hashlib.sha256((repo/PINS['helper']).read_bytes()).hexdigest()==PINS['helper_sha256']
local=Path(__file__).with_name('frozen-stage2-reader.py')
assert local.read_bytes()==source
tree=ast.parse(source)
assertions=[ast.dump(node) for node in ast.walk(tree) if isinstance(node,ast.Assert)]
class ExclusivePublication(ast.NodeTransformer):
    count=0
    def visit_Call(self,node):
        call=node.func
        if (isinstance(call,ast.Attribute) and call.attr=='write_text' and
            isinstance(call.value,ast.Attribute) and call.value.attr=='out' and
            isinstance(call.value.value,ast.Name) and call.value.value.id=='args'):
            self.count+=1
            assert len(node.args)==1 and not node.keywords
            return ast.copy_location(ast.Call(func=ast.Name(id='_publish_stage2_exclusive',ctx=ast.Load()),args=[call.value,*node.args],keywords=[]),node)
        return self.generic_visit(node)
transform=ExclusivePublication();tree=transform.visit(tree)
assert transform.count==1
assert assertions==[ast.dump(node) for node in ast.walk(tree) if isinstance(node,ast.Assert)]
def publish_exclusive(path,text):
    with path.open('x',encoding='utf-8') as stream:return stream.write(text)
exec(compile(ast.fix_missing_locations(tree),str(local),'exec'),{'__name__':'__main__','__file__':str(local),'_publish_stage2_exclusive':publish_exclusive})
