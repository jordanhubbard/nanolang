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
assert argument('head')=='e7aa2fef54f3bbf05ef42425ff07150dd19eb9ba'
assert argument('run')=='47277728055'
assert argument('stage2-product')=='6da08eace402a19ebac72a3ea5d5fe3260b1d6a4'
platform,role=argument('platform'),argument('role')
identities={('linux','raw'):(144855481102,15813834863,144832279869),('linux','native'):(144855481596,15814257053,144832279869),('darwin','raw'):(144855481503,15814440071,144832280349),('darwin','native'):(144855481489,15813949685,144832280349)}
job,artifact,provider=identities[platform,role]
assert json.loads(Path(argument('job')).read_text())['id']==job
assert json.loads(Path(argument('metadata')).read_text())['id']==artifact
assert argument('provider-run')=='47270684471' and argument('provider-job')==str(provider)
provider_sizes={'linux':(138114245,'0518b996dacb6d18a904e415cac59316d07d327e7fa24dd21ac633356f5efc61'),'darwin':(73698936,'c4f30c07fc3bc93658d0d14c5bb5441529e602137e8b9dc89cd07f620427fc09')}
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
