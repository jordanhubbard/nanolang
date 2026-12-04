"""I exercise my exact three-commit shallow source admission and stop before native execution."""
from pathlib import Path
import subprocess,tempfile,os,json,hashlib
repo=Path('/home/jkh/.worktrees/nanolang/parser-token-read-1298-20261204');prefix='docs/evidence/combined-private-reads-1298-20261203/parser-token-reads/'
def git(root,*args,check=True):return subprocess.run(['git',*args],cwd=root,check=check,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
head=git(repo,'rev-parse','HEAD').stdout.decode().strip();parent=git(repo,'rev-parse','HEAD^^').stdout.decode().strip();objects=git(repo,'rev-parse','--path-format=absolute','--git-path','objects').stdout.decode().strip()
volume=Path('/home/jkh/.local/share/fleet-migration/puck-volume');assert os.statvfs(volume).f_favail>=500
root=Path(tempfile.mkdtemp(prefix='caller-shallow-data-',dir=volume/'nanolang/tmp'))
git(root,'init','-q');(root/'.git/objects/info/alternates').write_text(objects+'\n');git(root,'update-ref','HEAD',head);(root/'.git/shallow').write_text(parent+'\n')
paths=['src_nano/parser.nano','scripts/ci_combined_private_reads.py',prefix+'qualify-callers.py',prefix+'parser-query-inverse-dry-run.json',prefix+'parser-qualified-before-callers.nano.txt',prefix+'caller-implementation.diff.txt']
git(root,'sparse-checkout','init','--no-cone');(root/'.git/info/sparse-checkout').write_text('\n'.join('/'+s for s in paths)+'\n');git(root,'read-tree','-mu','HEAD')
assert git(root,'rev-list','--count','HEAD').stdout.strip()==b'3'
assert not git(root,'diff','--name-only','HEAD').stdout
missing=git(root,'show','0f6dd5c800aae08255eb2723ff558d79ebb0ed82:src_nano/parser.nano',check=False)
# Objects are shared read-only; an explicitly shallow walk must still exclude the old ancestor.
assert b'0f6dd5c800aae08255eb2723ff558d79ebb0ed82' not in git(root,'rev-list','HEAD').stdout
source=(root/(prefix+'qualify-callers.py')).read_bytes();ns={'__name__':'data_only_shallow_admission','__file__':str(root/(prefix+'qualify-callers.py'))};exec(compile(source,ns['__file__'],'exec'),ns)
# I restrict revision access too: alternates retain older objects even across a shallow walk.
from types import SimpleNamespace
visible=set(git(root,'rev-list','HEAD').stdout.decode().splitlines())
def checked_git(argv,**kwargs):
 assert argv[0]=='git'
 args=argv[1:]
 if args[0]=='rev-parse':revisions=args[1:]
 elif args[0]=='diff':revisions=[v for v in args[1:args.index('--') if '--' in args else len(args)] if not v.startswith('-')]
 elif args[0]=='show':revisions=[args[1].split(':',1)[0]]
 elif args[0]=='ls-tree':revisions=[args[1]]
 else:raise AssertionError(('I refuse an unexpected admission git operation.',args))
 for revision in revisions:
  resolved=git(root,'rev-parse','--verify',revision+'^{commit}').stdout.decode().strip()
  if resolved not in visible:raise RuntimeError('I refuse an ancestor outside my three-commit checkout: '+revision)
 return subprocess.check_output(argv,**kwargs)
ns['subprocess']=SimpleNamespace(check_output=checked_git)
try:checked_git(['git','show','0f6dd5c800aae08255eb2723ff558d79ebb0ed82:src_nano/parser.nano'],cwd=root)
except RuntimeError:pass
else:raise AssertionError('I require the old fourth ancestor to refuse.')
reached=[]
def stop_before_native(code,scope):
 assert code.co_filename==str(root/'scripts/ci_combined_private_reads.py')
 reached.append(True)
ns['exec']=stop_before_native
old=Path.cwd();os.chdir(root)
try:ns['main']()
finally:os.chdir(old)
assert reached==[True]
checks=[]
for label,b,a in [('wrong-before',b'x',(root/'src_nano/parser.nano').read_bytes()),('wrong-after',git(repo,'show',parent+':src_nano/parser.nano').stdout,b'x')]:
 try:ns['recover_parser'](b,a)
 except AssertionError:checks.append(label)
 else:raise AssertionError(label)
for label,changes,observer in [('foreign-product',['src/module_builder.c'],[]),('foreign-observer',[],['src_nano/parser.nano'])]:
 try:ns['admit_changes'](changes,observer)
 except AssertionError:checks.append(label)
 else:raise AssertionError(label)
missing_commit=git(root,'show','0000000000000000000000000000000000000001:src_nano/parser.nano',check=False);assert missing_commit.returncode!=0
report=dict(observer=head,shallow_view=str(root),visible_commit_count=3,objects_shared_read_only=True,all_admission_git_revisions_restricted_to_three_visible_commits=True,old_fourth_ancestor_access_explicitly_refused=True,source_admission_reached_frozen_exec=True,frozen_controller_not_executed=True,native_execution=False,negative_controls=checks+['unavailable-ancestor-refused'],original_fourth_ancestor_excluded_from_walk=True,wrapper_sha256=hashlib.sha256(source).hexdigest())
(repo/(prefix+'caller-shallow-admission.json')).write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
