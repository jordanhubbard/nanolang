"""I preserve every original failure-reader assertion at my current source."""
import argparse,ast,contextlib,hashlib,io,json,subprocess,sys
from pathlib import Path
p=argparse.ArgumentParser()
for name in ['archive','metadata','job','repo','out']:p.add_argument('--'+name,type=Path,required=True)
a=p.parse_args();meta=json.loads(a.metadata.read_text());assert meta['id']==15778475478 and meta['size_in_bytes']==73684397 and meta['digest']=='sha256:f2837c342d613a6c31ee1ef7c684212f42c0f80104b03c629010011047c2352e'
path='docs/evidence/short-record-names-1298-20261202/read-darwin-original-failure.py'
source=subprocess.check_output(['git','show','b487ea329a1022c6c902b77a2767b9dc607edbe5:'+path],cwd=a.repo)
text=source.decode();replacements={'1154eb21e70f6af78114aca5b7d5002bb1eac83d':'42237bb7d07f61c79949d6271f1eaaf72418d000','46965850616':'47205039571','143766487969':'144606751712','15657746393':'15778475478'}
for old,new in replacements.items():assert old in text;text=text.replace(old,new)
tree=ast.parse(text);assert sum(isinstance(n,ast.Assert) for n in ast.walk(tree))==sum(isinstance(n,ast.Assert) for n in ast.walk(ast.parse(source)))
old_argv=sys.argv
try:
 sys.argv=['read-darwin-original-failure.py',str(a.archive),str(a.metadata),str(a.job),'--repository',str(a.repo.resolve())]
 output=io.StringIO()
 with contextlib.redirect_stdout(output):exec(compile(tree,path,'exec'),{'__name__':'__main__'})
finally:sys.argv=old_argv
report=json.loads(output.getvalue());assert report['original_emitter_gate_passed'] is False and report['emitter_methods_run']==0
report.update(legacy_revision='b487ea329a1022c6c902b77a2767b9dc607edbe5',legacy_path=path,legacy_sha256=hashlib.sha256(source).hexdigest(),legacy_assertions_retained=sum(isinstance(n,ast.Assert) for n in ast.walk(tree)),identity_substitutions=replacements)
a.out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
