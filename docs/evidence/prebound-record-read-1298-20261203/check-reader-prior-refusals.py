"""I retain actual earlier-attempt and pre-existing-report refusals."""
import argparse,ast,hashlib,json,subprocess,sys,tempfile
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--private-root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();assert not a.out.exists() and not a.out.is_symlink();assert a.out.parent.is_dir();reader=Path(__file__).with_name('read-focused-packets.py').resolve();reports=[]
reader_tree=ast.parse(reader.read_bytes());run_assert,=[node for node in ast.walk(reader_tree)if isinstance(node,ast.Assert)and "run['id'] == RUN"in ast.unparse(node.test)];run_marker='READER_GUARD_'+hashlib.sha256(ast.unparse(run_assert.test).encode()).hexdigest()[:12]
unused_assert,=[node for node in ast.walk(reader_tree)if isinstance(node,ast.Assert)and 'not a.out.exists()'in ast.unparse(node.test)];unused_marker='READER_GUARD_'+hashlib.sha256(ast.unparse(unused_assert.test).encode()).hexdigest()[:12]
for run in [47222851886,47224934234,47226755624,47228724400]:
 with tempfile.TemporaryDirectory(prefix='prior-receiver-reader-',dir=a.out.parent) as directory:
  root=Path(directory);source=a.private_root/f'prebound-run-{run}'
  for name in ['run','jobs','artifacts']:
   actual=source/(name+'-terminal.json');actual=actual if actual.exists() else source/(name+'.json');assert actual.is_file();(root/(name+'.json')).symlink_to(actual.resolve())
  output=root/'new-report.json';argv=[sys.executable,'-I',str(reader),'--root',str(root),'--repo',str(Path.cwd()),'--out',str(output)];done=subprocess.run(argv,capture_output=True,timeout=30)
  assert done.returncode==1 and run_marker in done.stderr.decode().splitlines()[-1] and not output.exists()
  reports.append(dict(prior_run=run,exit_code=done.returncode,output_absent=True,expected_marker=run_marker,last_refusal_line=done.stderr.decode().splitlines()[-1],stderr=done.stderr.decode()))
with tempfile.TemporaryDirectory(prefix='prior-receiver-report-',dir=a.out.parent) as directory:
 root=Path(directory);output=root/'old-report.json';sentinel=b'{"I retain my old report":true}\n';output.write_bytes(sentinel)
 done=subprocess.run([sys.executable,'-I',str(reader),'--root',str(root),'--repo',str(Path.cwd()),'--out',str(output)],capture_output=True,timeout=30)
 assert done.returncode==1 and unused_marker in done.stderr.decode().splitlines()[-1] and output.read_bytes()==sentinel
 reports.append(dict(case='pre-existing-report',exit_code=done.returncode,old_bytes_unchanged=True,no_new_report_written=True,expected_marker=unused_marker,last_refusal_line=done.stderr.decode().splitlines()[-1],stderr=done.stderr.decode()))
with a.out.open('x') as output:output.write(json.dumps(dict(controls=reports,reader_sha256=hashlib.sha256(reader.read_bytes()).hexdigest(),native_product_execution=False,positive_reader_control=False),indent=2)+'\n')
print('Four prior attempts and the pre-existing report are refused')
