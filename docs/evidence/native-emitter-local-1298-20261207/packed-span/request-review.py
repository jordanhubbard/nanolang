import os,sys,json,hashlib,signal,time,importlib.util
from pathlib import Path
root=Path('/home/jkh/.worktrees/nanolang/parser-token-read-1298-20261204')
d=Path(__file__).parent.resolve();raw=Path('/vol1/nanolang/qualification-sidecars/packed-span-1796698409725641918');out=raw/'review';out.mkdir(mode=0o700)
helper=root/'docs/evidence/native-emitter-local-1298-20261207/run.py'
spec=importlib.util.spec_from_file_location('h',helper);h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)
for sig in h.SIGNALS:signal.signal(sig,h.interrupt)
pins=json.loads((d/'review-inputs.json').read_text());assert all(h.sha(Path(p))==sha for p,sha in pins.items())
argv=[str(Path.home()/'.local/bin/claude'),'--restricted','--tools','Read,Glob,Grep','--allowedTools','Read,Glob,Grep','--strict-mcp-config','--mcp-config','{"mcpServers":{}}','--no-session-persistence','--output-format','json','-p',(d/'review-prompt.txt').read_text()]
result={'source_before':pins,'restricted':True,'tools':['Read','Glob','Grep'],'nested_agents_allowed':False,'source_edits_allowed':False,'mcp_servers':[]}
try:
 record=h.command(argv,root,dict(os.environ),out,'review',300);result['command']=record
 assert record['returncode']==0 and not record['timed_out']
 wrapper=json.loads((out/'review.stdout').read_text());assert not wrapper.get('is_error',False)
 text=wrapper['result'].strip()
 if text.startswith('```json\n') and text.endswith('\n```'):text=text[8:-4]
 verdict=json.loads(text);result['verdict']=verdict
 assert verdict['verdict']=='approve',verdict
 result['approved']=True
finally:
 result['source_after']={p:h.sha(Path(p)) for p in pins}
 result['unchanged']=result['source_before']==result['source_after'];assert result['unchanged']
 result['cleanup']=h.stop_owned();h.write(out/'result.json',result)
 print(json.dumps({'review_approved':result.get('approved',False),'unchanged':result['unchanged'],'result':str(out/'result.json')}),flush=True)
