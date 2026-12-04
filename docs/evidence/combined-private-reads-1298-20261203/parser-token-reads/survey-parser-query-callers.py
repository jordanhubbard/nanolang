from pathlib import Path
import re,json,hashlib
repo=Path('/home/jkh/.worktrees/nanolang/parser-token-read-1298-20261204');p=repo/'src_nano/parser.nano';source=p.read_text();assert hashlib.sha256(source.encode()).hexdigest()=='da61fa4621151d673f81a81c5b57d99a5a4c9a19dc91ba5a95a62d14c1cd4064'
mask=[True]*len(source);i=0;state='code'
while i<len(source):
 c=source[i]
 if state=='line':
  mask[i]=False
  if c=='\n':state='code'
 elif state=='block':
  mask[i]=False
  if source.startswith('*/',i):mask[i:i+2]=[False,False];i+=1;state='code'
 elif state=='string':
  mask[i]=False
  if c=='\\' and i+1<len(source):mask[i+1]=False;i+=1
  elif c=='"':state='code'
 else:
  if c=='#' or source.startswith('//',i):mask[i]=False;state='line'
  elif source.startswith('/*',i):mask[i:i+2]=[False,False];i+=1;state='block'
  elif c=='"':mask[i]=False;state='string'
 i+=1
assert state in ['code','line']
def region(start):
 begin=next(i for i in range(start,len(source)) if mask[i] and source[i]=='{');depth=1;i=begin+1
 while depth:
  assert i<len(source)
  if mask[i]:depth+=(source[i]=='{')-(source[i]=='}')
  i+=1
 return begin+1,i-1
functions=[];shadows=[];sites=[]
for match in re.finditer(r'(?m)^(?:pub )?fn ([A-Za-z_][A-Za-z0-9_]*)\(',source):
 if not mask[match.start()]:continue
 begin,end=region(match.end());functions.append(dict(name=match[1],start=begin,end=end))
 for call in re.finditer(r'\((parser_current|parser_is_at_end)[ \t]+([A-Za-z_][A-Za-z0-9_]*)[ \t]*\)',source[begin:end]):
  start=begin+call.start();stop=begin+call.end()
  if not all(mask[start:stop]):continue
  sites.append(dict(function=match[1],line=source.count('\n',0,start)+1,start=start,end=stop,callee=call[1],parser_variable=call[2],current_expression=call[0],proposed_expression='('+{'parser_current':'parser_token_read_current','parser_is_at_end':'parser_token_read_at_end'}[call[1]]+' '+call[2]+'.tokens '+call[2]+'.position '+call[2]+'.token_count)'))
for match in re.finditer(r'(?m)^shadow ([A-Za-z_][A-Za-z0-9_]*)[ \t]*\{',source):
 if not mask[match.start()]:continue
 begin,end=region(match.start());shadows.append(dict(name=match[1],start=match.start(),end=end+1,sha256=hashlib.sha256(source[match.start():end+1].encode()).hexdigest()))
assert len(functions)==len(shadows)==279 and {r['name'] for r in functions}=={r['name'] for r in shadows}
assert all(not any(max(s['start'],q['start'])<min(s['end'],q['end']) for q in shadows) for s in sites)
report=dict(source_product='0f6dd5c800aae08255eb2723ff558d79ebb0ed82',source_sha256=hashlib.sha256(source.encode()).hexdigest(),function_count=len(functions),shadow_count=len(shadows),candidate_internal_sites=len(sites),candidate_functions=len({r['function'] for r in sites}),calls_by_callee={name:sum(r['callee']==name for r in sites) for name in ['parser_current','parser_is_at_end']},only_bare_identifier_arguments=True,strings_and_comments_excluded=True,all_shadow_regions_excluded=True,nested_or_dotted_arguments_excluded=True,source_modified=False,native_execution=False,sites=sites,shadow_manifest=shadows)
Path('/home/jkh/.local/state/nanolang-release-inode-recovery-20261204/parser-query-caller-survey.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k not in ['sites','shadow_manifest']}))
