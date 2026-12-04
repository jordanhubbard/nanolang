"""I check raw/decoded token framing and specific refusal boundaries as data."""
import copy,json,hashlib,subprocess,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from read_native_frames import token,token_stream,decode_source_string,native_header
p=Path(__file__).resolve().parent
rows=[]
def frame(raw,kind=3,index=0):
 decoded=decode_source_string(raw) if kind==3 and raw is not None else raw
 return dict(channel='token',index=index,kind=kind,line=1,column=1,raw_length=len(raw) if raw is not None else 0,value_bytes=len(decoded) if decoded is not None else 0,raw_hex=raw.hex() if raw is not None else None,decoded_hex=decoded.hex() if decoded is not None else None)
def check(name,call,refuse=False):
 try:call()
 except AssertionError:
  assert refuse,name;rows.append(dict(case=name,expected_refusal=True,passed=True));return
 assert not refuse,name;rows.append(dict(case=name,expected_refusal=False,passed=True))
for name,raw in [('empty',b''),('escaped-nul',b'a\\0b'),('unknown-escape',b'x\\qy'),('utf8','lambda λ'.encode()),('quote',b'\\"'),('trailing-raw-slash',b'\\')]:check(name,lambda r=raw:token(frame(r),0))
check('null-distinct',lambda:token(frame(None),0));check('eof-empty',lambda:token_stream([frame(b'',kind=0)]))
for name,key,value in [('short-raw','raw_length',0),('wrong-decoded-size','value_bytes',1),('truncated-raw','raw_hex','61'),('truncated-decoded','decoded_hex','61'),('null-decoded','decoded_hex',None),('null-raw-nonzero','raw_hex',None),('bad-hex','raw_hex','zz'),('nul-in-raw','raw_hex','610062'),('bool-index','index',False),('negative-kind','kind',-1)]:
 row=frame(b'a\\0b');row[key]=value;check(name,lambda r=row:token(r,0),True)
row=frame(b'a\\0b');row['kind']=1;check('decoded-nul-in-non-string',lambda:token(row,0),True)
check('empty-lexical-result-refused',lambda:token_stream([]),True)
check('missing-eof',lambda:token_stream([frame(b'a',kind=1)]),True)
check('early-eof',lambda:token_stream([frame(b'',kind=0),frame(b'',kind=0,index=1)]),True)
header=dict(channel='header',format=1,TOKEN_EOF=0,TOKEN_STRING=3,ast_kinds=48,tokens=1,source_bytes=0)
check('native-token-kind-header',lambda:native_header(header))
for key,value in [('TOKEN_EOF',3),('TOKEN_STRING',4),('ast_kinds',47),('tokens',0)]:
 bad=dict(header);bad[key]=value;check('native-header-'+key,lambda r=bad:native_header(r),True)
report=dict(controls=rows,all_passed=True,controls_are_synthetic_data=True,native_execution=False,native_source_correspondence_accepted=False,reader_sha256=hashlib.sha256((p/'read_native_frames.py').read_bytes()).hexdigest())
(p/'token-frame-controls.json').write_text(json.dumps(report,indent=2)+'\n');print('token frame controls',len(rows),'pass')
