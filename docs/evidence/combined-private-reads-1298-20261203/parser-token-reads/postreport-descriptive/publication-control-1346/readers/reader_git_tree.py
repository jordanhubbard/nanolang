"""I derive bounded Git tree identities from bytes; I accept no native run."""
from dataclasses import dataclass,replace
import hashlib
import re

PRODUCT='9d7ce352cabbc374fae0e3d7bfbe5f21908f66c3'
ORIGINAL_TREE='b1c806d7b08aae74c908de94859d82bcddac6c2e'
MAX_INPUT=256*1024**2
MAX_ROWS=1000000
MAX_DIRS=1000000
MAX_DEPTH=64
MAX_COMPONENT=255
MAX_PATH=4096
MAX_LINE=53+4*4096+2
MAX_LIVE=256*1024**2
MAX_HASH_WORK=1024**3
HEX=re.compile(rb'[0-9a-f]{40}')
PLAIN=re.compile(rb'[\x20-\x21\x23-\x5b\x5d-\x7e]+')
ESCAPES={97:7,98:8,116:9,110:10,118:11,102:12,114:13,34:34,92:92}
SPECIAL={value:b'\\'+bytes((key,)) for key,value in ESCAPES.items()}


class GitTreeRefusal(RuntimeError):pass
class _Invalid(RuntimeError):pass


@dataclass(frozen=True,slots=True)
class Result:
    root_oid:str
    raw_sha256:str
    rows:int
    directories:int
    quoted_paths:int
    max_depth:int
    max_encoded_path:int
    input_bytes:int
    hashed_tree_bytes:int
    peak_live_body_bytes:int
    original_commit_checked:bool=False
    source_tree_git_correspondence_checked:bool=False
    blob_bytes_checked:bool=False
    provider_packet_checked:bool=False
    independent_full_reader_checked:bool=False
    whole_main_approved:bool=False
    native_execution:bool=False
    release_accepted:bool=False


def _need(value):
    if not value:raise _Invalid('I refuse my Git tree bytes.')


def _refuse():
    try:raise GitTreeRefusal('I refuse my Git tree bytes.') from None
    except GitTreeRefusal as fixed:
        fixed.__context__=None;fixed.__cause__=None
        raise


def _safe(action):
    ok=False;result=None
    try:result=action();ok=True
    except Exception:pass
    if not ok:_refuse()
    return result


def _quote(raw):
    pieces=[];quoted=False
    for value in raw:
        if value in SPECIAL:pieces.append(SPECIAL[value]);quoted=True
        elif value<32 or value>=127:pieces.append(b'\\%03o'%value);quoted=True
        else:pieces.append(bytes((value,)))
    value=b''.join(pieces)
    return b'"'+value+b'"' if quoted else value


def _decode(encoded):
    _need(bool(encoded))
    if encoded[:1]!=b'"':
        _need(len(encoded)<=MAX_PATH and PLAIN.fullmatch(encoded) is not None)
        return encoded,False
    _need(len(encoded)>=2 and encoded[-1:]==b'"')
    out=bytearray();i=1;end=len(encoded)-1
    while i<end:
        value=encoded[i];i+=1
        if value==92:
            _need(i<end);escape=encoded[i];i+=1
            if escape in ESCAPES:value=ESCAPES[escape]
            else:
                digits=encoded[i-1:i+2]
                _need(len(digits)==3 and i+2<=end and all(48<=c<=55 for c in digits))
                value=int(digits,8);_need(value<=255);i+=2
        else:_need(32<=value<127 and value!=34)
        _need(len(out)<MAX_PATH);out.append(value)
    raw=bytes(out);_need(_quote(raw)==encoded)
    return raw,True


def _parts(raw):
    _need(bool(raw) and len(raw)<=MAX_PATH and b'\0' not in raw and raw.count(b'/')+1<=MAX_DEPTH)
    parts=raw.split(b'/')
    _need(all(1<=len(part)<=MAX_COMPONENT and part not in (b'.',b'..') for part in parts))
    return parts


def _frame(name):return dict(name=name,body=bytearray(),last_name=None,last_key=None)


class _Reducer:
    def __init__(self):
        self.frames=[_frame(b'')];self.dirs=1;self.live=0;self.peak=0;self.work=0

    def append(self,mode,name,oid):
        frame=self.frames[-1];directory=mode==b'40000';key=name+(b'/' if directory else b'\0')
        _need(name!=frame['last_name'] and (frame['last_key'] is None or key>frame['last_key']))
        entry=mode+b' '+name+b'\0'+oid
        self.live+=len(entry);_need(self.live<=MAX_LIVE)
        self.peak=max(self.peak,self.live);frame['body'].extend(entry)
        frame['last_name']=name;frame['last_key']=key

    def close(self):
        frame=self.frames.pop();body=frame['body'];length=len(body)
        header=b'tree '+str(length).encode('ascii')+b'\0'
        self.work+=len(header)+length;_need(self.work<=MAX_HASH_WORK)
        digest=hashlib.sha1(usedforsecurity=False);digest.update(header);digest.update(body);oid=digest.digest()
        frame['body']=None;del body;self.live-=length
        if self.frames:self.append(b'40000',frame['name'],oid)
        return oid.hex()

    def leaf(self,parts,mode,oid):
        wanted=parts[:-1];common=0
        while common<len(wanted) and common+1<len(self.frames) and self.frames[common+1]['name']==wanted[common]:common+=1
        while len(self.frames)>common+1:self.close()
        for name in wanted[common:]:
            self.dirs+=1;_need(self.dirs<=MAX_DIRS);self.frames.append(_frame(name))
        self.append(mode,parts[-1],oid)


def _derive(raw):
    _need(type(raw) is bytes)
    _need(all(type(cap) is int and cap>0 for cap in (MAX_INPUT,MAX_ROWS,MAX_DIRS,MAX_DEPTH,MAX_COMPONENT,MAX_PATH,MAX_LINE,MAX_LIVE,MAX_HASH_WORK)))
    _need(len(raw)<=MAX_INPUT)
    reducer=_Reducer();position=0;rows=0;quoted=0;depth=0;encoded_max=0;previous=None
    while position<len(raw):
        rows+=1;_need(rows<=MAX_ROWS)
        end=raw.find(b'\n',position,min(len(raw),position+MAX_LINE+1));_need(end>=0)
        row=raw[position:end];position=end+1
        _need(row[:7] in (b'100644 ',b'100755 ') and row[7:12]==b'blob ' and row[52:53]==b'\t' and HEX.fullmatch(row[12:52]) is not None)
        encoded=row[53:];path,was_quoted=_decode(encoded);parts=_parts(path)
        _need(previous is None or path>previous);previous=path
        quoted+=int(was_quoted);depth=max(depth,len(parts));encoded_max=max(encoded_max,len(encoded))
        reducer.leaf(parts,row[:6],bytes.fromhex(row[12:52].decode('ascii')))
    while len(reducer.frames)>1:reducer.close()
    root=reducer.close();_need(reducer.live==0)
    return Result(root_oid=root,raw_sha256=hashlib.sha256(raw).hexdigest(),rows=rows,directories=reducer.dirs,
        quoted_paths=quoted,max_depth=depth,max_encoded_path=encoded_max,input_bytes=len(raw),
        hashed_tree_bytes=reducer.work,peak_live_body_bytes=reducer.peak)


def derive(raw):
    return _safe(lambda:_derive(raw))


def _original(raw,commit_raw):
    _need(type(commit_raw) is bytes and len(commit_raw)==282)
    commit=hashlib.sha1(usedforsecurity=False);commit.update(b'commit 282\0');commit.update(commit_raw)
    _need(commit.hexdigest()==PRODUCT and commit_raw.split(b'\n',1)[0]==b'tree '+ORIGINAL_TREE.encode('ascii'))
    result=_derive(raw);_need(result.root_oid==ORIGINAL_TREE)
    return replace(result,original_commit_checked=True,source_tree_git_correspondence_checked=True)


def verify_original(raw,commit_raw):
    return _safe(lambda:_original(raw,commit_raw))
