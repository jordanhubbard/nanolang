"""I verify bounded ZIP transport on a held FD; I grant no artifact authority."""
from dataclasses import dataclass
import binascii
import fcntl
import hashlib
import json
import os
import re
import stat
import struct
import zlib

CHUNK=65536
MAX_EXTRA=65535
MAX_FIELD=65531
MAX_EXTRA_TOTAL=64*1024**2
MAX_FILE_COMMENT=4096
MAX_ARCHIVE_COMMENT=65535
MAX_CENTRAL=64*1024**2
MAX_FILES=16384
MAX_DIRS=4096
MAX_ENTRIES=20480
MAX_MEMBER=1024**3
MAX_EXPANDED=8*1024**3
MAX_ARCHIVE=8*1024**3
MAX_DEPTH=24
MAX_COMPONENT=200
MAX_PATH=4096

class ZipRefusal(RuntimeError):pass
class _Invalid(RuntimeError):pass

@dataclass(frozen=True,slots=True)
class Result:
    members:tuple
    files:int
    directories:int
    implicit_and_explicit_directories:int
    compressed_bytes:int
    expanded_bytes:int
    archive_bytes:int
    archive_sha256:str
    member_table_sha256:str
    zip_transport_checked:bool=True
    trusted_launch_checked:bool=False
    API_origin_authenticated:bool=False
    full_artifact_reference_closure_checked:bool=False
    control_product_semantics_checked:bool=False
    independent_full_reader_checked:bool=False
    native_execution:bool=False
    release_accepted:bool=False


@dataclass(frozen=True,slots=True)
class _Scan:
    result:Result
    plans:tuple
    identity:tuple


def _need(value):
    if not value:raise _Invalid('I refuse my ZIP transport.')


def _mark(fd):
    s=os.fstat(fd)
    _need(stat.S_ISREG(s.st_mode) and s.st_uid==os.geteuid() and s.st_nlink==1 and not s.st_mode&0o022)
    return tuple(getattr(s,n) for n in ('st_dev','st_ino','st_mode','st_nlink','st_uid','st_gid','st_size','st_mtime_ns','st_ctime_ns'))


def _at(fd,offset,count,size):
    _need(type(offset) is int and type(count) is int and 0<=count<=CHUNK and 0<=offset<=size and count<=size-offset)
    chunks=[];done=0
    while done<count:
        raw=os.pread(fd,count-done,offset+done)
        _need(type(raw) is bytes and 0<len(raw)<=count-done)
        chunks.append(raw);done+=len(raw)
    return b''.join(chunks)


def _digest(fd,size):
    h=hashlib.sha256();offset=0
    while offset<size:
        raw=_at(fd,offset,min(CHUNK,size-offset),size);h.update(raw);offset+=len(raw)
    # My only beyond-range probe asks for EOF, never accepts payload bytes.
    probe=os.pread(fd,1,size);_need(type(probe) is bytes and not probe)
    return h.hexdigest()


def _end(fd,size):
    length=min(size,22+MAX_ARCHIVE_COMMENT);start=size-length;parts=[]
    for offset in range(start,size,CHUNK):parts.append(_at(fd,offset,min(CHUNK,size-offset),size))
    tail=b''.join(parts);hits=[];position=0
    while True:
        position=tail.find(b'PK\x05\x06',position)
        if position<0:break
        if position+22<=length and position+22+struct.unpack_from('<H',tail,position+20)[0]==length:hits.append(position)
        position+=1
    _need(len(hits)==1);position=hits[0];end=start+position
    _,disk,cd_disk,on_disk,count,central_size,central_offset,comment=struct.unpack_from('<4s4H2IH',tail,position)
    _need(disk==cd_disk==0 and comment<=MAX_ARCHIVE_COMMENT)
    boundary=end;wide=False
    if end>=20 and _at(fd,end-20,4,size)==b'PK\x06\x07':
        wide=True
        _,locator_disk,record_offset,disks=struct.unpack('<4sIQI',_at(fd,end-20,20,size))
        _need(locator_disk==0 and disks==1 and 0<=record_offset<=size-56 and record_offset+56==end-20)
        record=struct.unpack('<4sQ2H2I4Q',_at(fd,record_offset,56,size))
        sig,payload,made,needed,zdisk,zcdisk,zlocal,zcount,zsize,zoffset=record
        _need(sig==b'PK\x06\x06' and payload==44 and needed==45 and zdisk==zcdisk==0 and zlocal==zcount)
        for small,full,sentinel in [(count,zcount,0xffff),(on_disk,zlocal,0xffff),(central_size,zsize,0xffffffff),(central_offset,zoffset,0xffffffff)]:
            _need(small==sentinel or small==full)
        count,central_size,central_offset=zcount,zsize,zoffset;boundary=record_offset
    if not wide:_need(on_disk==count and count!=0xffff and central_size!=0xffffffff and central_offset!=0xffffffff)
    _need(count<=MAX_ENTRIES and central_size<=MAX_CENTRAL and central_offset<=MAX_ARCHIVE and
          central_offset+central_size==boundary and boundary<=size and count*46<=central_size and count*30<=central_offset)
    return count,central_offset,central_size


def _extra(raw,ledger):
    _need(len(raw)<=MAX_EXTRA);ledger[0]+=len(raw);_need(ledger[0]<=MAX_EXTRA_TOTAL)
    fields={};offset=0
    while offset<len(raw):
        _need(len(raw)-offset>=4);key,n=struct.unpack_from('<HH',raw,offset);offset+=4
        _need(n<=MAX_FIELD and n<=len(raw)-offset and key not in fields and key not in (0x7075,0x6375))
        fields[key]=raw[offset:offset+n];offset+=n
    return fields


def _wide(fields,values):
    raw=fields.get(1);needed=sum(width for value,sentinel,width in values if value==sentinel)
    _need((raw is None and needed==0) or (raw is not None and needed>0 and len(raw)==needed))
    result=[];offset=0
    for value,sentinel,width in values:
        if value==sentinel:
            value=int.from_bytes(raw[offset:offset+width],'little');offset+=width
        result.append(value)
    return tuple(result)


def _name(raw):
    _need(0<len(raw)<=MAX_PATH+1);text=raw.decode('ascii');directory=text.endswith('/')
    name=text[:-1] if directory else text;_need(0<len(name)<=MAX_PATH)
    parts=name.split('/');_need(len(parts)<=MAX_DEPTH)
    for part in parts:
        _need(0<len(part)<=MAX_COMPONENT and re.fullmatch(r'[A-Za-z0-9_.-]+',part) is not None and
              part not in ('.','..') and not part.startswith('.owned-capture-'))
    return name,directory,parts


def _mode(made,attributes,directory):
    host=made>>8;mode=attributes>>16;dos=attributes&0xffff
    _need(host in (0,3) and not dos&~0x37 and bool(dos&0x10)==directory)
    if host==0:_need(mode==0)
    else:
        _need(not mode&0o7000)
        kind=stat.S_IFMT(mode);_need(kind==0 or kind==(stat.S_IFDIR if directory else stat.S_IFREG))
    # Made-by version byte and internal attributes are opaque bounded metadata.


def _central(fd,size,count,start,length,ledger):
    offset=start;end=start+length;rows=[];explicit=set();namespace={};directories=set();files=set();expanded=0
    def node(name,directory):
        folded=name.lower()
        if folded in namespace:_need(namespace[folded]==(name,directory))
        else:namespace[folded]=(name,directory)
        if directory:directories.add(name);_need(len(directories)<=MAX_DIRS)
    for _ in range(count):
        _need(end-offset>=46)
        row=struct.unpack('<4s6H3I5H2I',_at(fd,offset,46,size));offset+=46
        sig,made,needed,flags,method,clock,date,crc,compressed,expanded_size,n,e,c,disk,internal,attrs,local=row
        _need(sig==b'PK\x01\x02' and needed in (10,20,45) and not flags&~0x080e and method in (0,8))
        _need(method==0 or needed>=20)
        _need(method!=0 or not flags&0x000e)
        _need(0<n<=MAX_PATH+1 and e<=MAX_EXTRA and c<=MAX_FILE_COMMENT and n+e+c<=end-offset)
        name_raw=_at(fd,offset,n,size);offset+=n
        fields=_extra(_at(fd,offset,e,size),ledger);offset+=e
        _at(fd,offset,c,size);offset+=c
        size64=compressed==0xffffffff or expanded_size==0xffffffff
        uses64=size64 or local==0xffffffff or disk==0xffff
        expanded_size,compressed,local,disk=_wide(fields,[(expanded_size,0xffffffff,8),(compressed,0xffffffff,8),(local,0xffffffff,8),(disk,0xffff,4)])
        _need(not uses64 or needed==45)
        _need(disk==0 and 0<=local<start and compressed<=MAX_ARCHIVE and expanded_size<=MAX_MEMBER)
        _need(local+30+compressed<=start);expanded+=expanded_size;_need(expanded<=MAX_EXPANDED)
        name,directory,parts=_name(name_raw);_mode(made,attrs,directory)
        _need(name not in explicit);explicit.add(name)
        for i in range(1,len(parts)):node('/'.join(parts[:i]),True)
        node(name,directory)
        if directory:_need(method==0 and compressed==expanded_size==crc==0 and not flags&8)
        else:files.add(name);_need(len(files)<=MAX_FILES)
        rows.append((name,directory,name_raw,needed,flags,method,clock,date,crc,compressed,expanded_size,local,size64))
    _need(offset==end)
    return rows,len(files),len(explicit)-len(files),len(directories)


def _local(fd,size,row,central,ledger):
    name,directory,name_raw,needed,flags,method,clock,date,crc,compressed,expanded,offset,central64=row
    _need(offset+30<=central)
    h=struct.unpack('<4s5H3I2H',_at(fd,offset,30,size))
    sig,version,lflags,lmethod,lclock,ldate,lcrc,lc,lu,n,e=h
    _need(sig==b'PK\x03\x04' and (version,lflags,lmethod,lclock,ldate)==(needed,flags,method,clock,date))
    _need(n==len(name_raw) and e<=MAX_EXTRA and offset+30+n+e+compressed<=central)
    _need(_at(fd,offset+30,n,size)==name_raw)
    fields=_extra(_at(fd,offset+30+n,e,size),ledger)
    local64=lc==0xffffffff or lu==0xffffffff
    _need(not local64 or lc==lu==0xffffffff and version==45)
    lu,lc=_wide(fields,[(lu,0xffffffff,8),(lc,0xffffffff,8)])
    _need(not central64 or local64)
    _need(expanded<=0xfffffffe and compressed<=0xfffffffe or local64 and central64)
    if flags&8:_need(lcrc in (0,crc) and lu in (0,expanded) and lc in (0,compressed))
    else:_need((lcrc,lc,lu)==(crc,compressed,expanded))
    start=offset+30+n+e;end=start+compressed
    if flags&8:
        width=24 if local64 else 16;_need(end+width<=central)
        descriptor=struct.unpack('<4sIQQ' if local64 else '<4sIII',_at(fd,end,width,size))
        _need(descriptor==(b'PK\x07\x08',crc,compressed,expanded));end+=width
    return start,end


def _stream(fd,size,start,compressed,expanded,method,crc,total,*,collect_limit=None):
    if collect_limit is not None:
        _need(type(collect_limit) is int and 0<=collect_limit<=MAX_MEMBER and expanded<=collect_limit)
    chunks=[] if collect_limit is not None else None
    offset=start;left=compressed;count=0;checksum=0;digest=hashlib.sha256()
    decoder=zlib.decompressobj(-15) if method==8 else None
    _need(method!=0 or compressed==expanded)
    def consume(raw):
        nonlocal count,checksum
        count+=len(raw);total[0]+=len(raw)
        _need(count<=expanded and count<=MAX_MEMBER and total[0]<=MAX_EXPANDED)
        checksum=binascii.crc32(raw,checksum);digest.update(raw)
        if chunks is not None and raw:chunks.append(raw)
    while left:
        raw=_at(fd,offset,min(CHUNK,left),size);offset+=len(raw);left-=len(raw)
        if decoder is None:consume(raw);continue
        pending=raw
        while True:
            before=len(pending);out=decoder.decompress(pending,min(CHUNK,expanded-count+1));consume(out)
            pending=decoder.unconsumed_tail
            _need(not decoder.unused_data and (not decoder.eof or not pending and left==0))
            _need(not pending or len(pending)<before or bool(out))
            if pending:continue
            if len(out)==min(CHUNK,expanded-(count-len(out))+1) and not decoder.eof:
                # An empty-input call drains bounded pending output, if any.
                pending=b'';continue
            break
    if decoder is not None:_need(decoder.eof and not decoder.unused_data and not decoder.unconsumed_tail)
    _need(count==expanded and checksum&0xffffffff==crc)
    value=digest.hexdigest()
    return value if chunks is None else (value,b''.join(chunks))


def _scan(fd,size,want):
    initial=_admit(fd,size);_need(_digest(fd,size)==want and _mark(fd)==initial)
    count,central,length=_end(fd,size);ledger=[0]
    rows,files,explicit_dirs,all_dirs=_central(fd,size,count,central,length,ledger)
    previous=0;members=[];plans=[];total=[0];compressed=0
    for row in sorted(rows,key=lambda r:r[11]):
        _need(row[11]==previous);start,previous=_local(fd,size,row,central,ledger)
        digest=_stream(fd,size,start,row[9],row[10],row[5],row[8],total);compressed+=row[9]
        members.append((row[0],row[10],digest,row[1]))
        plans.append((row[0],row[1],start,row[9],row[10],row[5],row[8],digest))
    _need(previous==central and _mark(fd)==initial and _digest(fd,size)==want and _mark(fd)==initial)
    members=tuple(sorted(members));encoded=(json.dumps(members,separators=(',',':'))+'\n').encode()
    result=Result(members,files,explicit_dirs,all_dirs,compressed,total[0],size,want,hashlib.sha256(encoded).hexdigest())
    return _Scan(result,tuple(sorted(plans)),initial)


def _arguments(descriptor,size,sha256):
    _need(type(descriptor) is int and 0<=descriptor<2**31 and type(size) is int and 22<=size<=MAX_ARCHIVE and
          type(sha256) is str and re.fullmatch('[0-9a-f]{64}',sha256) is not None)


def _admit(fd,size):
    flags=fcntl.fcntl(fd,fcntl.F_GETFL)
    _need(flags&os.O_ACCMODE==os.O_RDONLY and not flags&getattr(os,'O_PATH',0) and not os.get_inheritable(fd))
    initial=_mark(fd);_need(initial[6]==size)
    return initial


def _verify(fd,size,want):return _scan(fd,size,want).result


def verify(descriptor,*,size,sha256):
    owned=None;value=None;primary=None
    try:
        _arguments(descriptor,size,sha256)
        owned=os.dup(descriptor)
        value=_verify(owned,size,sha256)
    except BaseException as error:primary=error
    if owned is not None:
        try:os.close(owned)
        except BaseException as error:
            if primary is None:primary=error
    if primary is not None:
        if not isinstance(primary,Exception):raise primary
        # I refuse outside the internal except blocks and expose no source context.
        error=ZipRefusal('I refuse my ZIP transport.');error.__cause__=None;error.__context__=None
        raise error from None
    return value
