"""I test generic ZIP transport with authored bytes and a labeled real archive."""
import ast,binascii,copy,dataclasses,hashlib,importlib.util,importlib.machinery,io,json,os
from pathlib import Path
import resource,stat,struct,subprocess,sys,time,types,zipfile,zlib
from unittest.mock import patch
from contextlib import ExitStack,contextmanager
B=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('trusted_zip_reader',B/'reader_zip.py')
m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
controls=[];counter=0;root=Path(sys.argv[1]);root.mkdir(mode=0o700,exist_ok=False)

def check(label,value):
    if not value:raise AssertionError(label)
    controls.append(label)

def sha(raw):return hashlib.sha256(raw).hexdigest()

def build(entries=(),*,wide=False,comment=b'',end_fields=None,record_fields=None,locator_fields=None,reverse_central=False):
    local=[];central=[];position=0
    for supplied in entries:
        p=dict(name='file',body=b'payload',method=8,descriptor=False,l64=False,c64=False,o64=False)
        p.update(supplied);name=p.get('raw_name',p['name'].encode('ascii'));body=p['body'];directory=name.endswith(b'/');method=p['method']
        gap=p.get('gap',b'');local.append(gap);position+=len(gap)
        compressed=body if method==0 else zlib.compress(body,wbits=-15)
        compressed=p.get('compressed',compressed);u=p.get('usize',len(body));c=p.get('csize',len(compressed));crc=p.get('crc',binascii.crc32(body)&0xffffffff)
        flags=p.get('flags',8 if p['descriptor'] else 0);version=p.get('version',45 if p['l64'] or p['c64'] or p['o64'] or p.get('disk64') else 20)
        lu=lc=0xffffffff if p['l64'] else 0
        if not p['l64'] and not flags&8:lu=u;lc=c
        le=(struct.pack('<HHQQ',1,16,p.get('wide_u',u),p.get('wide_c',c)) if p['l64'] else b'')+p.get('lextra',b'')
        le=p.get('lextra_override',le);lu=p.get('lu',lu);lc=p.get('lc',lc)
        lname=p.get('lname',name);local_header=struct.pack('<4s5H3I2H',b'PK\x03\x04',p.get('local_version',version),p.get('local_flags',flags),p.get('local_method',method),p.get('local_clock',0),p.get('local_date',33),p.get('lcrc',0 if flags&8 else crc),lc,lu,len(lname),len(le))
        descriptor=b''
        if flags&8 or p.get('trailing_descriptor'):
            descriptor=struct.pack('<4sIQQ' if p.get('d64',p['l64']) else '<4sIII',b'PK\x07\x08',crc,c,u)
            if p.get('unsigned'):descriptor=descriptor[4:]
        raw=local_header+lname+le+compressed+descriptor;local.append(raw)
        ce=b''
        if p['c64'] or p['o64'] or p.get('disk64'):
            payload=(struct.pack('<QQ',u,c) if p['c64'] else b'')+(struct.pack('<Q',p.get('offset',position)) if p['o64'] else b'')+(struct.pack('<I',p.get('disk',0)) if p.get('disk64') else b'')
            ce=struct.pack('<HH',1,len(payload))+payload
        ce+=p.get('cextra',b'');fc=p.get('comment',b'')
        attrs=p.get('attrs',((0o40755 if directory else 0o100644)<<16)|(0x10 if directory else 0))
        header=struct.pack('<4s6H3I5H2I',b'PK\x01\x02',p.get('made',(3<<8)|20),version,flags,method,0,33,crc,
                           0xffffffff if p['c64'] else c,0xffffffff if p['c64'] else u,len(name),len(ce),len(fc),0xffff if p.get('disk64') else p.get('disk',0),p.get('internal',0),attrs,
                           0xffffffff if p['o64'] else p.get('offset',position))
        central.append(header+name+ce+fc);position+=len(raw)
    first=b''.join(local);cd=b''.join(reversed(central) if reverse_central else central);extra=b''
    if wide:
        fields=[44,45,45,0,0,len(central),len(central),len(cd),len(first)]
        for index,value in (record_fields or {}).items():fields[index]=value
        extra=struct.pack('<4sQ2H2I4Q',b'PK\x06\x06',*fields)
        locator=[0,len(first)+len(cd),1]
        for index,value in (locator_fields or {}).items():locator[index]=value
        extra+=struct.pack('<4sIQI',b'PK\x06\x07',*locator)
    values=[0,0,0xffff if wide else len(central),0xffff if wide else len(central),0xffffffff if wide else len(cd),0xffffffff if wide else len(first),len(comment)]
    for index,value in (end_fields or {}).items():values[index]=value
    return first+cd+extra+struct.pack('<4s4H2IH',b'PK\x05\x06',*values)+comment


def invoke(raw,*,want=True,patches=(),kwargs=None,kind=None,open_flags=os.O_RDONLY,mode=0o600,hardlink=False):
    global counter
    counter+=1;path=root/(str(counter)+'.zip')
    with path.open('xb') as stream:stream.write(raw)
    path.chmod(mode);alias=root/('link-'+str(counter))
    if hardlink:os.link(path,alias)
    fd=os.open(path,open_flags);os.lseek(fd,7,os.SEEK_SET);result=None;error=None
    try:
        with ExitStack() as stack:
            for context in patches:stack.enter_context(context)
            try:result=m.verify(fd,**({'size':len(raw),'sha256':sha(raw)} if kwargs is None else kwargs))
            except BaseException as caught:error=caught
        if want:
            check('accepted '+str(counter),error is None and type(result) is m.Result)
            check('caller offset preserved '+str(counter),os.lseek(fd,0,os.SEEK_CUR)==7)
            values=dataclasses.asdict(result)
            check('limited authority '+str(counter),result.zip_transport_checked and all(v is False for k,v in values.items() if type(v) is bool and k!='zip_transport_checked'))
            check('immutable rows '+str(counter),type(result.members) is tuple and all(type(r) is tuple for r in result.members))
            try:result.files=99
            except dataclasses.FrozenInstanceError:pass
            else:raise AssertionError('I require immutable results.')
        else:
            if kind is None:
                check('fixed refusal '+str(counter),type(error) is m.ZipRefusal and str(error)=='I refuse my ZIP transport.' and error.__context__ is None and error.__cause__ is None)
            else:check('primary identity '+str(counter),error is kind)
            check('no result '+str(counter),result is None)
        return result
    finally:
        os.close(fd);path.unlink()
        if hardlink:alias.unlink()


@contextmanager
def caps(**changes):
    with ExitStack() as stack:
        for name,value in changes.items():
            check('no widened '+name,value<=getattr(m,name));stack.enter_context(patch.object(m,name,value))
        yield


def run():
    loader=importlib.util.spec_from_file_location('trusted_zip_supervisor',B/'zip-transport-supervisor.py.txt',loader=importlib.machinery.SourceFileLoader('trusted_zip_supervisor',str(B/'zip-transport-supervisor.py.txt')))
    supervisor=importlib.util.module_from_spec(loader);loader.loader.exec_module(supervisor)
    inv={'kind':supervisor.K,'tools':['Read','Glob','Grep'],'restricted':True,'mcp_servers':[],'nested_agents_allowed':False,'source_edits_allowed':False,'exit_code':0,'timed_out':False,'sources_unchanged':True,'review_sha256':'a'*64,'prompt_sha256':'b'*64,'source_before_sha256':{'x':'c'*64},'source_after_sha256':{'x':'c'*64}}
    review={'verdict':'approve','scope':'synthetic full-reader ZIP transport gate control','findings':[]}
    supervisor.authorize(inv,review,review_sha='a'*64,prompt_sha='b'*64,current={'x':'c'*64});check('synthetic authorization positive',True)
    for severity in ['low','info','advisory']:
        accepted={**review,'findings':[{'severity':severity}]}
        supervisor.authorize(inv,accepted,review_sha='a'*64,prompt_sha='b'*64,current={'x':'c'*64});check('synthetic allowed severity '+severity,True)
    for key,value in [('kind','other'),('tools',['Bash']),('restricted',False),('mcp_servers',['x']),('nested_agents_allowed',True),('source_edits_allowed',True),('exit_code',1),('timed_out',True),('sources_unchanged',False),('review_sha256','0'*64),('prompt_sha256','0'*64),('source_before_sha256',{}),('source_after_sha256',{})]:
        changed=copy.deepcopy(inv);changed[key]=value
        try:supervisor.authorize(changed,review,review_sha='a'*64,prompt_sha='b'*64,current={'x':'c'*64})
        except Exception:pass
        else:raise AssertionError('I require authorization refusal '+key)
        check('synthetic authorization refuses '+key,True)
    for key,value in [('verdict','reject'),('scope','other'),('findings',[{'severity':'unrecognized'}]),('findings',[{'severity':'medium'}])]:
        changed=copy.deepcopy(review);changed[key]=value
        try:supervisor.authorize(inv,changed,review_sha='a'*64,prompt_sha='b'*64,current={'x':'c'*64})
        except Exception:pass
        else:raise AssertionError('I require authorization refusal '+key)
        check('synthetic review refuses '+key+str(value),True)
    expected={'CHUNK':65536,'MAX_EXTRA':65535,'MAX_FIELD':65531,'MAX_EXTRA_TOTAL':64*1024**2,'MAX_FILE_COMMENT':4096,'MAX_ARCHIVE_COMMENT':65535,
              'MAX_CENTRAL':64*1024**2,'MAX_FILES':16384,'MAX_DIRS':4096,'MAX_ENTRIES':20480,'MAX_MEMBER':1024**3,'MAX_EXPANDED':8*1024**3,
              'MAX_ARCHIVE':8*1024**3,'MAX_DEPTH':24,'MAX_COMPONENT':200,'MAX_PATH':4096}
    check('fixed production limits',{k:getattr(m,k) for k in expected}==expected)
    check('runtime import allowlist',{n.module if isinstance(n,ast.ImportFrom) else a.name for n in ast.walk(ast.parse((B/'reader_zip.py').read_bytes())) if isinstance(n,(ast.Import,ast.ImportFrom)) for a in (n.names if isinstance(n,ast.Import) else [None])}=={'dataclasses','binascii','fcntl','hashlib','json','os','re','stat','struct','zlib'})
    check('no assertion-dependent runtime guards',not any(isinstance(n,ast.Assert) for n in ast.walk(ast.parse((B/'reader_zip.py').read_bytes()))))
    check('filesystem admission',os.statvfs(root).f_favail>1000 and os.statvfs(root).f_bavail*os.statvfs(root).f_frsize>1024**2)
    empty=build();invoke(empty)
    baseline=build([{}]);invoke(baseline)
    for method in [0,8]:
        for local64,central64 in [(False,False),(True,False),(True,True)]:
            for archive64 in [False,True]:
                raw=build([dict(method=method,l64=local64,c64=central64)],wide=archive64)
                invoke(raw)
                with zipfile.ZipFile(io.BytesIO(raw)) as z:check('independent authored payload '+str(counter),z.read('file')==b'payload')
    for local64,central64 in [(False,False),(True,False),(True,True)]:
        invoke(build([dict(descriptor=True,l64=local64,c64=central64)]))
        if local64:invoke(build([dict(descriptor=True,l64=local64,c64=central64,wide_u=0,wide_c=0)]))
    invoke(build([dict(descriptor=True,lcrc=binascii.crc32(b'payload')&0xffffffff,lu=7)]))
    for spec in [dict(o64=True),dict(body=b''),dict(body=b'',method=0),dict(flags=0x0806),dict(internal=65535,made=(3<<8)|255),dict(made=20,attrs=0),dict(attrs=0),dict(attrs=0o100755<<16)]:invoke(build([spec]))
    invoke(build([dict(name='dir/',body=b'',method=0),dict(name='dir/file')]))
    invoke(build([dict(name='dir/file'),dict(name='dir/',body=b'',method=0)]))
    invoke(build([dict(name='a'*200)]));invoke(build([dict(name='/'.join(['x']*24))]));invoke(build([dict(name='x'*200+'/'+'y'*200)]))
    full='/'.join(['x'*200]*20+['y'*76]);check('authored max path length',len(full)==4096);invoke(build([dict(name=full)]))
    invoke(build([dict(comment=b'x'*4096,lextra=struct.pack('<HH',0x1234,3)+b'abc',cextra=struct.pack('<HH',0x4321,0))],comment=b'x'*65535))
    wide=build([{}],wide=True,end_fields={2:1,3:1});invoke(wide)
    invoke(build([{}],wide=True,end_fields={2:0xffff,3:1}))
    invoke(build([dict(disk64=True)]))
    invoke(build([dict(name='first'),dict(name='second')],reverse_central=True))
    invoke(build([dict(name='dir/',body=b'',method=0,attrs=0x10)]))
    for spec in [dict(local_version=45),dict(local_flags=0x0800),dict(local_method=0),dict(local_clock=1),dict(local_date=34),dict(disk=1),dict(disk64=True,disk=1),dict(offset=99999),dict(o64=True,offset=8*1024**3+1),dict(name='dir/',body=b'',method=0,attrs=(0o100644<<16)|0x10),dict(attrs=0o040755<<16),dict(name='dir/',body=b'',method=0,made=20,attrs=(0o040755<<16)|0x10),dict(trailing_descriptor=True),dict(raw_name=b'bad\xff'),dict(raw_name=b'bad\0name')]:
        invoke(build([spec]),want=False)
    for options in [dict(end_fields={2:2}),dict(locator_fields={0:1}),dict(locator_fields={2:2}),dict(locator_fields={1:0}),dict(record_fields={2:20}),dict(record_fields={5:2})]:
        invoke(build([{}],wide=True,**options),want=False)
    # I observe the pre-table safety boundary without allocating giant metadata.
    for record in [{5:m.MAX_ENTRIES+1,6:m.MAX_ENTRIES+1},{7:m.MAX_CENTRAL+1},{8:m.MAX_ARCHIVE+1}]:
        with patch.object(m,'_central',wraps=m._central) as entered:
            invoke(build([{}],wide=True,record_fields=record),want=False)
            check('ZIP64 bounds before member table '+str(counter),entered.call_count==0)
    for spec in [dict(l64=True,c64=True,usize=m.MAX_MEMBER+1),dict(l64=True,c64=True,csize=m.MAX_ARCHIVE+1),dict(l64=True,wide_u=m.MAX_MEMBER+1),dict(l64=True,wide_c=m.MAX_ARCHIVE+1)]:
        with patch.object(m,'_stream',wraps=m._stream) as entered:
            invoke(build([spec]),want=False)
            check('wide values before decompression '+str(counter),entered.call_count==0)
    invoke(build([dict(name='first'),dict(name='second',gap=b'X')]),want=False)
    # Both nested STORE records are individually valid: only physical tiling fails.
    inner=build([dict(name='inner',body=b'X',method=0)]);inner_at=inner.index(b'PK\x01\x02')
    outer=build([dict(name='outer',body=inner[:inner_at],method=0)]);outer_at=outer.index(b'PK\x01\x02')
    inner_central=bytearray(inner[inner_at:-22]);struct.pack_into('<I',inner_central,42,35)
    joined=outer[outer_at:-22]+bytes(inner_central)
    overlap=outer[:outer_at]+joined+struct.pack('<4s4H2IH',b'PK\x05\x06',0,0,2,2,len(joined),outer_at,0)
    with zipfile.ZipFile(io.BytesIO(inner)) as z:check('independent inner STORE record',z.read('inner')==b'X')
    invoke(overlap,want=False)
    for spec in [dict(method=0,descriptor=True),dict(method=0,descriptor=True,l64=True,c64=True),dict(l64=True,lextra_override=b''),dict(l64=True,lc=0),dict(l64=True,lextra_override=struct.pack('<HHQ',1,8,0)),dict(l64=True,wide_u=1),dict(l64=True,descriptor=True,wide_u=1),dict(descriptor=True,lu=1),dict(descriptor=True,lcrc=1),dict(l64=False,c64=True),dict(descriptor=True,l64=False,c64=True),dict(descriptor=True,unsigned=True),dict(descriptor=True,l64=True,d64=False),dict(descriptor=True,d64=True),dict(lname=b'else'),dict(crc=0),dict(usize=6),dict(usize=8),dict(usize=1,body=b'a'*10000),dict(flags=1),dict(method=9),dict(version=63),dict(version=10),dict(attrs=0o120777<<16),dict(attrs=0o106755<<16),dict(attrs=0o102755<<16),dict(attrs=0o101755<<16),dict(attrs=0x08),dict(attrs=0x40),dict(attrs=0x10),dict(made=(7<<8)|20),dict(made=20,attrs=0o100644<<16),dict(lextra=b'\x01'),dict(cextra=struct.pack('<HH',3,5)+b'x'),dict(lextra=struct.pack('<HH',0x7075,0)),dict(cextra=struct.pack('<HH',0x6375,0)),dict(cextra=struct.pack('<HHHH',3,0,3,0)),dict(lextra=struct.pack('<HHQ',1,8,0)),dict(comment=b'x'*4097)]:invoke(build([spec]),want=False)
    for name in ['/root','../root','a/../b','a//b','./a','a\\b','a:b','a b','.owned-capture-x','a/.owned-capture-x','a'*201,'/'.join(['x']*25),full+'z']:
        invoke(build([dict(name=name)]),want=False)
    for entries in [[dict(name='a'),dict(name='a')],[dict(name='a'),dict(name='A')],[dict(name='A/one'),dict(name='a/two')],[dict(name='a'),dict(name='a/b')],[dict(name='a/b'),dict(name='a')],[dict(name='a/',method=0,body=b''),dict(name='a/',method=0,body=b'')],[dict(name='dir/',body=b'bad')],[dict(name='dir/',body=b'',method=0,attrs=0o100644<<16)]]:invoke(build(entries),want=False)
    for body in [baseline[:-1],baseline+b'junk',b'prefix'+baseline,baseline+baseline,baseline.replace(b'PK\x01\x02',b'BAD!',1),baseline.replace(b'PK\x03\x04',b'BAD!',1)]:invoke(body,want=False)
    for field,value in [(0,1),(1,1),(2,2),(3,65535),(4,64*1024**2+1),(5,0xfffffffe)]:
        if value<=0xffffffff:invoke(build([{}],end_fields={field:value}),want=False)
    for tail in [b'\0',b'PK\x03\x04',b'garbage']:
        raw=build([dict(compressed=zlib.compress(b'payload',wbits=-15)+tail)])
        with zipfile.ZipFile(io.BytesIO(raw)) as z:check('stdlib masks tail '+str(counter),z.read('file')==b'payload')
        invoke(raw,want=False)
    invoke(build([dict(compressed=zlib.compress(b'payload',wbits=-15)[:-1])]),want=False)
    for changes,raw in [({'MAX_FILES':1},build([dict(name='a'),dict(name='b')])),({'MAX_DIRS':1},build([dict(name='a/b/c')])),({'MAX_ENTRIES':1},build([dict(name='a'),dict(name='b')])),({'MAX_MEMBER':6},baseline),({'MAX_EXPANDED':6},baseline),({'MAX_CENTRAL':45},baseline),({'MAX_ARCHIVE':len(baseline)-1},baseline),({'MAX_EXTRA':3},build([dict(cextra=struct.pack('<HH',3,0))])),({'MAX_FIELD':2},build([dict(cextra=struct.pack('<HH',3,3)+b'xxx')])),({'MAX_EXTRA_TOTAL':7},build([dict(cextra=struct.pack('<HH',3,0),lextra=struct.pack('<HH',3,0))]))]:
        with caps(**changes):invoke(raw,want=False)
    real_pread=os.pread;real_close=os.close;real_dup=os.dup;real_stat=os.fstat
    invoke(baseline,patches=[patch.object(m.os,'pread',side_effect=lambda fd,n,p:real_pread(fd,min(n,3),p))])
    for location in ['digest','central','local']:
        central=baseline.index(b'PK\x01\x02')
        def truncated(fd,n,p):
            if (location=='digest' and p==0 and n==len(baseline)) or (location=='central' and p==central and n==46) or (location=='local' and p==0 and n==30):return b''
            return real_pread(fd,n,p)
        invoke(baseline,want=False,patches=[patch.object(m.os,'pread',side_effect=truncated)])
    invoke(baseline,want=False,patches=[patch.object(m.os,'pread',side_effect=lambda fd,n,p:b'x' if p==len(baseline) else real_pread(fd,n,p))])
    invoke(baseline,want=False,patches=[patch.object(m.os,'pread',side_effect=lambda fd,n,p:real_pread(fd,n,p)+b'x')])
    invoke(baseline,want=False,patches=[patch.object(m.os,'get_inheritable',return_value=True)])
    for target in ['pread','fstat','dup']:
        invoke(baseline,want=False,patches=[patch.object(m.os,target,side_effect=OSError('private input detail'))])
    original_mark=m._mark
    calls=[0]
    def changed_mark(fd):
        value=original_mark(fd);calls[0]+=1
        return value if calls[0]==1 else value[:-1]+(value[-1]+1,)
    invoke(baseline,want=False,patches=[patch.object(m,'_mark',side_effect=changed_mark)])
    for interruption in [KeyboardInterrupt(),SystemExit(17)]:invoke(baseline,want=False,kind=interruption,patches=[patch.object(m.os,'pread',side_effect=interruption)])
    closed=[]
    def failed_close(fd):closed.append(fd);real_close(fd);raise OSError('private close detail')
    invoke(baseline,want=False,patches=[patch.object(m.os,'close',side_effect=failed_close)]);check('one close after failed close',len(closed)==1)
    primary=KeyboardInterrupt();closed.clear()
    invoke(baseline,want=False,kind=primary,patches=[patch.object(m.os,'pread',side_effect=primary),patch.object(m.os,'close',side_effect=failed_close)]);check('one close preserves primary',len(closed)==1)
    hidden=[];primary=KeyboardInterrupt()
    def leaked_dup(fd):hidden.append(real_dup(fd));raise primary
    try:invoke(baseline,want=False,kind=primary,patches=[patch.object(m.os,'dup',side_effect=leaked_dup)]);check('dup assignment residual only leaked one FD',len(hidden)==1 and stat.S_ISREG(real_stat(hidden[0]).st_mode))
    finally:
        for fd in hidden:real_close(fd)
    for kwargs in [dict(size=True,sha256=sha(baseline)),dict(size=len(baseline),sha256='0'*64),dict(size=len(baseline)+1,sha256=sha(baseline)),dict(size=len(baseline),sha256='A'*64)]:invoke(baseline,want=False,kwargs=kwargs)
    invoke(baseline,want=False,open_flags=os.O_RDWR)
    invoke(baseline,want=False,open_flags=os.O_WRONLY)
    invoke(baseline,want=False,mode=0o666)
    invoke(baseline,want=False,hardlink=True)
    invoke(baseline,want=False,patches=[patch.object(m.os,'geteuid',return_value=os.geteuid()+1)])
    for fd_value in [-1,True,1.5,2**31,'3']:
        with patch.object(m.os,'dup',wraps=real_dup) as called:
            try:m.verify(fd_value,size=len(baseline),sha256=sha(baseline))
            except m.ZipRefusal:pass
            else:raise AssertionError('I refuse invalid descriptor scalars.')
            check('descriptor scalar before dup '+repr(fd_value),called.call_count==0)
    read_fd,write_fd=os.pipe()
    try:
        try:m.verify(read_fd,size=len(baseline),sha256=sha(baseline))
        except m.ZipRefusal:pass
        else:raise AssertionError('I refuse a pipe before reading.')
        check('nonregular FD refused without blocking',True)
    finally:os.close(read_fd);os.close(write_fd)
    blocked=OSError('I forbid an unrelated interface.')
    path=root/'readonly.zip';path.write_bytes(baseline);fd=os.open(path,os.O_RDONLY)
    try:
        with ExitStack() as stack:
            for name in ['open','read','write','pwrite','lseek','system','fork','kill','mkdir','remove','rename']:
                if hasattr(m.os,name):stack.enter_context(patch.object(m.os,name,side_effect=blocked))
            stack.enter_context(patch('builtins.open',side_effect=blocked));stack.enter_context(patch.object(subprocess,'Popen',side_effect=blocked))
            result=m.verify(fd,size=len(baseline),sha256=sha(baseline))
        check('no named unrelated interface',result.files==1)
    finally:os.close(fd);path.unlink()
    check('production limits restored',{k:getattr(m,k) for k in expected}==expected)
    return expected


if __name__=='__main__':
    started=time.monotonic();report={'complete':False,'controls':controls,'version':sys.version,'optimized':bool(sys.flags.optimize),'sys_platform':sys.platform}
    try:
        report['production_limits']=run();report['fixture_control_count']=len(controls)
        if len(sys.argv)==4:
            reference=json.loads(Path(sys.argv[3]).read_bytes());archive=Path(sys.argv[2]);fd=os.open(archive,os.O_RDONLY);begin=time.monotonic()
            try:result=m.verify(fd,size=reference['archive_bytes'],sha256=reference['archive_sha256'])
            finally:os.close(fd)
            rows=[list(r[:3]) for r in result.members]
            check('actual original full member rows',rows==reference['rows'])
            check('actual original counts derived',len(rows)==reference['members'] and result.expanded_bytes==reference['expanded_bytes'])
            table=sha((json.dumps(rows,separators=(',',':'))+'\n').encode())
            check('actual original independent table',table==reference['member_table_sha256'])
            parents=set()
            for path,_,_ in reference['rows']:
                parts=path.split('/')
                for n in range(1,len(parts)):parents.add('/'.join(parts[:n]))
            check('actual file and explicit/implicit directory counts',result.files==reference['members'] and result.directories==0 and result.implicit_and_explicit_directories==len(parents))
            check('actual archive byte/pin echo',result.archive_bytes==reference['archive_bytes'] and result.archive_sha256==reference['archive_sha256'])
            check('actual own typed member table',result.member_table_sha256==sha((json.dumps(result.members,separators=(',',':'))+'\n').encode()))
            report['actual_scan']={'result':dataclasses.asdict(result),'seconds':time.monotonic()-begin,'reference_table_sha256':table}
        else:report['actual_scan']=None
        report.update(complete=True,count=len(controls),seconds=time.monotonic()-started,ru_maxrss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,rss_unit='KiB' if sys.platform=='linux' else 'bytes')
    finally:
        report['count']=len(controls);print(json.dumps(report,sort_keys=True,separators=(',',':')),flush=True)
