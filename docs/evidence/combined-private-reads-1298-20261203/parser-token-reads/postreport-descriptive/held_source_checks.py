"""I compare reviewed source as data; I do not preprocess or interpret C."""
import ast
import hashlib
import json
import re
from pathlib import Path

BASE=Path(__file__).resolve().parent


def require(value,message):
    if not value:raise ValueError('I refuse '+message)


def sha(raw):return hashlib.sha256(raw).hexdigest()


def c_tokens(raw):
    require(type(raw) is str and raw.isascii(),'non-ASCII C source')
    require('\\\n' not in raw and '\\\r' not in raw and not any('??'+char in raw for char in "=/'()!<>-"),
        'an unmodeled C line splice or trigraph')
    out=[];index=0;line_start=True;directive=False
    while index<len(raw):
        char=raw[index]
        if char in ' \t\r\f\v':index+=1;continue
        if char=='\n':
            if directive:out.append('<PP-END>')
            directive=False;line_start=True;index+=1;continue
        if raw.startswith('//',index):
            end=raw.find('\n',index+2);index=len(raw) if end<0 else end;continue
        if raw.startswith('/*',index):
            end=raw.find('*/',index+2);require(end>=0,'an unterminated C comment')
            require(not directive or '\n' not in raw[index:end],'a multiline directive comment')
            index=end+2;continue
        if char in "\"'":
            end=index+1;units=0
            while end<len(raw) and raw[end]!=char:
                require(32<=ord(raw[end])<127,'an unterminated C literal')
                if raw[end]=='\\':
                    escape=re.match(r"\\(?:['\"?\\abfnrtv]|[0-7]{1,3}|x[0-9a-fA-F]+)",raw[end:])
                    require(escape is not None,'an unmodeled C literal escape')
                    end+=len(escape.group())
                else:end+=1
                units+=1
            require(end<len(raw) and raw[end]==char and (char!='\'' or units==1),'an unterminated or invalid C literal')
            out.append(raw[index:end+1]);index=end+1;line_start=False;continue
        if char=='#':
            require(line_start and not directive,'an embedded C preprocessor marker')
            directive=True;out.append('#');index+=1;line_start=False;continue
        token=re.match(r'[A-Za-z_][A-Za-z_0-9]*|[0-9]+(?:[uUlL]+)?|>>=|<<=|->|\+\+|--|&&|\|\||<=|>=|==|!=|\+=|-=|\*=|/=|%=|<<|>>|[{}()\[\];,.?:~!%^&*+\-/|<>=]',raw[index:])
        require(token is not None,'an unknown C token or line continuation')
        out.append(token.group());index+=len(token.group());line_start=False
    if directive:out.append('<PP-END>')
    return out


def token_sha(tokens):return sha(json.dumps(tokens,separators=(',',':')).encode('ascii'))


def function(tokens,name):
    positions=[index for index,token in enumerate(tokens[:-1]) if token==name and tokens[index+1]=='(']
    definitions=[]
    for start in positions:
        end=start+1;depth=0
        while end<len(tokens):
            if tokens[end]=='(':depth+=1
            elif tokens[end]==')':
                depth-=1
                if depth==0:break
            end+=1
        if end+1>=len(tokens) or tokens[end+1]!='{':continue
        brace=end+1;depth=1;end=brace+1
        while end<len(tokens) and depth:
            if tokens[end]=='{':depth+=1
            elif tokens[end]=='}':depth-=1
            end+=1
        require(depth==0,'an unterminated C definition')
        definitions.append(tokens[start:end])
    require(len(definitions)==1,'a missing or duplicate C definition '+name)
    return definitions[0]


def sequence(tokens,part):
    positions=[i for i in range(len(tokens)-len(part)+1) if tokens[i:i+len(part)]==part]
    require(len(positions)==1,'a missing or duplicate critical C sequence')
    return positions[0]


def check_c(raw,pins):
    tokens=c_tokens(raw)
    require(token_sha(tokens)==pins['c_token_sha256'],'changed reviewed C tokens')
    read=function(tokens,'read_byte');writer=function(tokens,'writer_run');main=function(tokens,'main')
    require(not any(token in ('poll','now_ns','deadline','POLLIN','POLLHUP') for token in read),'a C-local command read budget')
    require(not any(re.fullmatch(r'(?:setsid|setpgid|exec[a-z]*)',token) for token in tokens),'C session/group mutation or exec')
    default=sequence(writer,['action','.','sa_handler','=','SIG_DFL',';'])
    reset=sequence(writer,['sigaction','(','SIGALRM',',','&','action',',','NULL',')'])
    alarm=sequence(writer,['alarm','(','15',')']);ack=sequence(writer,['write_byte','(','ack',',',"'g'",')'])
    require(default<reset<alarm<ack,'reordered default alarm/ack')
    close_command=sequence(writer,['close','(','command',')',';']);close_ack=sequence(writer,['close','(','ack',')',';'])
    require(ack<close_command<close_ack<sequence(writer,['pause','(',')']),'reordered writer descriptors')
    sequence(main,['close','(','command','[','1',']',')',';','close','(','ack','[','0',']',')',';','close','(','STDIN_FILENO',')',';','writer_run','(','command','[','0',']',',','ack','[','1',']',')',';'])
    x=sequence(main,['read_byte','(','STDIN_FILENO',',',"'x'",')'])
    later=sequence(main,['uint64_t','after','=','later_ns','(','before',')',';'])
    printed=sequence(main,[',','before',',','after',')',';'])
    require(x<later<printed and main[x+6:x+12]==[';','before','=','now_ns','(',')'],'a changed exit clock boundary')
    sequence(function(tokens,'later_ns'),['attempt','<','1024'])
    sequence(function(tokens,'stop_owned_child'),['now_ns','(',')','+','UINT64_C','(','2000000000',')'])
    return dict(reviewed_c_tokens_checked=True,c_token_sha256=token_sha(tokens),native_semantics_established=False)


def native_prefix(raw,pins):
    require(raw.count('class HeldWriterUnresolved(')==1 and raw.count('def held_writer_control(')==1,
        'a missing or duplicate held marker')
    tree=ast.parse(raw);names=('HeldWriterUnresolved','held_writer_control')
    matches=[[node for node in tree.body if getattr(node,'name',None)==name] for name in names]
    require(all(len(nodes)==1 for nodes in matches),'a missing or duplicate held definition')
    first,last=matches[0][0],matches[1][0]
    require(isinstance(first,ast.ClassDef) and isinstance(last,ast.FunctionDef) and tree.body[-2:]==[first,last],
        'a nonexclusive held-definition tail')
    lines=raw.splitlines(keepends=True);offset=sum(map(len,lines[:first.lineno-1]));tail=raw[offset:]
    require(last.end_lineno==len(raw.rstrip('\n').splitlines()) and isinstance(last.body[-1],ast.Return),
        'code after the final held return')
    require(sha(tail.encode())==pins['native_tail_sha256'],'changed reviewed held tail')
    prefix=raw[:offset];require(prefix.endswith('\n\n\n'),'a changed held-tail separator')
    return prefix[:-2]


def pins():return json.loads((BASE/'held-gates-source-pins.json').read_text())
