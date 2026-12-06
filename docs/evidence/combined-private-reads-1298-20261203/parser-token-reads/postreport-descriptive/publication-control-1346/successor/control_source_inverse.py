"""I reverse reviewed control edits before running my preceding source assertions."""
import ast
import hashlib
import json
from pathlib import Path

BASE=Path(__file__).resolve().parent
BASELINE='fc4dd1f4835349e99a0c061885cd44cdff8f9746'
BEFORE_SHA='664752bbf48b1a6c273cb3dad39415b939c1e989e9ca43ff3b280a39a167966d'
BEFORE_BLOB='dad946ffdbef3b617e025efcc37a5aba70251d42'


def require(value,message):
    if not value:raise ValueError('I refuse '+message)


def sha(raw):return hashlib.sha256(raw).hexdigest()


def definition_block(raw,name):
    tree=ast.parse(raw)
    found=[(index,node) for index,node in enumerate(tree.body)
        if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and node.name==name]
    require(len(found)==1,'a missing or nonunique integrated definition')
    index,node=found[0];require(not node.decorator_list,'an unexpected integrated decorator')
    lines=raw.splitlines(keepends=True);start=sum(map(len,lines[:node.lineno-1]))
    end=sum(map(len,lines[:tree.body[index+1].lineno-1])) if index+1<len(tree.body) else len(raw)
    return type(node).__name__,start,end,raw[start:end]


def restore_native(raw,*,delta=None):
    require(type(raw) is str,'non-text integrated native source')
    before=(BASE/'control-integration-before-native.py.txt').read_bytes()
    require(sha(before)==BEFORE_SHA,'changed integration baseline bytes')
    require(hashlib.sha1(b'blob '+str(len(before)).encode()+b'\0'+before).hexdigest()==BEFORE_BLOB,
        'changed integration baseline blob identity')
    if delta is None:delta=json.loads((BASE/'control-integration-source-delta.json').read_bytes())
    require(type(delta) is dict and set(delta)=={'kind','baseline_commit','baseline_git_blob','before_sha256','after_sha256','operations'} and
        delta['kind']=='exact_control_integration_source_delta' and delta['baseline_commit']==BASELINE and
        delta['baseline_git_blob']==BEFORE_BLOB and delta['before_sha256']==BEFORE_SHA,'a foreign integration source delta')
    require(sha(raw.encode())==delta['after_sha256'],'unreviewed integrated native source')
    operations=delta['operations']
    require(type(operations) is list and operations,'an empty integration delta')
    names=set()
    for item in reversed(operations):
        require(type(item) is dict and set(item)=={'name','node_type','before','after'} and
            all(type(v) is str for v in item.values()) and item['name'] and item['name'] not in names and item['after'],
            'an invalid or duplicate integration source edit')
        names.add(item['name'])
        kind,start,end,block=definition_block(raw,item['name'])
        require(kind==item['node_type'] and block==item['after'],'a mismatched integrated definition span')
        if item['before']:
            nodes=ast.parse(item['before']).body
            require(len(nodes)==1 and type(nodes[0]).__name__==kind and getattr(nodes[0],'name',None)==item['name'],
                'a mismatched preceding definition')
        raw=raw[:start]+item['before']+raw[end:]
    require(raw.encode()==before and sha(raw.encode())==BEFORE_SHA,'an inexact integrated source inverse')
    return raw
