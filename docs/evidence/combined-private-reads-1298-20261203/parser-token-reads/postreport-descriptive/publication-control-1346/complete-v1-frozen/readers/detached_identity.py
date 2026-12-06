"""I decode retained owned-parent zombie/adopted-writer and absence queries only."""
import importlib.util
from pathlib import Path
import re

BASE=Path(__file__).resolve().parent
_spec=importlib.util.spec_from_file_location('held_detached_identity',BASE/'identity.py')
identity=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(identity)
require,integer,exact=identity.require,identity.integer,identity.object_keys


def negative(row,*,state,token,ppid,path,label):
    exact(row,'pid clock before_ok after_ok before_ns after_ns first_bsd usage path second_bsd',label)
    require(type(token) in (tuple,list) and len(token)==4,'I refuse missing detached generation tokens')
    require(type(row['pid']) is int and row['pid']==token[0],'I refuse a foreign detached process PID')
    bracket=identity.clock_bracket(row,label)
    for name in ('first_bsd','second_bsd'):
        bsd=row[name];exact(bsd,'result errno expected_size pid ppid status start_seconds start_microseconds',label+' BSD')
        for key,value in bsd.items():integer(value,label+' BSD '+key)
        require(bsd['expected_size']==identity.BSD_BYTES,'I refuse an incompatible detached BSD ABI')
        if state=='zombie':
            require(bsd['result']==identity.BSD_BYTES and bsd['status']==identity.STATES['SZOMB'] and
                (bsd['pid'],bsd['start_seconds'],bsd['start_microseconds'])==tuple(token[:3]) and bsd['ppid']==ppid,
                'I refuse an unproved detached full-BSD zombie/generation/parent')
        else:
            require(state=='absent' and bsd['result']==0 and bsd['errno']==3 and
                all(bsd[key]==0 for key in ('pid','ppid','status','start_seconds','start_microseconds')),
                'I refuse unproved detached ESRCH absence')
    usage=row['usage'];exact(usage,'result errno start_absolute exit_absolute',label+' usage')
    integer(usage['result'],label+' usage result',-1);integer(usage['errno'],label+' usage errno')
    for key in ('start_absolute','exit_absolute'):
        integer(usage[key],label+' '+key);require(usage[key]<2**64,'I refuse an invalid detached Mach token')
    mach=usage['result']==0
    if mach:require(state=='zombie' and usage['start_absolute']==token[3],'I refuse a changed detached Mach generation')
    else:require(usage==dict(result=-1,errno=3,start_absolute=0,exit_absolute=0),'I refuse unexplained detached usage failure')
    item=row['path'];exact(item,'result errno capacity nul_terminated bytes_hex',label+' path')
    for key in ('result','errno','capacity'):integer(item[key],label+' path '+key)
    require(item['capacity']==identity.PATH_CAPACITY and item['nul_terminated'] is True,'I refuse an invalid detached path buffer')
    if item['result']==0:require(item['errno']==3 and item['bytes_hex']=='','I refuse unexplained detached path failure')
    else:
        encoded=item['bytes_hex'];require(state=='zombie' and type(encoded) is str and re.fullmatch(r'(?:[0-9a-f]{2})+',encoded) is not None,
            'I refuse an invalid detached path encoding')
        raw=bytes.fromhex(encoded);require(raw==path and item['result']==len(raw)<identity.PATH_CAPACITY,'I refuse changed detached executable bytes')
    return bracket,mach and item['result']>0


def collection(packet,context,parent_bracket,child_bracket,api_ok):
    before,after,start,end,_=identity.query_header(packet,**context,allowed_returncodes=(0,2))
    require(before<=start<=parent_bracket[0]<parent_bracket[1]<=child_bracket[0]<child_bracket[1]<=end<=after,
        'I refuse detached API reads outside collection brackets')
    require(context['helper_returncode']==(0 if api_ok else 2),'I refuse inconsistent detached helper returncode')


def decode_detached(packet,context,expected_generations):
    _,_,_,_,path=identity.query_header(packet,**context,allowed_returncodes=(0,2))
    require(set(expected_generations)=={'parent','child'} and expected_generations['parent'][0]==context['parent_pid'] and
        expected_generations['child'][0]==context['child_pid'],'I refuse foreign detached generation context')
    pb,ok=negative(packet['parent'],state='zombie',token=expected_generations['parent'],ppid=context['controller_pid'],path=path,label='detached parent')
    child,cb=identity.process_read(packet['child'],context['child_pid'],1,path,'adopted writer')
    require(child==tuple(expected_generations['child']),'I refuse a changed adopted writer generation')
    collection(packet,context,pb,cb,ok)
    return dict(kind='detached_parent_writer_data_only',parent_state='zombie',writer_state='live',
        parent_optional_apis_collected=ok,writer_generation=child,native_control_run_not_checked=True)


def decode_after_cleanup(packet,context,expected_generations):
    _,_,_,_,path=identity.query_header(packet,**context,allowed_returncodes=(0,2))
    require(expected_generations['parent'][0]==context['parent_pid'] and expected_generations['child'][0]==context['child_pid'],
        'I refuse foreign absence generation context')
    pb,_=negative(packet['parent'],state='absent',token=expected_generations['parent'],ppid=context['controller_pid'],path=path,label='reaped parent')
    first=packet['child']['first_bsd'];state='zombie' if first['result']==identity.BSD_BYTES and first['status']==identity.STATES['SZOMB'] else 'absent'
    cb,_=negative(packet['child'],state=state,token=expected_generations['child'],ppid=1,path=path,label='cleanup writer')
    # Mixed SZOMB/ESRCH packets deliberately refuse; I never silently retry them.
    collection(packet,context,pb,cb,False)
    return dict(kind='held_cleanup_query_data_only',state='writer_zombie' if state=='zombie' else 'absent',
        native_control_run_not_checked=True)
