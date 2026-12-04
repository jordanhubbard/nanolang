"""I exercise identity packet data without executing a native helper."""
import ast
import copy
import importlib.util
import json
from pathlib import Path
import re

base = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("identity_data_boundary", base / "identity.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
results = []
EXE = b"/private/retained/bin/nanoc_c"


def check(name, fn, message=None):
    try:
        fn()
    except m.Refusal as error:
        if message is None or message not in str(error):
            raise RuntimeError(name + ": unexpected " + str(error)) from error
    else:
        if message is not None:
            raise RuntimeError(name + ": missing refusal")
    results.append({"name": name, "passed": True})


def equal(left, right):
    if left != right:
        raise RuntimeError(repr(left) + " != " + repr(right))


def process(pid, ppid, start):
    bsd = dict(result=136, errno=0, expected_size=136, pid=pid, ppid=ppid,
               status=2, start_seconds=12345 + pid, start_microseconds=123)
    return dict(pid=pid, clock="CLOCK_MONOTONIC", before_ok=True, after_ok=True,
                before_ns=start, after_ns=start+10, first_bsd=bsd,
                second_bsd=copy.deepcopy(bsd),
                usage=dict(result=0, errno=0, start_absolute=2**63+pid, exit_absolute=0),
                path=dict(result=len(EXE), errno=0, capacity=4096,
                          nul_terminated=True, bytes_hex=EXE.hex()))


def fixture():
    packet = dict(kind="raw_darwin_parent_child_identity", clock="CLOCK_MONOTONIC",
                  helper_pid=400, helper_ppid=100, before_ok=True, after_ok=True,
                  before_ns=1000, after_ns=1040,
                  state_constants=dict(SRUN=2, SSLEEP=3, SZOMB=5, SSTOP=4),
                  parent=process(200,100,1010), child=process(300,200,1020))
    context = dict(controller_pid=100, parent_pid=200, child_pid=300, helper_pid=400,
                   executable=EXE, outer_start_ns=999, outer_end_ns=1041, helper_returncode=0)
    return packet, context


def changed(path, value, context_path=None):
    packet, context = fixture()
    target = context if context_path else packet
    keys = (context_path or path).split(".")
    for key in keys[:-1]:
        target = target[key]
    target[keys[-1]] = value
    return m.validate_query(packet, **context)


def main():
    packet, context = fixture()
    positive = m.validate_query(packet, **context)
    check("valid raw query data only", lambda: equal(positive, {
        "kind":"identity_data_only", "generations":{
            "parent":(200,12545,123,2**63+200), "child":(300,12645,123,2**63+300)},
        "outer_bracket_ns":[999,1041], "descriptive_raw_report_valid":False}))
    check("opaque Mach token never compared to monotonic ns", lambda: changed("child.usage.start_absolute", 7))
    check("live state may transition", lambda: changed("child.second_bsd.status", 3))
    wire = json.dumps(packet).encode()+b"\n"
    check("exact helper document parses", lambda: equal(m.parse_query(wire), packet))
    check("missing newline refuses", lambda: m.parse_query(wire[:-1]), "incomplete")
    check("extra document refuses", lambda: m.parse_query(wire+wire), "incomplete")
    check("oversized document refuses", lambda: m.parse_query(b'x'*m.MAX_QUERY_BYTES+b'\n'), "oversized")
    check("invalid UTF8 refuses", lambda: m.parse_query(b'\xff\n'), "malformed")
    check("duplicate key refuses", lambda: m.parse_query(b'{"pid":1,"pid":2}\n'), "duplicate JSON")
    check("nonfinite JSON refuses", lambda: m.parse_query(b'{"pid":NaN}\n'), "nonfinite")
    check("failed native helper refuses", lambda: changed('',2,'helper_returncode'), "failed identity helper")
    check("foreign helper owner refuses", lambda: changed('helper_ppid',101), "foreign identity helper owner")
    check("foreign helper pid refuses", lambda: changed('helper_pid',401), "foreign identity helper owner")
    check("foreign helper kind refuses", lambda: changed('kind','other'), "foreign identity helper kind")
    check("wrong native state constants refuse", lambda: changed('state_constants.SZOMB',2), "native state constants")
    check("bool state constant refuses", lambda: changed('state_constants.SRUN',True), "native state constants")
    for path, value, reason in (
        ('child.first_bsd.result',135,'short or incompatible'),
        ('child.second_bsd.result',0,'short or incompatible'),
        ('child.first_bsd.expected_size',1,'short or incompatible'),
        ('child.first_bsd.pid',301,'parent chain'),
        ('child.first_bsd.ppid',201,'parent chain'),
        ('parent.second_bsd.ppid',101,'parent chain'),
        ('child.first_bsd.status',5,'zombie, stopped'),
        ('child.second_bsd.status',4,'zombie, stopped'),
        ('child.first_bsd.status',6,'zombie, stopped'),
        ('child.second_bsd.start_microseconds',124,'generation change'),
        ('child.second_bsd.start_seconds',12646,'generation change'),
        ('child.first_bsd.start_microseconds',1000000,'invalid child first BSD generation'),
        ('child.first_bsd.start_seconds',0,'invalid child first BSD generation'),
        ('child.usage.result',-1,'failed usage read'),
        ('child.usage.start_absolute',0,'invalid opaque start'),
        ('child.usage.start_absolute',2**64,'invalid opaque generation'),
        ('child.usage.exit_absolute',1,'exited or invalid opaque generation'),
        ('child.path.result',0,'failed or truncated path'),
        ('child.path.result',len(EXE)+1,'failed or truncated path'),
        ('child.path.capacity',4095,'failed or truncated path'),
        ('child.path.nul_terminated',False,'failed or truncated path'),
        ('child.path.bytes_hex','nothex','noncanonical path'),
        ('child.path.bytes_hex',EXE.hex().upper(),'noncanonical path'),
        ('child.path.bytes_hex',b'/wrong/path'.hex(),'failed or truncated path'),
        ('child.before_ok',False,'failed or foreign child clock'),
        ('child.clock','MACH_ABSOLUTE_TIME','failed or foreign child clock'),
        ('child.after_ns',1020,'reversed or empty child bracket'),
        ('child.before_ns',1019,'outside their collection brackets'),
        ('after_ns',1029,'outside their collection brackets'),
        ('before_ns',1011,'outside their collection brackets'),
    ):
        check("refuse " + path + str(value), lambda path=path,value=value: changed(path,value), reason)
    def coherent_short():
        q,c=fixture()
        for role in ('parent','child'):
            for key in ('first_bsd','second_bsd'):
                q[role][key].update(result=1,expected_size=1)
        m.validate_query(q,**c)
    check("coherent short reads cannot redefine ABI", coherent_short, "short or incompatible")
    def wrong_path():
        q,c=fixture(); q['child']['path'].update(result=11,bytes_hex=b'/wrong/path'.hex())
        m.validate_query(q,**c)
    check("coherent wrong executable path refuses", wrong_path, "wrong retained executable path")
    def generation(role, index):
        q,c=fixture(); tokens=copy.deepcopy(positive['generations'])
        tokens[role]=list(tokens[role]);tokens[role][index]+=1
        m.validate_query(q,**c,expected_generations=tokens)
    for role in ('parent','child'):
        for index in range(4):
            check("changed expected generation " + role + str(index),
                  lambda role=role,index=index:generation(role,index), "changed " + role + " generation")
    check("same generations across helper processes allowed", lambda: m.validate_query(packet,**context,
          expected_generations=positive['generations']))
    for path in ('helper_pid','helper_ppid','before_ns','child.pid','child.first_bsd.pid',
                 'child.first_bsd.start_seconds','child.usage.start_absolute','child.path.result'):
        check("bool-as-int refuses " + path, lambda path=path: changed(path,True), "invalid")
    check("nonabsolute context path refuses", lambda: changed('',b'relative','executable'), "non-absolute")
    check("ambiguous parent/child refuses", lambda: changed('',200,'child_pid'), "ambiguous owned")
    check("boolean helper exit refuses", lambda: changed('',False,'helper_returncode'), "invalid helper returncode")
    check("collection starts before outer bracket refuses", lambda: changed('',1001,'outer_start_ns'), "outside their collection")
    check("non-normalized path context refuses", lambda: changed('',b'/private/retained/../retained/bin/nanoc_c','executable'), "non-normalized")
    check("equal whole-query timestamps refuse", lambda: changed('after_ns',1000), "empty query bracket")
    check("equal per-process timestamps refuse", lambda: changed('parent.after_ns',1010), "empty parent bracket")
    def maximum_paths():
        q,c=fixture();path=b'/'+b'a'*4094;c['executable']=path
        for role in ('parent','child'):q[role]['path'].update(result=len(path),bytes_hex=path.hex())
        packed=json.dumps(q).encode()+b'\n'
        m.validate_query(m.parse_query(packed),**c)
    check("two maximum legal path reads fit document bound",maximum_paths)
    def pair_fixture():
        pre,pre_context=fixture();post,post_context=fixture()
        post['helper_pid']=post_context['helper_pid']=401
        for key in ('before_ns','after_ns'):post[key]+=500
        for role in ('parent','child'):
            for key in ('before_ns','after_ns'):post[role][key]+=500
        for key in ('outer_start_ns','outer_end_ns'):post_context[key]+=500
        return pre,post,pre_context,post_context
    def pair(change=None):
        pre,post,pre_context,post_context=pair_fixture()
        if change:change(pre,post,pre_context,post_context)
        return m.validate_pair(pre,post,pre_context=pre_context,post_context=post_context,
                               sample_start_ns=1100,sample_end_ns=1400)
    check("paired live generations and sample contained",lambda: equal(pair()['descriptive_raw_report_valid'],False))
    check("paired child opaque generation mismatch refuses",lambda:pair(
        lambda pre,post,pc,qc:post['child']['usage'].update(start_absolute=7)),"changed child generation")
    check("paired parent opaque generation mismatch refuses",lambda:pair(
        lambda pre,post,pc,qc:post['parent']['usage'].update(start_absolute=7)),"changed parent generation")
    check("paired context change refuses",lambda:pair(
        lambda pre,post,pc,qc:qc.update(controller_pid=101)),"changed paired identity context")
    check("paired omission refuses",lambda:pair(
        lambda pre,post,pc,qc:qc.pop('outer_start_ns')),"incomplete paired identity contexts")
    def reversed_pair():
        pre,post,pc,qc=pair_fixture()
        m.validate_pair(post,pre,pre_context=qc,post_context=pc,sample_start_ns=1100,sample_end_ns=1400)
    check("reversed paired snapshots refuse",reversed_pair,"outside paired identity brackets")
    def overlap_sample(start,end):
        pre,post,pc,qc=pair_fixture()
        m.validate_pair(pre,post,pre_context=pc,post_context=qc,sample_start_ns=start,sample_end_ns=end)
    check("sample starts before completed pre-query refuses",lambda:overlap_sample(1040,1400),"outside paired identity brackets")
    check("sample ends after post-query starts refuses",lambda:overlap_sample(1100,1500),"outside paired identity brackets")
    def source_fields():
        text=(base/'query_identity.c').read_text()
        literals=re.findall(r'"(?:[^"\\]|\\.)*"',text)
        keys=set(re.findall(r'"([a-zA-Z_]+)":',''.join(ast.literal_eval(x) for x in literals)))
        def fixture_keys(value):
            found=set()
            if isinstance(value,dict):
                found.update(value)
                for child in value.values():found.update(fixture_keys(child))
            return found
        equal(keys,fixture_keys(packet))
        equal(re.findall(r'\b(proc_pidinfo|proc_pid_rusage|proc_pidpath)\s*\(',text),
              ['proc_pidinfo','proc_pid_rusage','proc_pidpath','proc_pidinfo'])
        equal(re.findall(r'\b(kill|waitpid|wait|ptrace|task_suspend|task_resume)\s*\(',text),[])
        uncommented=re.sub(r'/\*.*?\*/|//[^\n]*','',text,flags=re.S)
        for call in ('proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, &first, sizeof first)',
                     'proc_pid_rusage(pid, RUSAGE_INFO_V0, (rusage_info_t *)&usage)',
                     'proc_pidpath(pid, path, sizeof path)',
                     'proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, &second, sizeof second)'):
            equal(uncommented.count(call),1)
        for pin in ('sizeof(struct proc_bsdinfo) == 136','PROC_PIDPATHINFO_MAXSIZE == 4096',
                    'SRUN == 2 && SSLEEP == 3 && SZOMB == 5 && SSTOP == 4'):
            equal(pin in text,True)
    check("native query source schema, four-API order, ABI pins and no mutation APIs",source_fields)
    def post_call_pin():
        tree=ast.parse((base/'identity.py').read_text())
        fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='validate_pair')
        calls=[n for n in ast.walk(fn) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='validate_query']
        equal(len(calls),2)
        post=next(n for n in calls if any(k.arg=='expected_generations' for k in n.keywords))
        equal(ast.dump(post.args[0]),ast.dump(ast.Name(id='post_packet',ctx=ast.Load())))
        keyword=next(k for k in post.keywords if k.arg=='expected_generations')
        equal(ast.unparse(keyword.value),'pre[\'generations\']')
    check("paired wrapper cannot omit pre-generations from post call",post_call_pin)
    print(json.dumps({'kind':'identity_source_data_controls','passed':len(results),
                      'native_product_execution':False,'controls':results},indent=2))


if __name__ == '__main__':
    main()
