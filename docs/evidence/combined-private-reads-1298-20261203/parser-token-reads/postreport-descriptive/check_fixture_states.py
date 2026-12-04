"""I check negative-state and death-bound data, without native execution."""
import copy
import importlib.util
import json
from pathlib import Path
import re

base = Path(__file__).resolve().parent


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, base / filename)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


f = load("fixture_boundary_checks", "fixture_checks.py")
m = f.identity
golden = load("identity_golden_fixture", "check_identity.py")
results = []


def equal(left, right):
    if left != right:
        raise RuntimeError(repr(left) + " != " + repr(right))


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


def negative(state, missing_usage=False, missing_path=False):
    q, context = golden.fixture()
    expected = m.validate_query(q, **context)["generations"]
    for name in ("first_bsd", "second_bsd"):
        row = q["child"][name]
        if state == "zombie":
            row["status"] = 5
        else:
            row.update(result=0, errno=3, pid=0, ppid=0, status=0,
                       start_seconds=0, start_microseconds=0)
    if state == "absent" or missing_usage:
        q["child"]["usage"] = dict(result=-1, errno=3, start_absolute=0, exit_absolute=0)
    else:
        q["child"]["usage"]["exit_absolute"] = 2**63 + 999
    if state == "absent" or missing_path:
        q["child"]["path"] = dict(result=0, errno=3, capacity=4096,
                                  nul_terminated=True, bytes_hex="")
    context["helper_returncode"] = 2 if state == "absent" or missing_usage or missing_path else 0
    return q, context, expected


def decode(state, change=None, missing_usage=False, missing_path=False):
    packet, context, expected = negative(state, missing_usage, missing_path)
    if change:
        change(packet, context, expected)
    return m.decode_unlive(packet, state=state, expected_generations=expected, **context)


def death_fixture():
    packet, context = golden.fixture()
    for obj in [packet, packet["parent"], packet["child"]]:
        for key in ("before_ns", "after_ns"):
            obj[key] *= 1_000_000
    for key in ("outer_start_ns", "outer_end_ns"):
        context[key] *= 1_000_000
    expected = m.validate_query(packet, **context)["generations"]
    return dict(sample_start_ns=900_000_000, sample_end_ns=1_400_000_000,
        mid_packet=packet, mid_context=context, expected_generations=expected,
        ready=dict(event="owned-ready", kind="alarm", nonfatal_fixture=False,
                   parent=200, controller=100, child=300),
        arm=dict(event="owned-command", command="z", valid=True, reaped=False,
                 clock="CLOCK_MONOTONIC", before_ns=1_050_000_000, after_ns=1_060_000_000),
        note=dict(event="owned-exit-note", valid=True, child=300, event_pid=300,
                  event_filter=-5, count=1, flags=0, fflags=0x80000000,
                  last_no_event_ns=1_160_000_000, clock="CLOCK_MONOTONIC",
                  before_ns=1_170_000_000, after_ns=1_180_000_000),
        reap=dict(event="owned-command", command="r", valid=True, reaped=True,
                  clock="CLOCK_MONOTONIC", before_ns=1_500_000_000,
                  after_ns=1_510_000_000, wait_status=14))


def mutate_death(path, value):
    data = death_fixture()
    target = data
    keys = path.split(".")
    for key in keys[:-1]:
        target = target[key]
    target[keys[-1]] = value
    return f.death_bound(**data)


def shift_query(packet, context, delta):
    for obj in [packet, packet["parent"], packet["child"]]:
        for key in ("before_ns", "after_ns"):
            obj[key] += delta
    for key in ("outer_start_ns", "outer_end_ns"):
        context[key] += delta


def lifecycle_fixture():
    pre,pc=golden.fixture();shift_query(pre,pc,-500)
    zombie,zc,_=negative('zombie');zombie['helper_pid']=zc['helper_pid']=401
    absent,ac,_=negative('absent');absent['helper_pid']=ac['helper_pid']=402
    shift_query(absent,ac,500)
    return dict(pre_packet=pre,pre_context=pc,zombie_packet=zombie,zombie_context=zc,
        absent_packet=absent,absent_context=ac,
        ready=dict(event='owned-ready',kind='live',nonfatal_fixture=False,parent=200,controller=100,child=300),
        request_exit=dict(event='owned-command',command='x',valid=True,reaped=False,
                          clock='CLOCK_MONOTONIC',before_ns=600,after_ns=900),
        note=dict(event='owned-exit-note',valid=True,child=300,event_pid=300,event_filter=-5,
                  count=1,flags=0,fflags=0x80000000,last_no_event_ns=650,
                  clock='CLOCK_MONOTONIC',before_ns=700,after_ns=800),
        reap=dict(event='owned-command',command='r',valid=True,reaped=True,wait_status=0,
                  clock='CLOCK_MONOTONIC',before_ns=1100,after_ns=1200),
        finished=dict(event='owned-finished',valid=True,forced_cleanup=False,reaped=True,wait_status=0),
        fixture_returncode=0,finish_request_ns=1600,fixture_terminal_ns=1700)


def lifecycle_change(path,value):
    data=lifecycle_fixture();target=data;keys=path.split('.')
    for key in keys[:-1]:target=target[key]
    target[keys[-1]]=value
    return f.bind_negative_lifecycle(**data)


def main():
    for usage_missing in (False, True):
        for path_missing in (False, True):
            check("zombie with optional API failures " + str((usage_missing, path_missing)),
                  lambda u=usage_missing, p=path_missing: equal(
                      decode("zombie", missing_usage=u, missing_path=p), {
                          "kind": "negative_identity_data_only", "state": "zombie",
                          "bsd_generation_matched": True, "mach_start_verified": not u,
                          "owner_reap_not_checked": True, "descriptive_raw_report_valid": False}))
    check("two ESRCH reads establish absence only", lambda: equal(decode("absent"), {
        "kind": "negative_identity_data_only", "state": "absent",
        "bsd_generation_matched": False, "mach_start_verified": False,
        "owner_reap_not_checked": True, "descriptive_raw_report_valid": False}))
    def live_rejects_zombie():
        q,c,_=negative("zombie");m.validate_query(q,**c)
    check("live validator still refuses zombie despite helper exit0",live_rejects_zombie,"zombie, stopped")
    for state in ("zombie", "absent"):
        check("helper exit alone never proves " + state, lambda state=state: decode(state,
            lambda q,c,e:q['child']['first_bsd'].update(result=135)),
            "full-BSD zombie" if state == "zombie" else "ESRCH absence")
        check("negative parent generation must match " + state, lambda state=state: decode(state,
            lambda q,c,e:q['parent']['usage'].update(start_absolute=7)),"negative-query parent generation")
        check("negative foreign query owner refuses " + state, lambda state=state: decode(state,
            lambda q,c,e:q.update(helper_ppid=101)),"foreign identity helper owner")
        check("negative typed BSD return " + state, lambda state=state: decode(state,
            lambda q,c,e:q['child']['second_bsd'].update(result=True)),"invalid negative BSD")
        check("negative clock failure refuses " + state, lambda state=state: decode(state,
            lambda q,c,e:q['child'].update(after_ok=False)),"failed or foreign negative child clock")
    check("coherent changed zombie BSD generation refuses", lambda:decode("zombie",
        lambda q,c,e:[q['child'][k].update(start_seconds=999) for k in ('first_bsd','second_bsd')]),
        "changed or foreign zombie generation")
    check("changed zombie Mach generation refuses", lambda:decode("zombie",
        lambda q,c,e:q['child']['usage'].update(start_absolute=7)),"changed zombie Mach generation")
    check("live process cannot masquerade as zombie", lambda:decode("zombie",
        lambda q,c,e:[q['child'][k].update(status=2) for k in ('first_bsd','second_bsd')]),"full-BSD zombie")
    check("wrong zombie parent refuses",lambda:decode("zombie",
        lambda q,c,e:q['child']['first_bsd'].update(ppid=201)),"foreign zombie generation")
    check("wrong negative ABI refuses",lambda:decode("absent",
        lambda q,c,e:q['child']['first_bsd'].update(expected_size=1)),"negative BSD ABI")
    check("new or reused PID is not absence",lambda:decode("absent",
        lambda q,c,e:q['child']['first_bsd'].update(result=136,pid=300,status=2)),"ESRCH absence")
    check("EPERM is not absence",lambda:decode("absent",
        lambda q,c,e:q['child']['first_bsd'].update(errno=1)),"ESRCH absence")
    check("present usage contradicts absence",lambda:decode("absent",
        lambda q,c,e:q['child']['usage'].update(result=0,errno=0,start_absolute=e['child'][3])),
        "present absent process")
    check("EPERM usage is not expected ESRCH",lambda:decode("absent",
        lambda q,c,e:q['child']['usage'].update(errno=1)),"negative usage failure")
    check("EPERM path is not expected ESRCH",lambda:decode("absent",
        lambda q,c,e:q['child']['path'].update(errno=1)),"negative path failure")
    check("opaque token overflow refuses",lambda:decode("zombie",
        lambda q,c,e:q['child']['usage'].update(exit_absolute=2**64)),"negative opaque token")
    check("inconsistent helper2 for all APIs successful zombie refuses",lambda:decode("zombie",
        lambda q,c,e:c.update(helper_returncode=2)),"inconsistent negative helper exit")
    check("inconsistent helper0 for absent process refuses",lambda:decode("absent",
        lambda q,c,e:c.update(helper_returncode=0)),"inconsistent negative helper exit")
    check("changed negative child expected PID refuses",lambda:decode("zombie",
        lambda q,c,e:e.update(child=(301,*e['child'][1:]))),"wrong negative expected child pid")
    check("missing negative-generation pair refuses",lambda:decode("zombie",
        lambda q,c,e:e.pop('parent')),"missing negative expected-generation pair")
    check("negative absence does not grant stack or reap acceptance",lambda:equal(
        [decode('absent')[k] for k in ('owner_reap_not_checked','descriptive_raw_report_valid')],[True,False]))
    check("live mid-query and later exit bound death inside outer sample",lambda:equal(
        f.death_bound(**death_fixture()),{
            'kind':'death_bound_data_only','live_query_outer_bracket_ns':[999_000_000,1_041_000_000],
            'dead_by_monotonic_ns':1_180_000_000,'death_inside_outer_sample_bracket':True,
            'native_control_run_not_checked':True,'descriptive_raw_report_valid':False}))
    for path,value,reason in (
        ('ready.nonfatal_fixture',True,'non-default alarm'),
        ('ready.parent',201,'foreign ready identity'),
        ('ready.controller',True,'invalid ready controller'),
        ('arm.command','g','unacknowledged control timer'),
        ('arm.valid',False,'unacknowledged control timer'),
        ('note.event_pid',301,'foreign or erroneous native exit event'),
        ('note.event_filter',-4,'foreign or erroneous native exit event'),
        ('note.count',True,'invalid exit note count'),
        ('note.flags',0x4000,'foreign or erroneous native exit event'),
        ('note.fflags',0,'foreign or erroneous native exit event'),
        ('note.last_no_event_ns',1_170_000_001,'impossible no-event'),
        ('note.after_ns',1_400_000_000,'out-of-window control death'),
        ('arm.before_ns',1_040_000_000,'out-of-window control death'),
        ('sample_start_ns',999_000_000,'out-of-window control death'),
        ('reap.reaped',False,'unproved owner reap'),
        ('reap.before_ns',1_399_999_999,'reap preceding'),
        ('reap.wait_status',9,'without default SIGALRM'),
        ('reap.wait_status',0,'without default SIGALRM'),
        ('note.clock','MACH_ABSOLUTE_TIME','foreign exit note clock'),
        ('mid_packet.child.first_bsd.status',5,'zombie, stopped'),
    ):
        check("death boundary refuses " + path + str(value),
              lambda path=path,value=value:mutate_death(path,value),reason)
    check("last no-event is not used as death lower bound",lambda:equal(
        mutate_death('note.last_no_event_ns',0)['death_inside_outer_sample_bracket'],True))
    check("mid-window pre-generations cannot be omitted",lambda:mutate_death(
        'expected_generations',None),'missing mid-window expected-generation pair')
    check("mid-window context cannot be omitted",lambda:mutate_death(
        'mid_context',None),'incomplete mid-window context')
    check('complete negative lifecycle data bind',lambda:equal(f.bind_negative_lifecycle(**lifecycle_fixture()),{
        'kind':'negative_lifecycle_data_only','negative_data_bound':True,
        'native_control_run_not_checked':True,'descriptive_raw_report_valid':False}))
    for path,value,reason in (
        ('zombie_context.parent_pid',201,'changed lifecycle ownership'),
        ('absent_context.executable',b'/wrong','changed lifecycle ownership'),
        ('pre_context',None,'missing lifecycle contexts'),
        ('ready.kind','alarm','wrong lifecycle fixture kind'),
        ('ready.child',301,'foreign lifecycle ready identity'),
        ('request_exit.reaped',True,'unproved owned exit request'),
        ('request_exit.after_ns',799,'misordered lifecycle evidence'),
        ('note.event_pid',301,'foreign or invalid lifecycle event'),
        ('note.fflags',0,'foreign or invalid lifecycle event'),
        ('note.last_no_event_ns',701,'foreign or invalid lifecycle event'),
        ('note.clock','MACH_ABSOLUTE_TIME','foreign lifecycle exit note clock'),
        ('reap.wait_status',14,'nonzero lifecycle child exit'),
        ('reap.reaped',False,'unproved lifecycle owner reap'),
        ('finished.wait_status',1,'unclean owned fixture finish'),
        ('finished.forced_cleanup',True,'unclean owned fixture finish'),
        ('finished.reaped',False,'unclean owned fixture finish'),
        ('finished.valid',False,'unclean owned fixture finish'),
        ('fixture_returncode',1,'unclean owned fixture finish'),
        ('fixture_returncode',False,'invalid fixture returncode'),
        ('finish_request_ns',1540,'misordered lifecycle evidence'),
        ('fixture_terminal_ns',1600,'misordered lifecycle evidence'),
    ):
        check('lifecycle bind refuses '+path+str(value),lambda path=path,value=value:lifecycle_change(path,value),reason)
    def stale_query(role,delta):
        data=lifecycle_fixture();shift_query(data[role+'_packet'],data[role+'_context'],delta)
        f.bind_negative_lifecycle(**data)
    check('coherent stale zombie query preceding exit refuses',lambda:stale_query('zombie',-500),'misordered lifecycle evidence')
    check('coherent zombie query after reap refuses',lambda:stale_query('zombie',500),'misordered lifecycle evidence')
    check('coherent absence query before owner reap refuses',lambda:stale_query('absent',-500),'misordered lifecycle evidence')
    def reused_helper():
        data=lifecycle_fixture()
        data['absent_packet']['helper_pid']=data['absent_context']['helper_pid']=401
        f.bind_negative_lifecycle(**data)
    check('reused lifecycle helper identity refuses',reused_helper,'reused lifecycle helper identities')
    def alarm_finish(change=None,returncode=0):
        row=dict(event='owned-finished',valid=True,forced_cleanup=False,reaped=True,wait_status=14)
        if change:row.update(change)
        f.clean_finish(row,returncode,14)
    check('alarm clean finish requires actual SIGALRM status',alarm_finish)
    for status in (0,9):
        check('wrong alarm finish status '+str(status),lambda status=status:alarm_finish({'wait_status':status}),
              'unclean owned fixture finish')
    check('forced alarm cleanup refuses',lambda:alarm_finish({'forced_cleanup':True}),'unclean owned fixture finish')
    check('failed alarm fixture exit refuses',lambda:alarm_finish(returncode=1),'unclean owned fixture finish')
    def source_guards():
        source=(base/'owned_fixture.c').read_text()
        plain=re.sub(r'/\*.*?\*/|//[^\n]*','',source,flags=re.S)
        equal(re.findall(r'waitpid\s*\([^;]+',plain),['waitpid(child, status, WNOHANG)'])
        for required in ("signal(SIGCHLD, SIG_DFL)", "setitimer(ITIMER_REAL, &timer, NULL)",
                         "struct itimerval timer = {{0, 0}, {0, 100000}}",
                         "if (alarm_seen && alarm_requested)", "byte_write(commands[1], 'a')",
                         "*last_no_event = probe_after", "kill(child, SIGKILL)"):
            equal(required in plain,True)
        child_run=plain.split('static void child_run(',1)[1].split('static int exit_note(',1)[0]
        equal(re.findall(r'\b(alarm|setitimer)\s*\(',child_run),[])
        equal('ESRCH == 3' in (base/'query_identity.c').read_text(),True)
        # I use a string-masked brace scan to check the complete spin and
        # cleanup branches, rather than a slice that excludes the timer.
        masked=re.sub(r'"(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\'',
                      lambda match:' '*len(match.group()),plain)
        def block(marker,within=None):
            start=plain.index(marker) if within is None else plain.index(marker,*within)
            opened=masked.index('{',start);depth=0
            for position in range(opened,len(masked)):
                if masked[position]=='{':depth+=1
                if masked[position]=='}':
                    depth-=1
                    if not depth:return (opened,position+1)
            raise RuntimeError('unclosed C block')
        spin=block('void nl_owned_identity_spin(')
        timer=block("if (got == 1 && value == 'z' && timed && !armed)",spin)
        equal(len(re.findall(r'\bsetitimer\s*\(',masked)),1)
        equal(len(re.findall(r'\bsetitimer\s*\(',masked[timer[0]:timer[1]])),1)
        equal(re.findall(r'\balarm\s*\(',masked),[])
        cleanup=block('if (!reaped)')
        kill_branch=block('if (!exited) { forced = true;',cleanup)
        equal(len(re.findall(r'\bkill\s*\(',masked)),1)
        equal(len(re.findall(r'\bkill\s*\(',masked[kill_branch[0]:kill_branch[1]])),1)
        equal('sigprocmask(SIG_SETMASK, &empty_mask, NULL)' in child_run,True)
        equal(child_run.index('sigprocmask(')<child_run.index('sigaction(SIGALRM'),True)
        spin_source=plain[spin[0]:spin[1]]
        equal('nonfatal && armed && !alarm_requested' in spin_source,True)
        equal('alarm_requested = false;' in spin_source,True)
        equal('armed && !handler_acked' in plain,True)
        equal('alarm_seen = 0;' in plain,True)
    check("fixture timer, requested acknowledgments and bounded-reap source guards",source_guards)
    print(json.dumps({'kind':'fixture_state_source_data_controls','passed':len(results),
                      'native_execution':False,'controls':results},indent=2))


if __name__ == '__main__':
    main()
