"""I check native-control data only; I grant no product observation."""
import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location("fixture_identity", Path(__file__).with_name("identity.py"))
identity = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(identity)
require, integer, Refusal = identity.require, identity.integer, identity.Refusal


def fixture_bracket(row, label):
    require(type(row) is dict and row.get("clock") == "CLOCK_MONOTONIC",
            "I refuse a foreign " + label + " clock")
    before = integer(row.get("before_ns"), label + " start")
    after = integer(row.get("after_ns"), label + " end")
    require(before < after, "I refuse an empty or reversed " + label + " bracket")
    return before, after


def death_bound(*, sample_start_ns, sample_end_ns, mid_packet, mid_context,
                expected_generations, ready, arm, note, reap):
    """I bound death by an actual live BSD read and a later exit notification.

    A no-event kqueue probe is not a proof of liveness. I retain it as an
    event-delivery observation only, never as the lower bound on death.
    """
    sample_start = integer(sample_start_ns, "control sample start")
    sample_end = integer(sample_end_ns, "control sample end")
    require(sample_start < sample_end, "I refuse an empty control sample")
    require(type(mid_context) is dict and set(mid_context) == {
            "controller_pid", "parent_pid", "child_pid", "helper_pid", "executable",
            "outer_start_ns", "outer_end_ns", "helper_returncode"},
            "I refuse an incomplete mid-window context")
    require(type(expected_generations) is dict and set(expected_generations) == {"parent", "child"},
            "I refuse a missing mid-window expected-generation pair")
    live = identity.validate_query(mid_packet, **mid_context,
                                   expected_generations=expected_generations)
    require(type(ready) is dict and ready.get("event") == "owned-ready" and
            ready.get("kind") == "alarm" and ready.get("nonfatal_fixture") is False,
            "I refuse a non-default alarm fixture")
    for label, key in (("parent", "parent_pid"), ("controller", "controller_pid"), ("child", "child_pid")):
        integer(ready.get(label), "ready " + label, 1)
        require(ready[label] == mid_context[key], "I refuse a foreign ready identity")
    require(type(arm) is dict and arm.get("event") == "owned-command" and
            arm.get("command") == "z" and arm.get("valid") is True and arm.get("reaped") is False,
            "I refuse an unacknowledged control timer")
    arm_start, arm_end = fixture_bracket(arm, "timer acknowledgment")
    require(type(note) is dict and note.get("event") == "owned-exit-note" and note.get("valid") is True,
            "I refuse an invalid native exit note")
    note_start, note_end = fixture_bracket(note, "exit note")
    for key in ("child", "event_pid", "count", "flags", "fflags", "last_no_event_ns"):
        integer(note.get(key), "exit note " + key)
    integer(note.get("event_filter"), "exit note filter", -5)
    require(note["child"] == note["event_pid"] == mid_context["child_pid"] and
            note["event_filter"] == -5 and note["count"] == 1 and
            note["fflags"] & 0x80000000 and not (note["flags"] & 0x4000),
            "I refuse a foreign or erroneous native exit event")
    require(note["last_no_event_ns"] <= note_start,
            "I refuse an impossible no-event delivery stamp")
    require(sample_start < live["outer_bracket_ns"][0] < live["outer_bracket_ns"][1] <=
            arm_start < arm_end <= note_start < note_end < sample_end,
            "I refuse an unbounded or out-of-window control death")
    require(type(reap) is dict and reap.get("event") == "owned-command" and
            reap.get("command") == "r" and reap.get("valid") is True and reap.get("reaped") is True,
            "I refuse an unproved owner reap")
    reap_start, reap_end = fixture_bracket(reap, "owner reap")
    require(sample_end <= reap_start < reap_end, "I refuse a reap preceding the completed sample")
    status = integer(reap.get("wait_status"), "control wait status")
    decoded = identity._phase.decode_wait_status(status)
    require(decoded == {"kind": "signalled", "signal": 14, "exit_code": -1} and status == 14,
            "I refuse a control death without default SIGALRM")
    # The child was live during the middle query, and exited by note_end.
    # I deliberately do not equate the earlier no-event stamp with liveness.
    return {"kind": "death_bound_data_only",
            "live_query_outer_bracket_ns": live["outer_bracket_ns"],
            "dead_by_monotonic_ns": note_end,
            "death_inside_outer_sample_bracket": True,
            "native_control_run_not_checked": True, "descriptive_raw_report_valid": False}


def clean_finish(finished, fixture_returncode, expected_wait_status):
    identity.object_keys(finished, "event valid forced_cleanup reaped wait_status", "owned finish")
    integer(fixture_returncode, "fixture returncode", -255)
    integer(finished["wait_status"], "finished wait status")
    integer(expected_wait_status, "expected fixture wait status")
    require(finished["event"] == "owned-finished" and finished["valid"] is True and
            finished["forced_cleanup"] is False and finished["reaped"] is True and
            finished["wait_status"] == expected_wait_status and fixture_returncode == 0,
            "I refuse an unclean owned fixture finish")


def bind_negative_lifecycle(*, pre_packet, pre_context, zombie_packet, zombie_context,
                            absent_packet, absent_context, ready, request_exit, note, reap,
                            finished, fixture_returncode, finish_request_ns, fixture_terminal_ns):
    """I bind live -> exit -> zombie -> owner reap -> absence -> clean finish."""
    keys = {"controller_pid", "parent_pid", "child_pid", "helper_pid", "executable",
            "outer_start_ns", "outer_end_ns", "helper_returncode"}
    require(all(type(c) is dict and set(c) == keys for c in (pre_context, zombie_context, absent_context)),
            "I refuse missing lifecycle contexts")
    pre = identity.validate_query(pre_packet, **pre_context)
    for context in (zombie_context, absent_context):
        for key in ("controller_pid", "parent_pid", "child_pid", "executable"):
            require(type(context.get(key)) is type(pre_context.get(key)) and
                    context.get(key) == pre_context.get(key),
                    "I refuse changed lifecycle ownership")
    zombie = identity.decode_unlive(zombie_packet, state="zombie",
                                    expected_generations=pre["generations"], **zombie_context)
    absent = identity.decode_unlive(absent_packet, state="absent",
                                    expected_generations=pre["generations"], **absent_context)
    require(len({pre_context["helper_pid"], zombie_context["helper_pid"], absent_context["helper_pid"]}) == 3,
            "I refuse reused lifecycle helper identities")
    require(zombie["state"] == "zombie" and absent["state"] == "absent",
            "I refuse wrong negative lifecycle states")
    require(type(ready) is dict and ready.get("event") == "owned-ready" and
            ready.get("kind") == "live" and ready.get("nonfatal_fixture") is False,
            "I refuse a wrong lifecycle fixture kind")
    for label, key in (("parent", "parent_pid"), ("controller", "controller_pid"), ("child", "child_pid")):
        integer(ready.get(label), "lifecycle ready " + label, 1)
        require(ready[label] == pre_context[key], "I refuse a foreign lifecycle ready identity")
    require(type(request_exit) is dict and request_exit.get("event") == "owned-command" and
            request_exit.get("command") == "x" and request_exit.get("valid") is True and
            request_exit.get("reaped") is False, "I refuse an unproved owned exit request")
    exit_start, exit_end = fixture_bracket(request_exit, "exit request")
    require(type(note) is dict and note.get("event") == "owned-exit-note" and note.get("valid") is True,
            "I refuse a missing lifecycle exit note")
    note_start, note_end = fixture_bracket(note, "lifecycle exit note")
    for key in ("child", "event_pid", "count", "flags", "fflags", "last_no_event_ns"):
        integer(note.get(key), "lifecycle note " + key)
    integer(note.get("event_filter"), "lifecycle note filter", -5)
    require(note["event_pid"] == note["child"] == pre_context["child_pid"] and
            note["event_filter"] == -5 and note["count"] == 1 and note["fflags"] & 0x80000000 and
            not (note["flags"] & 0x4000) and note["last_no_event_ns"] <= note_start,
            "I refuse a foreign or invalid lifecycle event")
    require(type(reap) is dict and reap.get("event") == "owned-command" and reap.get("command") == "r" and
            reap.get("valid") is True and reap.get("reaped") is True,
            "I refuse an unproved lifecycle owner reap")
    reap_start, reap_end = fixture_bracket(reap, "lifecycle reap")
    integer(reap.get("wait_status"), "lifecycle wait status")
    require(reap["wait_status"] == 0, "I refuse a nonzero lifecycle child exit")
    finish_request = integer(finish_request_ns, "finish request")
    terminal = integer(fixture_terminal_ns, "fixture terminal")
    clean_finish(finished, fixture_returncode, 0)
    require(pre["outer_bracket_ns"][1] <= exit_start <= note_start < note_end <= exit_end <=
            zombie_context["outer_start_ns"] < zombie_context["outer_end_ns"] <=
            reap_start < reap_end <= absent_context["outer_start_ns"] < absent_context["outer_end_ns"] <=
            finish_request < terminal, "I refuse stale or misordered lifecycle evidence")
    return {"kind": "negative_lifecycle_data_only", "negative_data_bound": True,
            "native_control_run_not_checked": True, "descriptive_raw_report_valid": False}


def bind_alarm_lifecycle(*,pre_packet,pre_context,mid_packet,mid_context,zombie_packet,zombie_context,
                        absent_packet,absent_context,ready,arm,note,reap,finished,fixture_returncode,
                        sample_start_ns,sampler_spawn_returned_ns,sample_end_ns,finish_request_ns,fixture_terminal_ns):
    """I bind default SIGALRM to its own generation/order contract, never the live binder."""
    keys={'controller_pid','parent_pid','child_pid','helper_pid','executable','outer_start_ns','outer_end_ns','helper_returncode'}
    contexts=(pre_context,mid_context,zombie_context,absent_context)
    require(all(type(c) is dict and set(c)==keys for c in contexts),'I refuse missing alarm lifecycle contexts')
    for context in contexts[1:]:
        for key in ('controller_pid','parent_pid','child_pid','executable'):
            require(type(context[key]) is type(pre_context[key]) and context[key]==pre_context[key],
                'I refuse changed alarm lifecycle ownership')
    require(len({c['helper_pid'] for c in contexts})==4,'I refuse reused alarm query helper identities')
    pre=identity.validate_query(pre_packet,**pre_context)
    identity.validate_query(mid_packet,**mid_context,expected_generations=pre['generations'])
    zombie=identity.decode_unlive(zombie_packet,state='zombie',expected_generations=pre['generations'],**zombie_context)
    absent=identity.decode_unlive(absent_packet,state='absent',expected_generations=pre['generations'],**absent_context)
    bound=death_bound(sample_start_ns=sample_start_ns,sample_end_ns=sample_end_ns,mid_packet=mid_packet,
        mid_context=mid_context,expected_generations=pre['generations'],ready=ready,arm=arm,note=note,reap=reap)
    spawn_return=integer(sampler_spawn_returned_ns,'sampler spawn return')
    require(pre_context['outer_end_ns']<=sample_start_ns<=spawn_return<=mid_context['outer_start_ns']<
        mid_context['outer_end_ns']<=spawn_return+identity._phase.REACTION_NS,
        'I refuse an out-of-schedule alarm mid-query')
    require(sample_end_ns<=zombie_context['outer_start_ns']<zombie_context['outer_end_ns']<=sample_end_ns+identity._phase.POST_NS and
        zombie_context['outer_end_ns']-pre_context['outer_start_ns']<=identity._phase.ADMISSION_NS,
        'I refuse an out-of-schedule alarm zombie query')
    reap_start,reap_end=fixture_bracket(reap,'alarm reap')
    finish=integer(finish_request_ns,'alarm finish request');terminal=integer(fixture_terminal_ns,'alarm fixture terminal')
    require(zombie_context['outer_end_ns']<=reap_start<reap_end<=absent_context['outer_start_ns']<
        absent_context['outer_end_ns']<=finish<terminal,'I refuse misordered alarm zombie/reap/absence/finish')
    clean_finish(finished,fixture_returncode,14)
    return dict(kind='alarm_lifecycle_data_only',generation_and_order_bound=True,death_bound=bound,zombie=zombie,absent=absent,
        native_control_run_not_checked=True,descriptive_raw_report_valid=False)
