"""I qualify held integration refusals and source checks without native execution."""
import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

BASE=Path(__file__).resolve().parent


def load(name,file):
    spec=importlib.util.spec_from_file_location(name,BASE/file)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


a=load('held_gate_body_models','check_native_held_writer.py');h=a.n.held_writer
s=load('held_gate_static_source','held_source_checks.py')
integration_inverse=load('held_gate_control_integration_inverse','control_source_inverse.py')
results=[]


def check(name,value):
    if not value:raise RuntimeError('I lost '+name)
    results.append(dict(name=name,passed=True))


def refuses(name,action,*,error=ValueError,reason=None):
    try:action()
    except error as caught:
        if reason is not None and reason not in str(caught):raise
    else:raise RuntimeError('I lost refusal '+name)
    results.append(dict(name=name,passed=True))


def static_sources():
    c=(BASE/'owned_held_writer.c').read_text();native=integration_inverse.restore_native((BASE/'native_controller.py').read_text());pins=s.pins()
    check('reviewed token and byte source pins agree',s.sha(c.encode())==pins['c_source_sha256'] and
        s.sha(native.encode())==pins['native_source_sha256'])
    check('actual C source satisfies reviewed tokens/order',s.check_c(c,pins)['reviewed_c_tokens_checked'])
    check('token pin claims no native semantics',s.check_c(c,pins)['native_semantics_established'] is False)
    for name,bad in [
        ('comment replaces alarm',c.replace('(void)alarm(15);','/* (void)alarm(15); */')),
        ('comment replaces bound',c.replace('attempt < 1024','/* attempt < 1024 */ 1')),
        ('dead code wraps alarm',c.replace('(void)alarm(15);','if (0) { (void)alarm(15); }')),
        ('restored poll call',c.replace('char value = 0;','poll(NULL, 0, 2000); char value = 0;')),
        ('restored POLLIN',c.replace('char value = 0;','int mask = POLLIN; char value = 0;')),
        ('restored read deadline',c.replace('char value = 0;','uint64_t deadline = now_ns() + 2000000000; char value = 0;')),
        ('whitespace around exec',c.replace('for (;;) (void)pause();','execve (NULL, NULL, NULL); for (;;) (void)pause();')),
        ('wrong printed clock',c.replace('before, after);','before, now_ns());')),
        ('reordered alarm',c.replace('    (void)alarm(15);\n','').replace('    close(command);','    (void)alarm(15);\n    close(command);')),
        ('wrong default handler',c.replace('action.sa_handler = SIG_DFL;','action.sa_handler = SIG_IGN;')),
        ('shifted x clock',c.replace("    if (valid) valid = read_byte(STDIN_FILENO, 'x');\n    before = now_ns();",
            "    before = now_ns();\n    if (valid) valid = read_byte(STDIN_FILENO, 'x');"))]:
        check('C corruption changes actual source '+name,bad!=c)
        refuses('reviewed C token pin refuses '+name,lambda:s.check_c(bad,pins),reason='changed reviewed C tokens')
        if name in ('restored poll call','restored POLLIN','restored read deadline','whitespace around exec','wrong printed clock','reordered alarm','wrong default handler','shifted x clock'):
            forged=dict(pins,c_token_sha256=s.token_sha(s.c_tokens(bad)))
            refuses('isolated structure guard with deliberately replaced token pin '+name,lambda:s.check_c(bad,forged))
    for name,bad in [('unknown byte','int @x;'),('nonASCII','int café;'),('open comment','int x; /*'),
        ('open string','char *x="unfinished;'),('bad escape','char *x="\\q";'),('literal newline','char *x="a\nb";'),
        ('line continuation','int x=1\\\n+2;'),('embedded directive','int #define X 1\n'),
        ('continued line comment','// hidden \\\nint x;'),('trigraph continuation','// hidden ??/\nint x;'),
        ('directive multiline comment','#define X /* a\nb */ 1\n')]:
        refuses('C lexer refuses '+name,lambda:s.c_tokens(bad))
    check('preprocessor newline is retained',s.c_tokens('#define X 1\nint y;')!=s.c_tokens('#define X 1 int y;'))
    check('ordinary comments preserve token identity',s.c_tokens('int /* x */ y; // end\n')==s.c_tokens('int y;'))
    check('literal comment text remains a literal',s.c_tokens('char *x="/* text */";')[4]=='"/* text */"')
    check('exact two-definition native tail validates',bool(s.native_prefix(native,pins)))
    for name,bad in [('appended assignment',native+'outside=1\n'),('appended definition',native+'def outside(): pass\n'),
        ('duplicate marker',native+'# class HeldWriterUnresolved(\n'),
        ('duplicate held function',native+'def held_writer_control(): pass\n'),
        ('after final return',native+'    outside=1\n'),
        ('changed tail',native.replace("contract=contract,data=data,prepared_context=after","contract=contract,data=data,prepared_context=before"))]:
        refuses('native inverse refuses '+name,lambda:s.native_prefix(bad,pins))


def record_and_lifecycle():
    original=h.record_from_row;seen=[]
    def observed(row,**kwargs):
        if not seen:
            keys='label owned_session cleanup_decided forced_cleanup exit_notice_required setup_error io_errors callback_errors returncode spawn_start_ns terminal_ns forced_actions exit_refusals channels buffers pid'
            captured={key:copy.deepcopy(row[key]) for key in keys.split()}
            captured['exit_notice']=SimpleNamespace(notice_ns=row['exit_notice'].notice_ns)
            seen.append((captured,copy.deepcopy(kwargs)))
        return original(row,**kwargs)
    with patch.object(h,'record_from_row',observed):guard,data,manifest,queries=a.run_case()
    row,kwargs=seen[0];typed=h.identity.Refusal
    for name,change in [
        ('missing freeze key',lambda k:k['pre_cleanup'].pop('exit_refusals')),
        ('nonobject freeze',lambda k:k.update(pre_cleanup=[])),
        ('nonlist refusals',lambda k:k['pre_cleanup'].update(exit_refusals={})),
        ('nonobject refusal',lambda k:k['pre_cleanup'].update(exit_refusals=[0,0])),
        ('missing refusal stamp',lambda k:k['pre_cleanup']['exit_refusals'][1].pop('monotonic_ns')),
        ('bool refusal stamp',lambda k:k['pre_cleanup']['exit_refusals'][1].update(monotonic_ns=True)),
        ('string refusal stamp',lambda k:k['pre_cleanup']['exit_refusals'][1].update(monotonic_ns='1')),
        ('reversed refusal stamp',lambda k:k['pre_cleanup']['exit_refusals'][1].update(monotonic_ns=k['pre_cleanup']['exit_refusals'][0]['monotonic_ns']-1)),
        ('wrong refusal text',lambda k:k['pre_cleanup']['exit_refusals'][1].update(message='I refuse a different error.')),
        ('extra refusal',lambda k:k['pre_cleanup']['exit_refusals'].append(dict(message=h.POLL_REFUSAL,monotonic_ns=guard['refusal_ns']))),
        ('reordered refusal',lambda k:k['pre_cleanup']['exit_refusals'].reverse()),
        ('late slot start',lambda k:k['absence_attempts'][0]['context'].update(outer_start_ns=k['absence_attempts'][0]['scheduled_ns']+100_000_001,outer_end_ns=k['absence_attempts'][0]['scheduled_ns']+100_000_002)),
        ('slot overrun',lambda k:k['absence_attempts'][0]['context'].update(outer_end_ns=k['absence_attempts'][0]['scheduled_ns']+100_000_001))]:
        bad=copy.deepcopy(kwargs);change(bad)
        refuses('typed held record refusal '+name,lambda:original(row,**bad),error=typed)
    clipped=copy.deepcopy(row);bad=copy.deepcopy(kwargs);deadline=guard['cleanup_deadline_ns'];clipped['terminal_ns']=deadline-50_000_000
    slot=bad['absence_attempts'][0];slot['scheduled_ns']=clipped['terminal_ns'];slot['context'].update(outer_start_ns=clipped['terminal_ns']+1,outer_end_ns=deadline+1)
    refuses('fixed cleanup deadline clips a nominally valid100ms slot',lambda:original(clipped,**bad),error=typed,reason='out-of-slot')
    parent=next(r for r in manifest['processes'] if r['label']=='held-parent')
    exit_data=parent['exit_observation'];iterations=exit_data['exit_iterations'][data['coverage_start_index']:data['coverage_count']]
    params=dict(pre_packet=h.identity.parse_query(queries[0][1]),pre_context=data['pre_context'],
        detached_packet=h.identity.parse_query(queries[1][1]),detached_context=data['detached_context'],
        absence_packets=[raw for _,raw in queries[2:]],protocol=data['protocol'],group=data['writer_group'],iterations=iterations)
    check('actual lifecycle baseline binds',h.bind_lifecycle(guard,**params)['held_refusal_and_lifecycle_bound'])
    received=data['protocol']['rows'][1]['received_ns'];notice=guard['exit_notice_ns']
    for name,target,key,value,reason in [
        ('early pre query','pre_context','outer_start_ns',received-1,'out-of-window held pre-query'),
        ('late pre query','pre_context','outer_end_ns',received+100_000_001,'out-of-window held pre-query'),
        ('early detached query','detached_context','outer_start_ns',notice-1,'out-of-window detached query'),
        ('late detached query','detached_context','outer_end_ns',notice+100_000_001,'out-of-window detached query')]:
        bad=copy.deepcopy(params);bad[target][key]=value
        refuses('specific lifecycle window refusal '+name,lambda:h.bind_lifecycle(guard,**bad),error=typed,reason=reason)
    late=copy.deepcopy(guard);late['exit_notice_ns']=data['protocol']['rows'][2]['received_ns']+h.NS+1
    refuses('specific one-second intent-to-notice refusal',lambda:h.bind_lifecycle(late,**params),error=typed,reason='late held exit/notice scheduling')


def main():
    static_sources();record_and_lifecycle()
    controls=[*a.results,*results]
    print(json.dumps(dict(kind='held_integration_source_and_specific_refusals',count=len(controls),controls=controls,
        real_pipe_owner_IO=True,all_native_processes_queries_queues_signals_modeled=True,
        isolated_structure_cases_deliberately_replace_trusted_token_pin=True,native_execution=False,
        C_preprocessing=False,C_compilation=False,native_controls_qualified=False,release_accepted=False),indent=2))


if __name__=='__main__':main()
