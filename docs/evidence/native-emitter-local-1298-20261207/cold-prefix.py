"""I observe one cold cache attempt using the already built original seed."""
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys
import types

BASE = Path(__file__).resolve().parent
PREVIOUS = Path('/vol1/nanolang/qualification-sidecars/original-emitter-local-1796669843181212641')
HELPER_SHA = '85cd9fd997e69c9c54228827e9eaf1cb7cae60f7ca9edcdb1f2f20a3317981bf'
SEED_SHA = '3147eae8c89a908d408dca7164084a17f7d76c70eb17423f70225aee2af4271f'
FIXTURE_SHA = '0540dbbddf2c22f444be65cd50140932e3b71ffbc0b212bb8eb0fc9aa3435f62'


def main():
    if len(sys.argv) != 1:
        raise RuntimeError('I require my fixed cold-prefix probe.')
    raw = (BASE/'run.py').read_bytes()
    if hashlib.sha256(raw).hexdigest() != HELPER_SHA:
        raise RuntimeError('I require my exact already-reviewed orchestration helper.')
    helper = types.ModuleType('_native_cold_prefix_helpers')
    helper.__file__ = str(BASE/'run.py')
    exec(compile(raw, helper.__file__, 'exec', dont_inherit=True), helper.__dict__)
    source = PREVIOUS/'source'
    binary = source/'bin/nanoc_c'
    fixture = source/'tests/selfhost_shadow_emitter.nano'
    helper.need(helper.sha(binary) == SEED_SHA and helper.sha(fixture) == FIXTURE_SHA)
    helper.admit(helper.OUTPUT, headroom=True)
    output = helper.OUTPUT / ('cold-prefix-' + str(helper.time.time_ns()))
    output.mkdir(mode=0o700)
    for name in ('tmp', 'cache'):
        helper.admit(output)
        (output/name).mkdir(mode=0o700)
    env = {key:os.environ[key] for key in ('HOME', 'USER', 'LOGNAME') if key in os.environ}
    env.update(PATH='/usr/bin:/bin', LANG='C.UTF-8', LC_ALL='C.UTF-8', CC='/usr/bin/gcc',
        GIT_CONFIG_NOSYSTEM='1', GIT_CONFIG_GLOBAL='/dev/null', GIT_TERMINAL_PROMPT='0',
        TMPDIR=str(output/'tmp'), NANO_BUILD_CACHE=str(output/'cache'),
        NANO_TRACE_BUILD='1', NANO_SHADOW_PHASE_TRACE='1')
    old_tool = json.loads((PREVIOUS/'tool.json').read_bytes())
    helper.need(helper.sha(Path('/usr/bin/gcc').resolve()) == old_tool['compiler_sha256'])
    helper.write(output/'plan.json', dict(kind='one_cold_prefix_syscall_observation',
        previous_cohort=str(PREVIOUS), source_commit=helper.SOURCE,
        source=str(source), seed_sha256=SEED_SHA, fixture_sha256=FIXTURE_SHA,
        helper_sha256=HELPER_SHA, runner_sha256=helper.sha(Path(__file__)),
        strace_sha256=helper.sha(Path('/usr/bin/strace')),
        cache_initially_empty=True, cache=str(output/'cache'),
        outer_budget_seconds=300, child_shadow_seconds=10,
        core_limit_bytes=0, per_child_file_limit_bytes=2*1024**3,
        traced_syscalls=['fsync','fdatasync','flock','rename','renameat','renameat2'],
        kill_all_tracees_if_observer_dies=True, build_repeated=False,
        ordinary_gate_accepted=False, timing_comparison_claimed=False,
        full_suite_run=False, release_accepted=False))
    primary = None
    records = {}
    previous_handlers = {n:signal.signal(n,helper.interrupt) for n in helper.SIGNALS}
    try:
        records['source_before'] = helper.command(['/usr/bin/git','diff','--exit-code',helper.SOURCE,'--'],
            source,env,output,'source-before',30)
        helper.need(records['source_before']['returncode'] == 0 and not records['source_before']['timed_out'])
        records['observer_version'] = helper.command(['/usr/bin/strace','-V'],source,env,output,'observer-version',20)
        helper.need(records['observer_version']['returncode'] == 0 and not records['observer_version']['timed_out'])
        helper.admit(output,headroom=True)
        before = resource.getrusage(resource.RUSAGE_CHILDREN)
        records['probe'] = helper.command(['/usr/bin/strace','--kill-on-exit','-f','-ttt','-T','-y',
            '-e','trace=fsync,fdatasync,flock,rename,renameat,renameat2',
            '-o',output/'barriers.strace','--',binary,fixture,'-o',output/'observed-emitter'],
            source,env,output,'probe',300)
        after = resource.getrusage(resource.RUSAGE_CHILDREN)
        helper.write(output/'usage.json',dict(scope='waited children including observer',
            user_seconds=after.ru_utime-before.ru_utime,
            system_seconds=after.ru_stime-before.ru_stime,
            input_blocks=after.ru_inblock-before.ru_inblock,
            output_blocks=after.ru_oublock-before.ru_oublock))
        records['source_after'] = helper.command(['/usr/bin/git','diff','--exit-code',helper.SOURCE,'--'],
            source,env,output,'source-after',30)
        helper.need(records['source_after']['returncode'] == 0 and not records['source_after']['timed_out'])
        helper.need(helper.sha(binary)==SEED_SHA and helper.sha(fixture)==FIXTURE_SHA)
    except BaseException as error:
        primary = error
    finally:
        mask = signal.pthread_sigmask(signal.SIG_BLOCK, helper.SIGNALS)
        try:
            children = helper.stop_owned()
            helper.write(output/'cleanup.json',dict(owned_leaders=children,
                live_owned_leaders=[],observer_kill_on_exit=True,
                arbitrary_untraced_orphan_guarantee=False))
        except BaseException as error:
            if primary is None:
                primary = error
        finally:
            for number,handler in previous_handlers.items():
                signal.signal(number,handler)
            try:
                signal.pthread_sigmask(signal.SIG_SETMASK,mask)
            except BaseException as error:
                if primary is None:
                    primary=error
                else:
                    primary.add_note('I retain a deferred probe interruption: '+repr(error))
    result=dict(kind='focused_cold_prefix_diagnostic',output=str(output),records=records,
        orchestration_complete=primary is None,error=None if primary is None else repr(primary),
        probe_returned_zero=records.get('probe',{}).get('returncode')==0,
        ordinary_setup_accepted=False,full_suite_run=False,
        native_platform_accepted=False,release_accepted=False)
    helper.write(output/'result.json',result)
    print(json.dumps(result,sort_keys=True),flush=True)
    if primary is not None:
        raise primary


if __name__=='__main__':
    main()
