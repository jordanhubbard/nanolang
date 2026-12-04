"""I check source-admission data and early refusal; I execute no native tool."""
import copy
import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

BASE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('native_admission_data',BASE/'native_admission.py')
n=importlib.util.module_from_spec(spec);spec.loader.exec_module(n)
results=[]


def equal(a,b):
    if a!=b:raise RuntimeError((a,b))


def check(name,fn,error=False):
    try:fn()
    except n.AdmissionRefusal:
        if not error:raise
    else:
        if error:raise RuntimeError('I missed admission refusal: '+name)
    results.append(dict(name=name,passed=True))


def main():
    env=dict(GITHUB_ACTIONS='true',GITHUB_REPOSITORY='jordanhubbard/nanolang',GITHUB_RUN_ID='123',
        GITHUB_RUN_ATTEMPT='1',GITHUB_JOB='native_observer',GITHUB_SHA='a'*40)
    identity=n.job_identity(env)
    check('canonical job identity parses as custody data',lambda:equal(identity['GITHUB_RUN_ID'],'123'))
    for key in tuple(env):
        absent=dict(env);del absent[key]
        check('missing '+key+' refuses',lambda absent=absent:n.job_identity(absent),True)
    for key,values in [('GITHUB_RUN_ID',('0','0123','+123','123\n',123,True,'1'*21)),
                       ('GITHUB_RUN_ATTEMPT',('0','-1','01','1.0')),
                       ('GITHUB_SHA',('A'*40,'a'*39,'g'*40)),
                       ('GITHUB_JOB',('1bad','bad/name','bad job','x'*101)),
                       ('GITHUB_ACTIONS',('false','True')),('GITHUB_REPOSITORY',('other/nanolang',))]:
        for value in values:
            bad=dict(env);bad[key]=value
            check('invalid '+key+' '+repr(value),lambda bad=bad:n.job_identity(bad),True)
    for name in ('GIT_DIR','GIT_WORK_TREE','GIT_INDEX_FILE','GIT_CONFIG_COUNT','GIT_CONFIG_SYSTEM',
                 'GIT_CONFIG_GLOBAL','GIT_OBJECT_DIRECTORY','GIT_ALTERNATE_OBJECT_DIRECTORIES','GIT_FUTURE_REDIRECT',
                 'NANO_SHADOW_TIMEOUT_SECONDS','NANO_SHADOW_FUTURE_OVERRIDE'):
        bad=dict(env);bad[name]='redirected'
        check('source environment refuses '+name,lambda bad=bad:n.admitted_environment(bad),True)
    check('canonical source environment admits data identity',lambda:equal(n.admitted_environment(env),identity))
    check('non-dict environment refuses',lambda:n.job_identity(list(env.items())),True)
    check('environment digest independent of mapping insertion order',lambda:equal(n.environment_digest(env),n.environment_digest(dict(reversed(list(env.items()))))))
    changed=dict(env,PRIVATE_TEST_TOKEN='not-a-real-secret')
    check('full environment change affects custody digest',lambda:equal(n.environment_digest(env)!=n.environment_digest(changed),True))
    with patch.object(n,'git') as git,patch.object(n.platform,'system',return_value='Linux'),patch.object(n.platform,'machine',return_value='arm64'):
        check('non-Darwin host refuses before Git or provider access',lambda:n.SourceAdmission(n.ROOT,env),True)
        check('host refusal invokes no Git',lambda:equal(git.call_count,0))
    with patch.object(n,'git') as git,patch.object(n.platform,'system',return_value='Darwin'),patch.object(n.platform,'machine',return_value='x86_64'):
        check('non-ARM64 host refuses before Git or provider access',lambda:n.SourceAdmission(n.ROOT,env),True)
        check('architecture refusal invokes no Git',lambda:equal(git.call_count,0))
    with patch.object(n,'git') as git,patch.object(n.platform,'system',return_value='Darwin'),patch.object(n.platform,'machine',return_value='arm64'):
        check('foreign native root refuses before Git',lambda:n.SourceAdmission(BASE,env),True)
        check('root refusal invokes no Git',lambda:equal(git.call_count,0))
    commands=n.guard_commands.PinnedCommands();seen=[]
    def output(argv,**kwargs):seen.append((argv,kwargs));return b'modeled guard output'
    with patch.object(n.guard_commands.subprocess,'check_output',output):
        for name,path in n.guard_commands.COMMANDS.items():
            check('frozen guard pins '+name,lambda name=name,path=path:equal(
                (commands.check_output([name]),seen[-1]),(b'modeled guard output',([path],dict(timeout=60)))))
        for argv,kwargs in [(['gh','api'],{}),(['git'],dict(timeout=0)),(['git'],dict(timeout=True)),
                            (['git'],dict(timeout=61)),(['git'],dict(shell=True)),(['git'],dict(executable='/foreign'))]:
            try:commands.check_output(argv,**kwargs)
            except ValueError:pass
            else:raise RuntimeError('I accepted unsupported frozen guard dispatch.')
        check('guard refuses unsupported dispatch before spawning',lambda:equal(len(seen),3))
    print(json.dumps(dict(kind='native_admission_data_and_early_refusal_controls',count=len(results),controls=results,
        native_source_positive_path_executed=False,native_execution=False,native_host_attested=False,
        provider_restored=False,release_accepted=False),indent=2))


if __name__=='__main__':main()
