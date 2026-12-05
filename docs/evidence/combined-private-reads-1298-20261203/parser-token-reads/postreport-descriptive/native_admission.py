"""I prepare source/provider admission for my future hosted main; I grant no execution.

I have no CLI, restore, build or product launch. The future whole main must
qualify tools/SDK, native controls, same-job continuity and artifact readback.
Environment job identity is custody data, never authenticated host attestation.
"""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import subprocess

BASE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('native_source_provider_binding',BASE/'provider_binding.py')
provider=importlib.util.module_from_spec(spec);spec.loader.exec_module(provider)
guard_spec=importlib.util.spec_from_file_location('native_pinned_guard_commands',BASE/'guard_commands.py')
guard_commands=importlib.util.module_from_spec(guard_spec);guard_spec.loader.exec_module(guard_commands)
ROOT=provider.ROOT
PRODUCT=provider.PRODUCT


class AdmissionRefusal(RuntimeError):pass


def require(value,message):
    if not value:raise AdmissionRefusal('I refuse '+message+'.')


def job_identity(environment):
    require(type(environment) is dict and all(type(k) is str and type(v) is str for k,v in environment.items()),
            'invalid native-controller environment types')
    require(environment.get('GITHUB_ACTIONS')=='true' and environment.get('GITHUB_REPOSITORY')=='jordanhubbard/nanolang',
            'a missing hosted repository identity')
    result={}
    for key in ('GITHUB_RUN_ID','GITHUB_RUN_ATTEMPT'):
        value=environment.get(key)
        require(type(value) is str and re.fullmatch(r'[1-9][0-9]{0,19}',value) is not None,'a noncanonical '+key)
        result[key]=value
    value=environment.get('GITHUB_JOB')
    require(type(value) is str and re.fullmatch(r'[A-Za-z_][A-Za-z0-9_-]{0,99}',value) is not None,'an invalid GITHUB_JOB')
    result['GITHUB_JOB']=value
    value=environment.get('GITHUB_SHA')
    require(type(value) is str and re.fullmatch(r'[0-9a-f]{40}',value) is not None,'a missing event revision')
    result.update(GITHUB_SHA=value,GITHUB_REPOSITORY=environment['GITHUB_REPOSITORY'])
    return result


def admitted_environment(environment):
    identity=job_identity(environment)
    require(not any(name.startswith('GIT_') for name in environment),'inherited Git repository/config redirection')
    require(not any(name.startswith('NANO_SHADOW_') for name in environment),'inherited shadow overrides')
    return identity


def host_identity():
    value=dict(system=platform.system(),machine=platform.machine(),kernel_release=platform.release(),
               kernel_version=platform.version(),macos_version=platform.mac_ver()[0])
    require(all(type(v) is str and v for v in value.values()) and value['system']=='Darwin' and value['machine']=='arm64',
            'an incomplete native OS identity')
    return value


def environment_digest(environment):
    return hashlib.sha256(json.dumps(environment,sort_keys=True,separators=(',',':'),ensure_ascii=True).encode()).hexdigest()


def git(root,*args):
    # I invoke only Git, before any native control or product ownership exists.
    return subprocess.check_output(['/usr/bin/git',*args],cwd=root,timeout=60)


class SourceAdmission:
    def __init__(self,root,environment):
        require(__debug__,'optimized native source admission')
        self.job=admitted_environment(environment)
        require(platform.system()=='Darwin' and platform.machine()=='arm64','a non-Darwin-ARM64 controller host')
        self.root=Path(root)
        require(self.root==ROOT and self.root==self.root.resolve(strict=True),'a foreign native product root')
        require(environment==dict(os.environ),'an environment detached from my actual controller')
        self.host=host_identity()
        self.environment_sha256=environment_digest(environment)
        require(git(self.root,'rev-parse','HEAD')==PRODUCT.encode()+b'\n','a changed original product HEAD')
        self.binding=provider.ProviderBinding((self.root/'scripts/ci_current_emitter_cpu.py').read_bytes(),
                                              (self.root/'scripts/ci_selfhosted_compound_audit.py').read_bytes())
        # I retain the frozen function bodies and pin their external command dependency.
        self.binding.guard.subprocess=guard_commands.PinnedCommands()
        # I reuse the frozen full non-evidence Git/blob source guard verbatim.
        self.sources=self.binding.guard.source_guard(self.root)
        self.tree=git(self.root,'ls-tree','-r',PRODUCT)
        # I guard all5465non-evidence files;1394is only my provider bootstrap subset.
        require(bool(self.tree) and len(self.sources)==5465,'an incomplete original source snapshot')
        self.source_tree_sha256=hashlib.sha256(self.tree).hexdigest()

    def unchanged(self):
        environment=dict(os.environ)
        require(host_identity()==self.host,'changed native OS custody')
        require(admitted_environment(environment)==self.job and environment_digest(environment)==self.environment_sha256,
                'changed job or environment custody')
        require(git(self.root,'rev-parse','HEAD')==PRODUCT.encode()+b'\n' and
                git(self.root,'ls-tree','-r',PRODUCT)==self.tree,'changed original product Git custody')
        require(self.binding.guard.source_guard(self.root)==self.sources,'changed original source bytes')
        return self.evidence()

    def read_provider(self,archive,metadata,job):
        self.unchanged()
        payload=self.binding.read(archive,metadata,job,self.sources,expected_source_tree=self.tree)
        self.unchanged()
        return payload

    def evidence(self):
        return dict(kind='native_controller_source_admission_only',product=PRODUCT,root=str(self.root),
            job=dict(self.job),host=dict(self.host),environment_sha256=self.environment_sha256,source_tree_sha256=self.source_tree_sha256,
            sources=self.sources,source_custody_checked=True,job_identity_is_not_host_attestation=True,
            tools_SDK_admitted=False,provider_restored=False,native_controls_qualified=False,
            native_execution_approved=False,descriptive_raw_report_valid=False,original_gate_passed=False,
            adopted=False,release_accepted=False)
