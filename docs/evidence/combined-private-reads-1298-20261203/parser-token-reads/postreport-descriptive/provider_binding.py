"""I reuse frozen provider-data admission; I never run the old CPU observer.

I load the exact guarded source definitions and only provider_bytes from the
old controller. I qualify data custody, not host admission, native behavior,
full executable validity or a product observation. The top-level controller
still owns actual restored paths and all before/after native guards.
"""
import ast
import hashlib
import io
import json
from pathlib import Path
import types
import sys
import zipfile

PRODUCT='9d7ce352cabbc374fae0e3d7bfbe5f21908f66c3'
RUN,JOB,ARTIFACT=47308684183,144958147517,15830416017
ZIP_BYTES=73993603
ZIP_SHA='f2b8ca59e9a943d4f28d46808cb66af62fd2fce5ddd9ea76560ebcfd804cdca3'
ROOT=Path('/Users/runner/work/nanolang/nanolang')
CONTROLLER_SHA='16d9ce82fb716a60c736e33a7c239ee947d010289db6b3bf702a0fbd0240768a'
GUARD_SHA='889be5cbbe7fcbdfd05a40dac7076f6f88413f5c253c3f5e205d41972391259b'
PRODUCERS={'3.12.3': '1c24cec60a91c2cbac450755e0ccb53a4d235078186393b01cd0d8435b8dbd6c', '3.15.2': '5eb41efc2501c41378ce09cd986d2ff57a9beab8836f15c34c23a2bf4f7eb57b'}


class ProviderRefusal(ValueError):
    pass


def require(condition,message):
    if not condition:raise ProviderRefusal(message)


def producer_policy():
    require(type(sys.version) is str,"I refuse invalid provider Python version text.")
    parts=sys.version.split();version=parts[0] if parts else ''
    require(version in PRODUCERS,"I refuse unsupported provider Python version.")
    return (version,PRODUCERS[version])


class _ArchiveBytes(io.BytesIO):
    def read_bytes(self):
        return self.getvalue()


class ProviderBinding:
    def __init__(self,controller_source,guard_source):
        require(__debug__,"I refuse optimized provider admission with disabled assertions.")
        policy=producer_policy()
        require(type(controller_source) is bytes and hashlib.sha256(controller_source).hexdigest()==CONTROLLER_SHA,
                "I refuse changed frozen provider-controller source.")
        require(type(guard_source) is bytes and hashlib.sha256(guard_source).hexdigest()==GUARD_SHA,
                "I refuse changed frozen provider-guard source.")
        # The frozen guard imports only the standard library at module scope.
        # Its main and fixture/native functions are defined, never called here.
        guard=types.ModuleType('frozen_current_provider_guard')
        exec(compile(guard_source,'frozen-ci_selfhosted_compound_audit.py','exec',optimize=0),guard.__dict__)
        guard.PRODUCT=PRODUCT
        tree=ast.parse(controller_source)
        functions=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='provider_bytes']
        image_nodes=[node.value for node in tree.body if isinstance(node,ast.Assign) and
                     any(isinstance(target,ast.Name) and target.id=='IMAGES' for target in node.targets)]
        require(len(functions)==len(image_nodes)==1,"I refuse ambiguous frozen provider definitions.")
        images=ast.literal_eval(image_nodes[0])
        require(images=={'nanoc_c','nano_virt','nano_vm','nvm2c','nanoisa','nano_aot_runtime.o'},
                "I refuse a changed frozen image set.")
        namespace=dict(Path=Path,json=json,zipfile=zipfile,guard=guard,PRODUCT=PRODUCT,RUN=RUN,
                       JOB=JOB,ARTIFACT=ARTIFACT,ZIP_BYTES=ZIP_BYTES,ZIP_SHA=ZIP_SHA,IMAGES=images)
        # I retain this function AST verbatim. No old imports, prepare,
        # communicate_observed, main or result/acceptance schema is evaluated.
        exec(compile(ast.Module(body=functions,type_ignores=[]),'frozen-provider-bytes.py','exec',optimize=0),namespace)
        self.guard=guard
        self._read=namespace['provider_bytes']
        self._function_ast_sha256=hashlib.sha256(ast.dump(functions[0],include_attributes=False).encode()).hexdigest()
        self._function_source_sha256=hashlib.sha256(ast.get_source_segment(controller_source.decode(),functions[0]).encode()).hexdigest()
        require(self._function_ast_sha256==policy[1],"I refuse a mismatched provider Python function fingerprint.")
        require(producer_policy()==policy,"I refuse changed provider Python policy during construction.")
        self._producer_policy=policy

    def _admitted_policy(self):
        policy=getattr(self,'_producer_policy',None)
        require(type(policy) is tuple and len(policy)==2 and all(type(value) is str for value in policy),
                "I refuse missing admitted provider Python policy.")
        require(producer_policy()==policy,"I refuse changed admitted provider Python policy.")
        require(getattr(self,'_function_ast_sha256',None)==policy[1],
                "I refuse changed admitted provider function fingerprint.")
        return policy

    def read(self,archive,metadata,job,sources,*,expected_source_tree):
        require(__debug__,"I refuse optimized provider admission with disabled assertions.")
        policy=self._admitted_policy()
        require(type(expected_source_tree) is bytes and bool(expected_source_tree),
                "I require an independent Git source tree.")
        require(type(archive) is bytes,"I require admitted immutable provider bytes.")
        require(len(archive)==ZIP_BYTES,"I refuse a different admitted provider byte count.")
        require(hashlib.sha256(archive).hexdigest()==ZIP_SHA,"I refuse a different admitted provider byte digest.")
        try:
            # I consume the entry's admitted generation without reopening it.
            body=archive
            with _ArchiveBytes(body) as snapshot:
                images,hosts,receipt,tree=self._read(snapshot,metadata,job,ROOT,sources)
                require(tree==expected_source_tree,"I refuse a mismatched provider Git source tree.")
                with zipfile.ZipFile(snapshot) as packed:
                    markers=[name for name in packed.namelist() if name.endswith('/bin/nanoc_bootstrap.json')]
                    require(len(markers)==1,"I refuse ambiguous provider receipt custody.")
                    prefix=markers[0][:-len('bin/nanoc_bootstrap.json')]
                    generated=packed.read(prefix+'modules/index.json')
            require(hashlib.sha256(generated).hexdigest()==receipt['sources']['modules/index.json'],
                    "I refuse changed generated provider index bytes.")
        except (AssertionError,KeyError,TypeError,OSError,UnicodeError,zipfile.BadZipFile) as error:
            raise ProviderRefusal("I refuse the current original-provider packet: "+type(error).__name__) from error
        require(self._admitted_policy()==policy,"I refuse changed provider Python policy during packet read.")
        return dict(images=images,hosts=hosts,bootstrap=receipt,source_tree=tree,generated_index=generated,
            custody=dict(product=PRODUCT,run=RUN,job=JOB,artifact=ARTIFACT,root=str(ROOT),
                zip_bytes=ZIP_BYTES,zip_sha256=ZIP_SHA,controller_source_sha256=CONTROLLER_SHA,
                guard_source_sha256=GUARD_SHA,provider_function_ast_sha256=self._function_ast_sha256,
                provider_function_source_sha256=self._function_source_sha256,
                ast_fingerprint_python_version=policy[0],
                frozen_provider_data_checks_pass=True,image_header_checks_frozen_not_full_executable_validation=True,
                native_restore_and_tool_SDK_guards_not_checked=True,native_execution_not_checked=True,
                descriptive_raw_report_valid=False,original_gate_passed=False,adopted=False,release_accepted=False))
