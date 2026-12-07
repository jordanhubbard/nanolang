"""I load one externally trusted reported-data reader; I authenticate no host.

I trust Python, stdlib and these wrapper bytes before this API runs. My caller
supplies trusted reader snapshots separately from artifact bytes. My review map
and union seal anchor this wrapper; my descriptor cannot authenticate it.
I probe only synthetic path metadata during trusted initialization. I promise
cooperative alias cleanup, not isolation. Results support attributes/fields/repr;
I promise neither pickling nor post-cleanup annotation evaluation.
"""
# I preload my complete stdlib surface before monitored API calls.
import _thread,bisect,collections,copy,dataclasses,functools,hashlib,importlib.util,json,math,os,re,stat,sys,types
import pathlib,unittest.mock
from pathlib import Path
ROOT='/__nanolang_trusted_clock_reader_1349__'
BASE=Path(ROOT+'/readers')
STATIC=('reader_git_tree', 'reader_source', 'reader_roots', 'fixture_protocol', 'held_writer', 'reader_fixture_protocol', 'reader_control_capture', 'reader_publication', 'reader_epoch', 'reader_json', 'forced_sampler', 'reader_query_lifecycle', 'reader_sampler_policy', 'reader_control_document')
DYNAMIC=('fixture_identity', 'forced_fixture_checks', 'forced_stream_custody', 'forced_strict_status', 'held_detached_identity', 'held_detached_queries', 'held_status_binding', 'identity_phase_boundary', 'protocol_fixture_checks')
_ACTIVE=None
_BROKEN=False
_LAST_GRAPH=()
class EntryRefusal(RuntimeError):pass
class DocumentRefusal(RuntimeError):pass
class LifecycleRefusal(RuntimeError):pass
class _Invalid(Exception):pass
def _need(ok):
    if not ok:raise _Invalid()
def _sha(raw):return hashlib.sha256(raw).hexdigest()
def _absent_root():
    try:os.lstat(ROOT)
    except FileNotFoundError as error:_need(error.errno==2)
    else:raise _Invalid()
def _redact(kind):
    message='I refuse my reported raw control lifecycle.' if kind is LifecycleRefusal else 'I refuse my reported control document.' if kind is DocumentRefusal else 'I refuse my trusted publication reader entry.'
    try:raise kind(message) from None
    except kind as error:
        error.__cause__=None;error.__context__=None;error.__suppress_context__=True;raise
ADOPTION_SHA256='f5e17ed3daa2a7258730d8e9b1c827add789cf873faaaa3145f800aeaff9acd5'
LOADER_SHA256='495fe158939b113ba4491f481670ab3c48b1c835d7a0f7b5a8f1aefe87622fe4'
READER_SHA256={'detached_identity.py': '099eb37c40bdbb0e7e7ad9394ffc7c331627497db342774b52e3873d6db43692', 'fixture_checks.py': '3edaef38212906a7e793d943c8efccd9ba3691bf06c4ecb616a227b49729f2e8', 'fixture_protocol.py': '7f40699eea091c6a5c56aa07523e073248e92ea16df4872803b96680177a8e72', 'forced_sampler.py': '55a809efc0919a96dffe911264534ed4e4118357d435ec0c210f2adb7d229200', 'held_writer.py': '388c6bcefc24b7527099da17f2fc7538be90a68a8dc0d6edb36ab300d22d7e3b', 'identity.py': 'a139d02c420256991abf439288e49e409fd065e04ffe186cae1a9f2ab361ab00', 'phase_window.py': 'b6f05f895c6699608533fdd1f1c570fb371100268415ce06f77dd18af31a5f9f', 'reader_control_capture.py': '7a00ec749bcfa563a745369f2516e53ca62cff8e7079e7b15f9ffa7250c45753', 'reader_control_document.py': '0f824d7ee5d06ee39966cf731e3d87ef6c8e4d78617f73ce421346604847c3fc', 'reader_epoch.py': '150324a5960779fc84aebb73f22ba5edcc0a6b722ef15f25fb7fff9043f7532f', 'reader_fixture_protocol.py': '8bafc441479ce58a1404b74c167693c00074ce994a13d79db8d24227b6f2dfa7', 'reader_git_tree.py': 'd3779681bf3f55c2ad42e30230fd85bb5c65da6a9db87f1bd682d64943ec4093', 'reader_json.py': '2fa0ec23180589f5beb396a55e31abb472f0618c887bdc8e3d5ae0512bb3cfeb', 'reader_publication.py': '3d47a795469bb848651092c8120f36961dde60f224b5ed4f88506d2a72a12cd3', 'reader_query_lifecycle.py': 'a61d0f8a18a3e7ef6d44f550724a73ef33990596f50fccb42cbb0f1bff4309f3', 'reader_roots.py': '9f45b51a27b7d10febafb949b06e33ca77b67b542b4d8ecbe514dc07ebbcf3d1', 'reader_sampler_policy.py': 'e7660dd6ffb56c30c4d77b76960354a55331b95f557c01ccc94922a44f602bc8', 'reader_source.py': '963f163f8004b09480e3bc55be0a2547b5a9477dde10f56e3278eb4cdc0b3e40', 'sample_status.py': 'd77384c50f079941374127289e695bbfbd02edbfc8cc0d68715c0e9012022ec8', 'sampler_custody.py': 'd3e0ae63f30881dfa0658001eb0d167c3bb5fc13f66bb45c1d14aa5e85969bf4'}
EXPECTED_GRAPH=(('reader_git_tree', 'reader_git_tree.py', 'd3779681bf3f55c2ad42e30230fd85bb5c65da6a9db87f1bd682d64943ec4093'), ('reader_source', 'reader_source.py', '963f163f8004b09480e3bc55be0a2547b5a9477dde10f56e3278eb4cdc0b3e40'), ('reader_roots', 'reader_roots.py', '9f45b51a27b7d10febafb949b06e33ca77b67b542b4d8ecbe514dc07ebbcf3d1'), ('fixture_protocol', 'fixture_protocol.py', '7f40699eea091c6a5c56aa07523e073248e92ea16df4872803b96680177a8e72'), ('protocol_fixture_checks', 'fixture_checks.py', '3edaef38212906a7e793d943c8efccd9ba3691bf06c4ecb616a227b49729f2e8'), ('fixture_identity', 'identity.py', 'a139d02c420256991abf439288e49e409fd065e04ffe186cae1a9f2ab361ab00'), ('identity_phase_boundary', 'phase_window.py', 'b6f05f895c6699608533fdd1f1c570fb371100268415ce06f77dd18af31a5f9f'), ('held_writer', 'held_writer.py', '388c6bcefc24b7527099da17f2fc7538be90a68a8dc0d6edb36ab300d22d7e3b'), ('held_detached_queries', 'detached_identity.py', '099eb37c40bdbb0e7e7ad9394ffc7c331627497db342774b52e3873d6db43692'), ('held_detached_identity', 'identity.py', 'a139d02c420256991abf439288e49e409fd065e04ffe186cae1a9f2ab361ab00'), ('identity_phase_boundary', 'phase_window.py', 'b6f05f895c6699608533fdd1f1c570fb371100268415ce06f77dd18af31a5f9f'), ('held_status_binding', 'sample_status.py', 'd77384c50f079941374127289e695bbfbd02edbfc8cc0d68715c0e9012022ec8'), ('reader_fixture_protocol', 'reader_fixture_protocol.py', '8bafc441479ce58a1404b74c167693c00074ce994a13d79db8d24227b6f2dfa7'), ('reader_control_capture', 'reader_control_capture.py', '7a00ec749bcfa563a745369f2516e53ca62cff8e7079e7b15f9ffa7250c45753'), ('reader_publication', 'reader_publication.py', '3d47a795469bb848651092c8120f36961dde60f224b5ed4f88506d2a72a12cd3'), ('reader_epoch', 'reader_epoch.py', '150324a5960779fc84aebb73f22ba5edcc0a6b722ef15f25fb7fff9043f7532f'), ('reader_json', 'reader_json.py', '2fa0ec23180589f5beb396a55e31abb472f0618c887bdc8e3d5ae0512bb3cfeb'), ('forced_sampler', 'forced_sampler.py', '55a809efc0919a96dffe911264534ed4e4118357d435ec0c210f2adb7d229200'), ('forced_strict_status', 'sample_status.py', 'd77384c50f079941374127289e695bbfbd02edbfc8cc0d68715c0e9012022ec8'), ('forced_fixture_checks', 'fixture_checks.py', '3edaef38212906a7e793d943c8efccd9ba3691bf06c4ecb616a227b49729f2e8'), ('fixture_identity', 'identity.py', 'a139d02c420256991abf439288e49e409fd065e04ffe186cae1a9f2ab361ab00'), ('identity_phase_boundary', 'phase_window.py', 'b6f05f895c6699608533fdd1f1c570fb371100268415ce06f77dd18af31a5f9f'), ('forced_stream_custody', 'sampler_custody.py', 'd3e0ae63f30881dfa0658001eb0d167c3bb5fc13f66bb45c1d14aa5e85969bf4'), ('reader_query_lifecycle', 'reader_query_lifecycle.py', 'a61d0f8a18a3e7ef6d44f550724a73ef33990596f50fccb42cbb0f1bff4309f3'), ('reader_sampler_policy', 'reader_sampler_policy.py', 'e7660dd6ffb56c30c4d77b76960354a55331b95f557c01ccc94922a44f602bc8'), ('reader_control_document', 'reader_control_document.py', '0f824d7ee5d06ee39966cf731e3d87ef6c8e4d78617f73ce421346604847c3fc'))

def _verify_request(adoption_raw,trusted_loader_raw,trusted_sources,*,raw_request,require_sampler_policy=False,control,ready_raw,run_raw,manifest_raw,inventory_raw,policy_raw,prepared_raw,control_raw,owner_raw,streams,index_rows):
    """I return reported relations only after one clean, fresh trusted graph.

    My priority is: a non-Exception primary keeps identity over all cleanup
    errors; otherwise a non-Exception cleanup wins; otherwise cleanup failure
    discards the result and gives EntryRefusal. Clean document refusals map to
    DocumentRefusal; other clean ordinary errors map to EntryRefusal. Unclean
    teardown permanently poisons this wrapper instance. Only my token owner
    clears active; a refused recursive call never touches outer state.
    """
    global _ACTIVE,_BROKEN,_LAST_GRAPH
    if _ACTIVE is not None or _BROKEN:_redact(EntryRefusal)
    owner=object();_ACTIVE=owner
    original=importlib.util.spec_from_file_location
    installed_dict=sys.modules
    loader=None;pinned=None;document=None;value=None;primary=None;document_failed=False
    teardown=None;unclean=False;admitted=False;_LAST_GRAPH=()
    try:
        _need(type(raw_request) is bool and type(require_sampler_policy) is bool and not (raw_request and require_sampler_policy))
        f=sys.flags
        _need(f.isolated==f.no_site==f.no_user_site==f.ignore_environment==f.dont_write_bytecode==1 and f.safe_path and f.optimize in (0,1) and not f.inspect and not f.interactive and 'site' not in sys.modules)
        _need(type(sys.modules) is dict and _thread._count()==0 and set(sys._current_frames())=={_thread.get_ident()})
        _need(all(name not in installed_dict for name in STATIC+DYNAMIC))
        _need(type(adoption_raw) is bytes and _sha(adoption_raw)==ADOPTION_SHA256)
        _need(type(trusted_loader_raw) is bytes and _sha(trusted_loader_raw)==LOADER_SHA256)
        _need(type(trusted_sources) is dict and all(type(k) is str and type(v) is bytes for k,v in trusted_sources.items()) and set(trusted_sources)==set(READER_SHA256))
        snapshots=dict(trusted_sources)
        _need(all(_sha(snapshots[n])==pin for n,pin in READER_SHA256.items()))
        _absent_root();admitted=True
        loader=types.ModuleType('_trusted_publication_loader');loader.__file__=ROOT+'/trusted_loader.py'
        exec(compile(trusted_loader_raw,loader.__file__,'exec',dont_inherit=True,optimize=f.optimize),loader.__dict__)
        pinned=loader.Pinned(BASE,snapshots,dict(READER_SHA256));document=pinned.load();graph=pinned.graph(document)
        records=tuple((r['alias'],r['file'],r['sha256']) for r in pinned.executed)
        _need(records==EXPECTED_GRAPH and len(graph)==26 and len({n for m,n in graph.values()})==20)
        _need(all(type(m) is types.ModuleType and type(m.__loader__) is loader.Buffer and m.__loader__.owner is pinned for m,n in graph.values()))
        _need(all(getattr(m,'roots',document.roots) is document.roots for m,n in graph.values()))
        _need(document.publication is installed_dict['reader_publication'] and document.roots is installed_dict['reader_roots'])
        _need(importlib.util.spec_from_file_location is original and sys.modules is installed_dict)
        _need(all(name not in installed_dict for name in DYNAMIC))
        _LAST_GRAPH=records
        try:
            value=(document.raw_lifecycle.verify if raw_request else document.verify_policy_document if require_sampler_policy else document.verify)(control,ready_raw,run_raw,manifest_raw,inventory_raw,policy_raw,prepared_raw,control_raw,owner_raw,streams,index_rows)
        except Exception as error:
            document_failed=type(error) is (document.raw_lifecycle.LifecycleRefusal if raw_request else document.DocumentRefusal)
            raise
    except BaseException as error:primary=error
    finally:
        if admitted:
            if pinned is not None:
                try:
                    if sys.modules is installed_dict:pinned.close()
                    else:pinned.owned={};pinned._closed=True
                except BaseException as error:
                    unclean=True
                    if teardown is None or isinstance(teardown,Exception) and not isinstance(error,Exception):teardown=error
            # I identify partial installs by Buffer owner even when exec never returns.
            for name in STATIC:
                try:
                    if name not in installed_dict:continue
                    module=installed_dict[name]
                    if loader is not None and pinned is not None and type(module) is types.ModuleType and type(getattr(module,'__loader__',None)) is loader.Buffer and module.__loader__.owner is pinned:
                        del installed_dict[name]
                    else:unclean=True
                except BaseException as error:
                    unclean=True
                    if teardown is None or isinstance(teardown,Exception) and not isinstance(error,Exception):teardown=error
            try:
                _need(sys.modules is installed_dict and all(n not in installed_dict for n in DYNAMIC) and importlib.util.spec_from_file_location is original)
                _absent_root()
            except BaseException as error:
                unclean=True
                if teardown is None or isinstance(teardown,Exception) and not isinstance(error,Exception):teardown=error
        if _ACTIVE is not owner:unclean=True
        else:_ACTIVE=None
        if unclean:_BROKEN=True
    if primary is not None and not isinstance(primary,Exception):raise primary
    if teardown is not None and not isinstance(teardown,Exception):raise teardown
    if unclean:_redact(EntryRefusal)
    if primary is not None:_redact((LifecycleRefusal if raw_request else DocumentRefusal) if document_failed else EntryRefusal)
    return value

def verify_control(adoption_raw,trusted_loader_raw,trusted_sources,*,control,ready_raw,run_raw,manifest_raw,inventory_raw,policy_raw,prepared_raw,control_raw,owner_raw,streams,index_rows):
    return _verify_request(adoption_raw,trusted_loader_raw,trusted_sources,raw_request=False,control=control,ready_raw=ready_raw,run_raw=run_raw,manifest_raw=manifest_raw,inventory_raw=inventory_raw,policy_raw=policy_raw,prepared_raw=prepared_raw,control_raw=control_raw,owner_raw=owner_raw,streams=streams,index_rows=index_rows)

def verify_raw_control(adoption_raw,trusted_loader_raw,trusted_sources,*,control,ready_raw,run_raw,manifest_raw,inventory_raw,policy_raw,prepared_raw,control_raw,owner_raw,streams,index_rows):
    return _verify_request(adoption_raw,trusted_loader_raw,trusted_sources,raw_request=True,control=control,ready_raw=ready_raw,run_raw=run_raw,manifest_raw=manifest_raw,inventory_raw=inventory_raw,policy_raw=policy_raw,prepared_raw=prepared_raw,control_raw=control_raw,owner_raw=owner_raw,streams=streams,index_rows=index_rows)


def verify_policy_document(adoption_raw,trusted_loader_raw,trusted_sources,*,control,ready_raw,run_raw,manifest_raw,inventory_raw,policy_raw,prepared_raw,control_raw,owner_raw,streams,index_rows):
    return _verify_request(adoption_raw,trusted_loader_raw,trusted_sources,raw_request=False,require_sampler_policy=True,control=control,ready_raw=ready_raw,run_raw=run_raw,manifest_raw=manifest_raw,inventory_raw=inventory_raw,policy_raw=policy_raw,prepared_raw=prepared_raw,control_raw=control_raw,owner_raw=owner_raw,streams=streams,index_rows=index_rows)
