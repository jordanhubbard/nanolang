"""I list checked-in native compiler inputs built inside my hosted test harnesses."""
import json
from itertools import chain
import sys

from tests import (
    test_array_adapter_boundaries, test_builder_handles, test_file_hosted,
    test_file_source_plan, test_mixed_websocket_values,
    test_publication_allocation, test_record_array_nested, test_record_array_vm,
    test_record_map_public, test_record_map_runtime,
    test_socket_dispatch, test_socket_public, test_websocket_dispatch, test_websocket_public,
)

STRICT = '-Wall -Wextra -Werror'.split()
SANITIZERS = '-fsanitize=address,undefined -fno-omit-frame-pointer'.split()
DEFAULT = ['-std=c11', '-D_DEFAULT_SOURCE']
SERVICE = [*DEFAULT, '-O1', '-Isrc', '-Isrc/nanoisa', '-Imodules/nanoisa']
SERVICE_ALLOC = ('-include tests/nanoisa/service_alloc_hooks.h '
                 '-Dmalloc=service_test_malloc -Dcalloc=service_test_calloc '
                 '-Drealloc=service_test_realloc').split()
RECORD_ALLOC = '-DRA_ALLOC_WRAP -include tests/nanoisa/record_array_alloc.h'.split()
RECOVER = '-fno-sanitize-recover=all'


def profiles(temp, root, pkg_cflags, stage_headers, record_map_objects):
    for source, flags in chain(file_and_dispatch(temp, stage_headers),
                               service_profiles(temp, pkg_cflags, stage_headers),
                               ownership_profiles(record_map_objects), adapter_profiles(temp, root, pkg_cflags)):
        if not (root / source).is_file():
            raise ValueError(f'I cannot find a native harness input at {source}.')
        yield source, [*(flag for flag in STRICT if flag not in flags), *flags]


def file_and_dispatch(temp, stage_headers):
    hosted = test_file_hosted
    flags = hosted.compile_flags(['-Isrc', '-D_GNU_SOURCE'], True)
    for instrument in (False, True):
        for name in hosted.PROVIDERS:
            yield f'src/nanoisa/{name}.c', [*flags, *hosted.provider_hooks(instrument)]
        yield hosted.FIXTURE, [*flags, *hosted.fixture_hooks(instrument)]

    parser_flags = ['-std=c99', '-O1', '-D_GNU_SOURCE', '-D_DARWIN_C_SOURCE', '-Isrc', *SANITIZERS]
    for name in ('lexer', 'utf8', 'transpiler'):
        yield f'src/{name}.c', parser_flags
    for name in ('env', 'nominal_types'):
        yield f'src/{name}.c', [*parser_flags, '-include', 'tests/file_service_parser_free_hooks.h',
                                 '-DNANO_FILE_SERVICE_PARSER_OBSERVE_FREE=1']
    for source in ('tests/test_file_service_parser.c', 'tests/file_service_parser_eval.c'):
        yield source, parser_flags

    for source in test_file_source_plan.PROVIDERS:
        yield source, ['-std=c99', '-O1', '-I.', *SANITIZERS]
    for mode in ([], ['-DSOURCE_PLAN_INSTRUMENT']):
        yield 'tests/nanoisa/test_file_source_plan.c', ['-std=c99', '-O1', '-I.', *SANITIZERS, *mode]
    for source in ('src/lexer.c', 'src/utf8.c', 'src/runtime/list_LexerToken.c', 'src/runtime/list_token.c',
                   'src/runtime/token_helpers.c', 'tests/test_token_value_bytes.c', 'tests/test_fstring_lexer.c'):
        yield source, parser_flags

    for harness, install in (
        (test_socket_dispatch.SocketDispatch, None),
        (test_socket_public.SocketPublic, 'socket'),
        (test_websocket_dispatch.WebSocketDispatch, None),
        (test_websocket_public.WebSocketPublic, 'websocket'),
    ):
        include = []
        if install:
            prefix = temp / install
            stage_headers(prefix, install)
            include = [f'-I{prefix / "include"}']
            if install == 'socket':
                include += ['-pthread']
        base = ['-Isrc', '-D_GNU_SOURCE'] if issubclass(harness, test_websocket_dispatch.WebSocketDispatch) else []
        flags = harness.compile_flags(base, True, include)
        for source in harness.provider_sources():
            yield source, [*flags, *harness.provider_hooks(source)]
        for source in [harness.fixture_source, *harness.dispatch_sources]:
            yield source, flags
        if install == 'websocket':
            for source in [harness.GRANT_FIXTURE, *harness.dispatch_sources]:
                yield source, [*flags, '-pthread']

    flags = [*DEFAULT, '-O1', *SANITIZERS]
    socket_base = ['src/nanoisa/service_socket_nominal.c', 'src/nsi_file_plan.c', 'src/nsi_socket_plan.c']
    socket_linked = ['src/nanoisa/service_socket_nominal_plan.c', 'src/nanoisa/socket_flow.c']
    for name in ('nominal', 'flow', 'code', 'body', 'hosted'):
        for instrument in (False, True):
            mode = ['-DNOMINAL_INSTRUMENT' if name == 'nominal' else '-DFLOW_INSTRUMENT'] if instrument else []
            sources = [f'tests/nanoisa/test_socket_{name}.c', *socket_base]
            if not instrument:
                sources += socket_linked[:1] if name == 'nominal' else socket_linked
            for source in sources:
                yield source, [*flags, *mode]
    for instrument in (False, True):
        mode = ['-DSOCKET_RUNTIME_INSTRUMENT'] if instrument else []
        for source in ['tests/nanoisa/test_socket_runtime.c', *socket_base, *socket_linked,
                       'src/nsi_cap.c', 'src/nsi_socket_values.c']:
            yield source, [*flags, *mode]
        hooks = ('-include tests/nanoisa/socket_runtime_hooks.h -Dmalloc=socket_runtime_malloc '
                 '-Dcalloc=socket_runtime_calloc -Dfree=socket_runtime_free').split()
        yield 'src/nanoisa/socket_runtime.c', [*flags, *(hooks if instrument else [])]
    yield 'src/nsi_socket.c', [*flags, '-include', 'tests/nanoisa/socket_runtime_hooks.h',
                               '-Dsocket=socket_runtime_socket', '-Dclose=socket_runtime_close']


def service_profiles(temp, pkg_cflags, stage_headers):
    flags = [*SERVICE, *SANITIZERS]
    bridge = 'nvm_format nvm_v2_convert service_bindings_module'.split()
    for provider in bridge:
        yield f'src/nanoisa/{provider}.c', [*flags, *SERVICE_ALLOC]
    mixed = [*bridge, 'nvm_v2_module', 'service_multi_nominal', 'service_multi_nominal_plan',
             'services_nominal', 'services_flow', 'retained_layouts', 'nvm_v2_layouts']
    for fixture, providers in (
        ('service_bindings_module', ()),
        ('socket_nominal_module', (*bridge, 'service_socket_nominal_plan',
                                   'retained_layouts', 'nvm_v2_layouts')),
        ('multi_nominal', mixed),
        ('services_flow', mixed),
        ('mixed_websocket_flow', [*mixed, 'services_host_grant']),
    ):
        for instrument in (False, True):
            for provider in providers:
                yield f'src/nanoisa/{provider}.c', [*flags, *(SERVICE_ALLOC if instrument else [])]
            mode = ['-DSERVICE_ALLOC_TEST'] if instrument else []
            yield f'tests/nanoisa/test_{fixture}.c', [*flags, *mode]

    mixed_values = test_mixed_websocket_values.BASE
    transport = ['nsi_websocket_transport', 'nsi_websocket_protocol', 'nsi_socket_resolver', 'utf8']
    mixed_hooks = ('-include tests/mixed_websocket_values_hooks.h -Dcalloc=mixed_values_calloc '
                   '-Dfree=mixed_values_free -Dfclose=mixed_values_fclose').split()
    value_hooks = ('-include tests/services_values_alloc.h -Dcalloc=services_test_calloc '
                   '-Dfree=services_test_free -Dclose=services_test_close -Dfclose=services_test_fclose').split()
    crypto = pkg_cflags('libcrypto')
    for instrument in (False, True):
        for name in mixed_values:
            yield f'src/{name}.c', [*DEFAULT, '-O1', *SANITIZERS, *(mixed_hooks if instrument else [])]
        mode = ['-DMIXED_VALUES_INSTRUMENT'] if instrument else []
        yield 'tests/test_nsi_mixed_websocket_values.c', [*DEFAULT, '-O1', *SANITIZERS, *mode]
        if crypto is not None:
            for name in [*mixed_values, *transport]:
                yield f'src/{name}.c', [*DEFAULT, '-O1', *SANITIZERS, *crypto, *(value_hooks if instrument else [])]
            mode = ['-DSERVICES_ALLOC_TEST'] if instrument else []
            yield 'tests/test_nsi_services_values.c', [*DEFAULT, '-O1', *SANITIZERS, *mode]
    if crypto is not None:
        yield 'tests/mixed_websocket_values_probe.c', [*DEFAULT, *SANITIZERS, *crypto]

    for name in ['nanoisa/services_runtime', 'nanoisa/services_host_grant', *mixed_values]:
        yield f'src/{name}.c', flags
        yield f'src/{name}.c', [*flags, '-include', 'tests/nanoisa/mixed_websocket_runtime_alloc.h',
                               '-Dmalloc=mixed_runtime_malloc', '-Dcalloc=mixed_runtime_calloc']
    for mode in ([], ['-DMIXED_RUNTIME_REAL_TRANSPORT']):
        yield 'tests/nanoisa/test_mixed_websocket_runtime.c', [*flags, *mode]

    if crypto is None:
        return
    common = [*DEFAULT, '-O1', *SANITIZERS, '-I.', *crypto]
    stems = ['nanoisa/services_nominal', 'nanoisa/services_flow', 'nanoisa/services_runtime',
             *mixed_values, 'nsi_file_plan', 'nsi_socket_plan', *transport]
    for public in (False, True):
        if public:
            prefix = temp / 'services'
            stage_headers(prefix, 'services')
            selection = [*common, f'-I{prefix / "include"}']
            sources = [*stems, 'nanoisa/file_host_grant', 'nanoisa/services_host_grant',
                       'nanoisa/services_indirect_public_abi']
            engines = ['nanovm/services_indirect_public_vm', 'nanoisa/services_indirect_public_native']
            hooks = {'nsi_file': ['-Dtmpfile=services_public_tmpfile', '-Dfclose=services_public_fclose'],
                     'nsi_socket': ['-Dsocket=services_public_socket', '-Dclose=services_public_close']}
            allocated = ['nanoisa/services_host_grant']
            fixture = 'services_public'
        else:
            selection = [*common, '-DNVM_SERVICES_INDIRECT_VM_PRIVATE', '-DNVM_SERVICES_INDIRECT_NATIVE_PRIVATE']
            sources = stems
            engines = ['nanovm/services_vm_indirect_private', 'nanoisa/nvm2c_services_indirect_private']
            hooks = {}
            allocated = ['nanoisa/services_runtime', 'nsi_services_values', 'nsi_file_values', 'nsi_file', 'nsi_socket_values', 'nsi_socket', 'nsi_cap']
            fixture = 'services_dispatch'
        for source in [*sources, *engines]:
            hook = ['-include', 'tests/nanoisa/services_public_hooks.h', *hooks[source]] if source in hooks else []
            yield f'src/{source}.c', [*selection, *hook]
        for source in allocated:
            yield f'src/{source}.c', [*selection, '-include', 'tests/nanoisa/service_alloc_hooks.h',
                                             '-Dcalloc=service_test_calloc']
        for mode in ([], ['-DSERVICE_ALLOC_TEST']):
            yield f'tests/nanoisa/test_{fixture}.c', [*selection, *mode]
    yield 'src/nsi_file.c', [*common, '-DNVM_SERVICES_INDIRECT_VM_PRIVATE',
                            '-DNVM_SERVICES_INDIRECT_NATIVE_PRIVATE', '-Dtmpfile=services_test_tmpfile']


def ownership_profiles(record_map_objects):
    layouts = ['retained_layouts', 'nvm_v2_layouts', 'nvm_v2_cursor']
    for name, providers, malloc, calloc in (
        ('mixed_float_proof', ['mixed_float_proof', *layouts], 'mfp_test_malloc', 'mfp_test_calloc'),
        ('mixed_layout_view', layouts, 'mixed_test_malloc', 'mixed_test_calloc'),
        ('owned_array_layouts', layouts, 'owned_array_test_malloc', 'owned_array_test_calloc'),
        ('owned_array_origins', layouts, 'owner_origin_test_malloc', 'owner_origin_test_calloc'),
        ('owned_array_authority', [*layouts, 'affine_state', 'verifier'], 'authority_test_malloc', 'authority_test_calloc'),
    ):
        flags = ['-std=c11', '-O1', '-Isrc', '-Isrc/nanoisa']
        yield f'tests/nanoisa/test_{name}.c', flags
        for source in providers:
            boundary = ['-Dnvm_retained_layouts_valid=authority_structural_layout_valid'] if source == 'verifier' else []
            yield f'src/nanoisa/{source}.c', [*flags, *boundary, f'-Dcalloc={calloc}', f'-Dmalloc={malloc}']

    flags = ['-std=c11', '-O1', '-Isrc', '-Isrc/nanoisa']
    yield 'tests/nanoisa/test_mixed_samples.c', flags
    for stem, domain in zip(('mixed_float_proof', 'affine_state', *layouts), ('shape', 'facts', 'view', 'layout', 'cursor')):
        yield f'src/nanoisa/{stem}.c', [*flags, f'-Dcalloc=mcs_{domain}_calloc',
                                         f'-Dmalloc=mcs_{domain}_malloc', '-Dfree=mcs_test_free']
    for name in ('ordinary_array_authority', 'map_declarations', 'union_field_declarations'):
        for mode in ([], ['-DOAA_INSTRUMENT']):
            yield f'tests/nanoisa/test_{name}.c', [*DEFAULT, *flags[1:], *mode]
    yield 'tests/nanoisa/test_ordinary_record_authority.c', [*flags, *SANITIZERS, RECOVER]

    for name in ('managed_array_shapes', 'managed_graph_origins', 'managed_record_shapes'):
        yield f'tests/nanoisa/test_{name}.c', [*flags, *SANITIZERS, RECOVER, '-DNMA_TESTING']
    yield 'src/nanoisa/managed_array_shapes.c', [*flags, *SANITIZERS, RECOVER, '-DNMA_TESTING']
    yield 'tests/nanoisa/test_managed_record_plan.c', [*flags, *SANITIZERS, RECOVER]
    for name in ('retained_layouts', 'nvm_v2_layouts', 'nvm_v2_cursor'):
        yield f'src/nanoisa/{name}.c', [*flags, *SANITIZERS, RECOVER, '-Dcalloc=nrp_test_calloc']

    record_base = [*flags, '-D_GNU_SOURCE', *SANITIZERS, RECOVER]
    for private in ([], ['-DNANO_RECORD_ARRAY_PRIVATE_RUNTIME']):
        for name, extra in (
            ('nested', ['-DNESTED_TEST_DEPTH=2']),
            *(('nested', ['-DNESTED_TEST_DEPTH=3', f'-DNESTED_TEST_LEAF=TAG_{leaf}'])
              for leaf in ('INT', 'U8', 'FLOAT', 'BOOL', 'STRING')),
            ('nested_string', []),
        ):
            selection = [*record_base, *extra, *private]
            for source in test_record_array_nested.PROVIDERS:
                if source != 'src/nanovm/vm.c':
                    yield source, [*selection, *RECORD_ALLOC]
            yield f'tests/nanoisa/test_record_array_{name}.c', [*selection, '-DRA_NESTED_WHITEBOX']
            yield test_record_map_runtime.ALLOCATOR, [*selection, '-DRA_NESTED_WHITEBOX']

    selection = [*record_base, '-D_DEFAULT_SOURCE', '-DNANO_RECORD_ARRAY_PRIVATE_RUNTIME']
    for source in test_record_array_vm.PROVIDERS:
        yield source, [*selection, *RECORD_ALLOC]
    for name, mode in (('self_tail', []), ('self_tail_headroom', []), ('self_tail_proof', ['-DRA_WHITEBOX'])):
        yield f'tests/nanoisa/test_record_array_{name}.c', [*selection, *mode]
        yield test_record_map_runtime.ALLOCATOR, [*selection, *mode]
    selection = [*record_base, '-D_DEFAULT_SOURCE']
    for mode in ([], ['-DRA_PUBLIC_ALLOCATIONS']):
        yield 'tests/nanoisa/test_record_array_public.c', [*selection, *mode]
        yield test_record_map_runtime.ALLOCATOR, [*selection, *mode]
    for source in test_record_array_vm.PROVIDERS:
        yield source, selection
        yield source, [*selection, *RECORD_ALLOC]
    map_flags = [*DEFAULT, *flags[1:], '-D_GNU_SOURCE', *SANITIZERS]
    for dispatch in ([], ['-DNANO_NO_COMPUTED_GOTO']):
        yield test_record_map_runtime.ALLOCATOR, map_flags
        for allocated in (False, True):
            mode = RECORD_ALLOC if allocated else []
            for source in test_record_map_public.provider_sources(record_map_objects):
                yield source, [*map_flags, *dispatch, *mode]
            suffix = '_alloc' if allocated else ''
            yield f'tests/nanoisa/test_record_map_public{suffix}.c', [*map_flags, *dispatch, *mode]

    publication = test_publication_allocation
    selection = [*flags, '-D_GNU_SOURCE', *SANITIZERS, RECOVER, '-Isrc/nanovirt', '-Itests/nanoisa']
    yield 'src/nanovirt/main.c', [*selection, '-Dmain=publisher_cli_main']
    for source in [*publication.PROVIDERS, *publication.CLEANUP_PROVIDERS]:
        hooks = ['-Dfree=pa_free', '-Drealloc=pa_cleanup_realloc'] if source in publication.CLEANUP_PROVIDERS else ['-DPUBLICATION_ALLOC_WRAP']
        yield source, [*selection, *hooks, '-include', 'tests/nanoisa/publication_alloc.h']
    for name in ('test_publication_allocation', 'publication_alloc'):
        yield f'tests/nanoisa/{name}.c', selection


def adapter_profiles(temp, root, pkg_cflags):
    c99 = ['-std=c99', '-Isrc']
    rt = ['src/runtime/dyn_array.c', 'src/runtime/gc.c', 'src/runtime/gc_struct.c']
    for sources, flags in (
        (test_builder_handles.SOURCES, [*test_builder_handles.BASE, *test_builder_handles.SAN]),
        (test_builder_handles.SOURCES, [*test_builder_handles.BASE, *test_builder_handles.SAN, '-DNL_SB_TEST_ID_LIMIT=8']),
        (test_builder_handles.SOURCES, [*test_builder_handles.BASE, '-fsanitize=thread']),
        (['tests/test_native_effect_runtime.c', 'src/runtime/effect_runtime.c', *rt],
         ['-std=gnu11', '-Isrc']),
        (['tests/test_string_list_failure.c'],
         ['-std=c99', '-O2', '-fsanitize=address,undefined', '-fno-sanitize-recover=undefined']),
        (['tests/fs_walk_probe.c', 'modules/std/fs.c', *rt], [*c99, '-D_POSIX_C_SOURCE=200809L']),
        (['tests/fs_walk_probe.c', *rt], [*c99, '-D_POSIX_C_SOURCE=200809L', '-DWALK_HEADER']),
        (['tests/test_collection_array_exports.c', 'modules/std/collections/collections.c',
          'modules/std/json/json.c', 'src/cJSON.c', *rt], c99),
        (['tests/test_filesystem_array_exports.c', 'modules/filesystem/filesystem.c', *rt], c99),
        (['tests/test_peg_array_exports.c', *rt], [*c99, '-D_GNU_SOURCE']),
        (['tests/test_preferences_save.c', *rt], c99),
        (['tests/test_process_pipe_array.c', *rt], c99),
        (['tests/test_process_run_array.c', *rt], c99),
        (['tests/test_gpu_array_boundary.c'], c99),
        (['tests/test_gpu_array_boundary.c'], [*c99, '-DTEST_UNIFIED_GPU']),
        (['tests/nanovirt/test_checked_record_identity.c'], ['-std=c11', '-Isrc']),
        (['tests/nanovm/test_ffi_arrays.c', 'src/nanovm/heap.c', 'src/nanovm/value.c',
          'src/nanovm/heap_cycles.c', 'src/nanoisa/isa.c', 'src/utf8.c', *rt], c99),
        (['tests/test_glut_init_boundary.c', 'modules/glut/glut_init.c'],
         ['-D_POSIX_C_SOURCE=200809L', '-Itests/stubs/glut', '-Imodules/glut']),
        (['tests/test_service_source_catalog.c', 'src/nanoisa/file_source_catalog.c'], c99),
        (['tests/socket_resolver_path_probe.c', 'src/nsi_socket_resolver.c', 'src/nsi_socket.c',
          'src/nsi_cap.c'], [*DEFAULT, '-D_DARWIN_C_SOURCE']),
        (['tests/test_file_source_snapshot.c', *(f'src/{stem}.c' for stem in
           ('nsi_file_binding', 'nsi_file_plan', 'nsi_socket_binding', 'nsi_socket_plan',
            'nsi_websocket_binding', 'nsi_websocket_plan', 'nsi', 'cJSON', 'utf8'))],
         ['-std=c11', '-O1', '-Isrc', '-D_GNU_SOURCE', '-D_DARWIN_C_SOURCE', *SANITIZERS, RECOVER]),
    ):
        for source in sources:
            yield source, flags

    for sdk, module, fixture, extra in (
        ('glew', 'glew', 'tests/test_glew_arrays.c', ['-Isrc/runtime']),
        ('SDL2_image', 'sdl_image', 'tests/test_sdl_image_arrays.c', []),
    ):
        pkg = pkg_cflags(sdk)
        if pkg is None:
            continue
        flags = [*c99, *pkg, *extra]
        for source in [fixture, *rt]:
            yield source, flags
            if sdk == 'SDL2_image':
                yield source, [*flags, '-fPIC', '-DNANO_SDL_VM_FIXTURE']
        metadata = json.loads((root / f'modules/{module}/module.json').read_text())
        for name in metadata['c_sources']:
            yield f'modules/{module}/{name}', [*flags, '-fPIC']

    mixer = pkg_cflags('SDL2_mixer')
    if mixer is not None:
        for mode in ([], SANITIZERS, ['-fsanitize=thread']):
            for source in ('tests/nanovm/mixer_native_operations.c',
                           'modules/sdl_mixer/sdl_mixer_operations.c', 'modules/sdl_mixer/sdl_mixer_callbacks.c'):
                yield source, [*c99, *mixer, '-pthread', *mode]

    if sys.platform == 'darwin' and pkg_cflags('sdl3') is not None:
        for mode in ([], ['-O1', '-fsanitize=address,undefined'], ['-O1', '-fsanitize=thread']):
            yield 'tests/nanovm/sdl_library_probe.c', mode

    sdl = pkg_cflags('sdl2')
    if sdl is not None:
        snippet = test_array_adapter_boundaries.sdl_upload_source(root)
        (temp / 'sdl_update_under_test.c').write_text(snippet)
        yield 'tests/test_sdl_array_boundary.c', [*c99, *sdl, f'-I{temp}']
        yield 'modules/sdl_helpers/sdl_helpers.c', [*c99, *sdl]
        for source in ('tests/test_sdl_text_input_events.c', *rt, 'src/utf8.c'):
            yield source, [*c99, *sdl]
        ttf = pkg_cflags('SDL2_ttf')
        if ttf is not None:
            for source in ('tests/test_ui_array_bounds.c', *rt, 'src/utf8.c'):
                yield source, [*c99, *sdl, *ttf]

    crypto = pkg_cflags('openssl')
    if crypto is not None:
        flags = ['-std=c11', '-D_GNU_SOURCE', *crypto]
        for source in ('tests/websocket_client_probe.c', 'modules/websocket/websocket_helpers.c',
                       'tests/websocket_values_probe.c', 'src/nsi_websocket_values.c'):
            yield source, flags
        yield 'src/nsi_websocket_transport.c', flags
        for mode in ([], ['-DNL_WS_INJECT']):
            for source in ('tests/websocket_transport_probe.c', 'src/nsi_websocket_protocol.c',
                           'src/nsi_socket.c', 'src/nsi_socket_resolver.c', 'src/nsi_cap.c', 'src/utf8.c'):
                yield source, [*flags, *mode]
