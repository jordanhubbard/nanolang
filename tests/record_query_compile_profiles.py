"""I share my copied record query compiler recipes."""

PROVIDERS = [
    'src/nanoisa/managed_array_shapes.c', 'src/nanoisa/verifier.c',
    'src/nanoisa/verifier_types.c', 'src/nanovm/vm_decode.c',
    'src/nanoisa/ownership_contracts.c', 'src/nanoisa/nvm_v2_layouts.c',
    'src/nanoisa/retained_layouts.c',
]
ALLOCATOR = 'tests/nanoisa/record_array_alloc.c'
ALLOCATION_FLAGS = ('-DRA_ALLOC_WRAP', '-include', 'tests/nanoisa/record_array_alloc.h')


def compile_flags(extra):
    return ['-std=c11', '-D_DEFAULT_SOURCE', '-g', '-O1', '-Wall', '-Wextra', '-Werror', *extra]


def provider_sources(observed):
    for source in PROVIDERS:
        if not observed or source != 'src/nanoisa/managed_array_shapes.c':
            yield source
