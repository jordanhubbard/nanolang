"""I share the code and flags for my private map heap fixtures."""
import json

PROVIDERS = ['src/nanovm/heap.c', 'src/nanovm/heap_cycles.c', 'src/nanovm/value.c',
             'src/nanoisa/isa.c', 'src/utf8.c']


def compile_flags(extra, runtime):
    runtime_flags = ['-DNANO_RECORD_MAP_PRIVATE_RUNTIME'] if runtime else []
    return [*extra, '-std=c11', '-D_DEFAULT_SOURCE', '-O1', '-g', '-Wall', '-Wextra', '-Werror',
            *runtime_flags, '-DNANO_RECORD_ARRAY_PRIVATE_RUNTIME', '-DNANO_RECORD_MAP_PRIVATE_HEAP', '-Isrc']


def provider_input(root, directory, source):
    compiled = source
    if source.endswith('/heap.c'):
        whitebox = directory / 'heap-whitebox.c'
        whitebox.write_text('#include ' + json.dumps(str((root / source).resolve())) + '\n'
            'bool test_shared_slot(const VmHashMap *m,NanoValue k,uint32_t *s,bool *f)'
            '{return hm_find_slot(m,k,s,f);}\n')
        compiled = str(whitebox)
    return compiled
