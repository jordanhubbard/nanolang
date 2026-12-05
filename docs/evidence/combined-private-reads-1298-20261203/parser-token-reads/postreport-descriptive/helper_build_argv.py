"""I describe my fixed helper argument lists; I authenticate no executed command."""
class ArgumentRefusal(RuntimeError):pass

def _need(value):
    if not value:raise ArgumentRefusal('I refuse my helper build arguments.')

def _path(value):
    _need(type(value) is str and value.isascii() and 1<len(value)<=4096 and value.startswith('/') and not value.endswith('/'))
    _need(not any(ord(c)<32 or ord(c)==127 for c in value))
    _need(all(part not in ('','.','..') for part in value[1:].split('/')))

def flags(*,sdk,resource):
    _path(sdk);_path(resource)
    return ['--no-default-config','-arch','arm64','-std=c11','-Wall','-Wextra','-Werror','-O1','-g',
            '-fno-omit-frame-pointer','-fno-optimize-sibling-calls','-isysroot',sdk,'-resource-dir',resource]

def dependency_argv(*,compiler,source,sdk,resource,depfile):
    for path in (compiler,source,depfile):_path(path)
    return [compiler,*flags(sdk=sdk,resource=resource),'-M','-MF',depfile,'-MT','owned-helper',source]

def compile_argv(*,helper,compiler,source,sdk,resource,linker,output,depfile):
    _need(type(helper) is str and helper in ('query_identity','owned_fixture','owned_held_writer'))
    for path in (compiler,source,linker,output,depfile):_path(path)
    result=[compiler,*flags(sdk=sdk,resource=resource),'-MD','-MF',depfile,'-MT','owned-helper',
            '-fuse-ld='+linker,source,'-o',output]
    if helper=='query_identity':result.append('-lproc')
    return result

def verify_compile(argv,*,helper,compiler,source,sdk,resource,linker,output,depfile):
    expected=compile_argv(helper=helper,compiler=compiler,source=source,sdk=sdk,resource=resource,
                          linker=linker,output=output,depfile=depfile)
    _need(type(argv) is list and len(argv)==len(expected) and all(type(arg) is str for arg in argv))
    _need(argv==expected)
