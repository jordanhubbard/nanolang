"""I share private union build flags between the fixtures and the compiler gate."""
from tests.test_record_array_vm import PROVIDERS

PRIVATE_FLAGS = (
    "-std=c11", "-D_DEFAULT_SOURCE", "-g", "-O1", "-Wall", "-Wextra", "-Werror",
    "-DNANO_UNION_FIELD_PRIVATE_PREPARATION",
)
SWITCH_FLAGS = ("-DNANO_NO_COMPUTED_GOTO",)
INCLUDE_FLAGS = ("-Isrc", "-Isrc/nanoisa")
PREPARATION_BASE = (*PRIVATE_FLAGS, *SWITCH_FLAGS, *INCLUDE_FLAGS)
EXECUTION_BASE = (*PRIVATE_FLAGS, *INCLUDE_FLAGS)
ALLOC_FLAGS = ("-DRA_ALLOC_WRAP", "-include", "tests/nanoisa/record_array_alloc.h")
PREPARATION_FLAGS = ("-DVM_UF_WHITEBOX",)
EXECUTION_FLAGS = ("-DUNION_EXECUTION_WHITEBOX",)
EXECUTION_ALLOC_FLAGS = ("-DUNION_EXECUTION_ALLOC",)
PREPARATION_SOURCE = "tests/nanoisa/test_union_field_preparation.c"
EXECUTION_SOURCE = "tests/nanoisa/test_union_field_vm.c"
ALLOC_SOURCE = "tests/nanoisa/record_array_alloc.c"
VM_SOURCE = "src/nanovm/vm.c"


def profiles():
    for observed in (False, True):
        hooks = ALLOC_FLAGS if observed else ()
        for source in PROVIDERS:
            if source != VM_SOURCE or not observed:
                yield source, (*PREPARATION_BASE, *hooks)
        flags = (*PREPARATION_BASE, *(PREPARATION_FLAGS if observed else ()))
        yield ALLOC_SOURCE, flags
        yield PREPARATION_SOURCE, flags

        for dispatch in ((), SWITCH_FLAGS):
            flags = (*EXECUTION_BASE, *dispatch)
            for source in PROVIDERS:
                if source != VM_SOURCE:
                    yield source, (*flags, *hooks)
            fixture_flags = (*flags, *EXECUTION_FLAGS, *(EXECUTION_ALLOC_FLAGS if observed else ()))
            yield ALLOC_SOURCE, fixture_flags
            yield EXECUTION_SOURCE, fixture_flags
