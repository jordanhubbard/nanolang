#ifndef NL_RUNTIME_LEGACY_CLOSURE_H
#define NL_RUNTIME_LEGACY_CLOSURE_H

/* I prefer libffi on the compiler's include path. The macOS SDK also
 * exposes its system header under ffi/ for generated C built without Make. */
#if defined(__APPLE__) && !__has_include(<ffi.h>)
#include <ffi/ffi.h>
#else
#include <ffi.h>
#endif
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if !FFI_CLOSURES
#error "I require libffi closure support for legacy native lexical captures."
#endif

typedef struct NlLegacyClosure {
    struct NlLegacyClosure *next;
    ffi_cif signature;
    ffi_closure *entry;
    void *environment;
} NlLegacyClosure;

/* I expose raw C callables on this legacy path. Foreign code and ordinary C
 * copies can hold their addresses, so I retain their storage for the process
 * lifetime. Each generated translation unit owns the closures it creates. */
static NlLegacyClosure *nl_legacy_closures;

static void nl_legacy_closure_fail(void) {
    fputs("I cannot construct my legacy native lexical closure.\n", stderr);
    abort();
}

static void *nl_legacy_closure_alloc(size_t bytes) {
    void *result = malloc(bytes);
    if (!result) nl_legacy_closure_fail();
    return result;
}

static const char *nl_legacy_closure_copy_string(const char *value) {
    if (!value) return NULL;
    size_t bytes = strlen(value) + 1;
    return memcpy(nl_legacy_closure_alloc(bytes), value, bytes);
}

static void *nl_legacy_closure_create(unsigned count, ffi_type **arguments, ffi_type *result,
    void (*invoke)(ffi_cif *, void *, void **, void *), void *environment) {
    NlLegacyClosure *closure = nl_legacy_closure_alloc(sizeof(*closure));
    void *address;
    closure->environment = environment;
    closure->entry = ffi_closure_alloc(sizeof(*closure->entry), &address);
    if (!closure->entry ||
        ffi_prep_cif(&closure->signature, FFI_DEFAULT_ABI, count, result, arguments) != FFI_OK ||
        ffi_prep_closure_loc(closure->entry, &closure->signature, invoke,
                             closure->environment, address) != FFI_OK) {
        nl_legacy_closure_fail();
    }

    closure->next = __atomic_load_n(&nl_legacy_closures, __ATOMIC_RELAXED);
    while (!__atomic_compare_exchange_n(&nl_legacy_closures, &closure->next, closure,
                                         false, __ATOMIC_RELEASE, __ATOMIC_RELAXED)) {}
    return address;
}

#endif
