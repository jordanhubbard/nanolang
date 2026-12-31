#ifndef NANOLANG_NATIVE_LOCAL_NAMES_H
#define NANOLANG_NATIVE_LOCAL_NAMES_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/*
 * I give a NanoLang local or parameter a private C spelling when its legal
 * NanoLang name is reserved in C (issue #1254). `let signed: array<int> = ...`
 * is a valid NanoLang binding, but raw `signed` is not a C identifier.
 *
 * My local emitter also escapes source names that start with `__nl_kw_`.
 */

#define NL_NATIVE_KEYWORD_PREFIX "__nl_kw_"

#define NL_NATIVE_C_KEYWORDS(X) \
    X(auto) X(break) X(case) X(char) X(const) X(continue) X(default) X(do) \
    X(double) X(else) X(enum) X(extern) X(float) X(for) X(goto) X(if) \
    X(inline) X(int) X(long) X(register) X(restrict) X(return) X(short) \
    X(signed) X(sizeof) X(static) X(struct) X(switch) X(typedef) X(union) \
    X(unsigned) X(void) X(volatile) X(while) \
    X(_Alignas) X(_Alignof) X(_Atomic) X(_BitInt) X(_Bool) X(_Complex) \
    X(_Decimal128) X(_Decimal32) X(_Decimal64) X(_Generic) X(_Imaginary) \
    X(_Noreturn) X(_Static_assert) X(_Thread_local) \
    X(alignas) X(alignof) X(bool) X(constexpr) X(false) X(nullptr) \
    X(static_assert) X(thread_local) X(true) X(typeof) X(typeof_unqual) \
    X(asm) X(__alignof) X(__alignof__) X(__asm) X(__asm__) X(__attribute) X(__attribute__) \
    X(__auto_type) X(__builtin_offsetof) X(__builtin_va_arg) X(__complex) X(__complex__) \
    X(__const) X(__const__) X(__extension__) X(__imag) X(__imag__) X(__inline) \
    X(__inline__) X(__label__) X(__real) X(__real__) X(__restrict) X(__restrict__) \
    X(__signed) X(__signed__) X(__thread) X(__typeof) X(__typeof__) \
    X(__volatile) X(__volatile__) \
    X(NULL)

#define NL_NATIVE_C_LOCAL_EXTENSIONS(X) \
    X(__typeof_unqual) X(__typeof_unqual__) X(_ExtInt) X(_Float16) \
    X(_Float32) X(_Float32x) X(_Float64) X(_Float64x) X(_Float128) X(_Float128x) \
    X(__bf16) X(__float128) X(__ibm128) X(__int128) X(__regcall) \
    X(__builtin_bit_cast) X(__builtin_choose_expr) X(__builtin_convertvector) \
    X(__builtin_shufflevector) X(__builtin_types_compatible_p) X(__builtin_vectorelements) \
    X(__null) X(_Pragma)

#define NL_NATIVE_KEYWORD_CASE(kw) \
    if (strcmp(name, #kw) == 0) return NL_NATIVE_KEYWORD_PREFIX #kw;

/*
 * I return the C member spelling for a NanoLang struct or union field
 * (issue #1632). `struct Box { default: int }` and
 * `union Shape { Small { volatile: int } }` are legal NanoLang records, but
 * raw `default` and `volatile` are not C member names.
 *
 * Fields use the same keyword table and the same `__nl_kw_` prefix as locals,
 * so one pure function of the name decides the spelling for every member
 * declaration, field read and write, constructor designator, match payload
 * and generated helper. I retain source names in diagnostics, to-string labels
 * and reflection strings.
 */
static inline const char *nl_native_c_field_name(const char *name) {
    if (!name) return name;
    NL_NATIVE_C_KEYWORDS(NL_NATIVE_KEYWORD_CASE)
#ifdef _WIN32
    NL_NATIVE_KEYWORD_CASE(stdin)
    NL_NATIVE_KEYWORD_CASE(stdout)
    NL_NATIVE_KEYWORD_CASE(stderr)
#endif
    return name;
}

/* I extend the shared spelling policy for local and parameter declarations. */
static inline const char *nl_native_c_keyword_name(const char *name) {
    if (!name) return name;
    NL_NATIVE_C_LOCAL_EXTENSIONS(NL_NATIVE_KEYWORD_CASE)
    return nl_native_c_field_name(name);
}

#undef NL_NATIVE_KEYWORD_CASE

typedef struct NativeLocalAlias {
    struct NativeLocalAlias *next;
    bool global;
    char spelling[];
} NativeLocalAlias;

typedef struct {
    NativeLocalAlias *aliases;
    size_t prefix_length;
} NativeLocalNames;

/* I place generated locals beyond prefixes used by globals and foreign functions. */
static inline void nl_native_c_reserve_local_prefix(NativeLocalNames *names, const char *name) {
    const size_t width = sizeof(NL_NATIVE_KEYWORD_PREFIX) - 1;
    size_t length = 0;
    while (name && strncmp(name + length, NL_NATIVE_KEYWORD_PREFIX, width) == 0) {
        length += width;
    }
    if (length >= names->prefix_length) {
        names->prefix_length = length + width;
    }
}

/* I keep allocated binding names alive until emission finishes. */
static inline const char *nl_native_c_binding_alias(NativeLocalNames *names, const char *name,
                                                    bool global) {
    const size_t width = sizeof(NL_NATIVE_KEYWORD_PREFIX) - 1;
    const char global_marker[] = "global_";
    size_t marker_length = global ? sizeof(global_marker) - 1 : 0;
    size_t prefix_length = names->prefix_length + marker_length;

    for (NativeLocalAlias *alias = names->aliases; alias; alias = alias->next) {
        if (alias->global == global && strcmp(alias->spelling + prefix_length, name) == 0)
            return alias->spelling;
    }

    size_t length = strlen(name) + 1;
    NativeLocalAlias *alias = NULL;
    if (length <= SIZE_MAX - sizeof(*alias) - prefix_length) {
        alias = malloc(sizeof(*alias) + prefix_length + length);
    }
    if (!alias) return NULL;
    alias->global = global;
    for (size_t offset = 0; offset < names->prefix_length; offset += width) {
        memcpy(alias->spelling + offset, NL_NATIVE_KEYWORD_PREFIX, width);
    }
    memcpy(alias->spelling + names->prefix_length, global_marker, marker_length);
    memcpy(alias->spelling + prefix_length, name, length);
    alias->next = names->aliases;
    names->aliases = alias;
    return alias->spelling;
}

/* I prepend the same prefix to keywords and to any source local that starts
 * with it. Both groups have distinct spellings, even if the prefix repeats.
 */
static inline const char *nl_native_c_local_name(NativeLocalNames *names, const char *name) {
    const size_t width = sizeof(NL_NATIVE_KEYWORD_PREFIX) - 1;
    const char *keyword = nl_native_c_keyword_name(name);
    if (keyword == name &&
        (!name || strncmp(name, NL_NATIVE_KEYWORD_PREFIX, width) != 0)) {
        return name;
    }
    if (keyword != name && names->prefix_length == width) return keyword;
    return nl_native_c_binding_alias(names, name, false);
}

static inline void nl_native_c_free_local_names(NativeLocalNames *names) {
    while (names->aliases) {
        NativeLocalAlias *alias = names->aliases;
        names->aliases = alias->next;
        free(alias);
    }
}

#endif
