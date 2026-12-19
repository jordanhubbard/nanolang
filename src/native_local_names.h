#ifndef NANOLANG_NATIVE_LOCAL_NAMES_H
#define NANOLANG_NATIVE_LOCAL_NAMES_H

#include <stddef.h>
#include <string.h>

/*
 * I give a NanoLang local or parameter a private C spelling when its legal
 * NanoLang name is a C keyword (issue #1254). `let signed: array<int> = ...`
 * is a valid NanoLang binding, but raw `signed` is not a C identifier.
 *
 * I only change native storage spellings. Source names, AST/environment
 * names and diagnostic locations stay untouched. The mapping is a pure
 * function of the name, so every declaration and every reference of a local
 * agrees on one spelling regardless of scope. Global storage and foreign
 * symbol ABI are not routed through this policy (#1181 owns globals).
 *
 * Private spellings use the existing `__nl_` prefix that my emitter already
 * reserves for its own temporaries (`__nl_arg_*`, `__nl_underscore_*`).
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
    X(asm) X(__asm) X(__asm__) X(__attribute) X(__attribute__) \
    X(__auto_type) X(__builtin_offsetof) X(__builtin_va_arg) X(__complex__) \
    X(__const) X(__const__) X(__extension__) X(__imag__) X(__inline) \
    X(__inline__) X(__label__) X(__real__) X(__restrict) X(__restrict__) \
    X(__signed) X(__signed__) X(__thread) X(__typeof) X(__typeof__) \
    X(__volatile) X(__volatile__) \
    X(NULL)

/* I return the C spelling for a NanoLang local/parameter name. */
static inline const char *nl_native_c_local_name(const char *name) {
    if (!name) return name;
#define NL_NATIVE_KEYWORD_CASE(kw) \
    if (strcmp(name, #kw) == 0) return NL_NATIVE_KEYWORD_PREFIX #kw;
    NL_NATIVE_C_KEYWORDS(NL_NATIVE_KEYWORD_CASE)
#ifdef _WIN32
    NL_NATIVE_KEYWORD_CASE(stdin)
    NL_NATIVE_KEYWORD_CASE(stdout)
    NL_NATIVE_KEYWORD_CASE(stderr)
#endif
#undef NL_NATIVE_KEYWORD_CASE
    return name;
}

/*
 * I return the C member spelling for a NanoLang struct or union field
 * (issue #1632). `struct Box { default: int }` and
 * `union Shape { Small { volatile: int } }` are legal NanoLang records, but
 * raw `default` and `volatile` are not C member names.
 *
 * Fields use the same keyword table and the same `__nl_kw_` prefix as locals,
 * so one pure function of the name decides the spelling for every member
 * declaration, field read and write, constructor designator, match payload
 * and generated helper. Source names stay untouched: diagnostics, to-string
 * labels and reflection strings still print `default`. Every name that is
 * already a legal C member maps to itself, so the native layout of every
 * record that compiled before is unchanged; only keyword fields, which never
 * compiled natively, gain a `__nl_kw_` member name in the emitted C.
 */
static inline const char *nl_native_c_field_name(const char *name) {
    return nl_native_c_local_name(name);
}

#endif
