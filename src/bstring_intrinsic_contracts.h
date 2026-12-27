#ifndef NANO_BSTRING_INTRINSIC_CONTRACTS_H
#define NANO_BSTRING_INTRINSIC_CONTRACTS_H
#include "nanoisa/isa.h"
#include <string.h>

typedef struct {
    const char *name;
    uint8_t argc, result, parameters[3];
} NanoBStringIntrinsicContract;

/* Closed set of in-process owner-heap binary-string intrinsics.
 * Operates on length-aware VmBString (TAG_BSTRING) values in the selected VM
 * heap without exposing raw heap pointers to C FFI or admitting arbitrary
 * foreign calls. */
static const NanoBStringIntrinsicContract nano_bstring_intrinsic_contracts[] = {
    {"vm_bstr_new",           1, TAG_BSTRING, {TAG_STRING,  TAG_VOID,    TAG_VOID}},
    {"vm_bstr_new_binary",    1, TAG_BSTRING, {TAG_ARRAY,   TAG_VOID,    TAG_VOID}},
    {"vm_bstr_length",        1, TAG_INT,     {TAG_BSTRING, TAG_VOID,    TAG_VOID}},
    {"vm_bstr_byte_at",       2, TAG_INT,     {TAG_BSTRING, TAG_INT,     TAG_VOID}},
    {"vm_bstr_concat",        2, TAG_BSTRING, {TAG_BSTRING, TAG_BSTRING, TAG_VOID}},
    {"vm_bstr_substring",     3, TAG_BSTRING, {TAG_BSTRING, TAG_INT,     TAG_INT}},
    {"vm_bstr_equals",        2, TAG_BOOL,    {TAG_BSTRING, TAG_BSTRING, TAG_VOID}},
    {"vm_bstr_validate_utf8", 1, TAG_BOOL,    {TAG_BSTRING, TAG_VOID,    TAG_VOID}},
    {"vm_bstr_utf8_length",   1, TAG_INT,     {TAG_BSTRING, TAG_VOID,    TAG_VOID}},
    {"vm_bstr_utf8_char_at",  2, TAG_INT,     {TAG_BSTRING, TAG_INT,     TAG_VOID}},
    {"vm_bstr_to_cstr",       1, TAG_STRING,  {TAG_BSTRING, TAG_VOID,    TAG_VOID}},
    {"vm_bstr_free",          1, TAG_VOID,    {TAG_BSTRING, TAG_VOID,    TAG_VOID}},
};

static inline const NanoBStringIntrinsicContract *nano_bstring_intrinsic_contract(const char *name) {
    if (!name || strncmp(name, "vm_bstr_", 8)) return NULL;
    for (size_t i = 0; i < sizeof nano_bstring_intrinsic_contracts / sizeof *nano_bstring_intrinsic_contracts; ++i)
        if (!strcmp(name, nano_bstring_intrinsic_contracts[i].name)) return &nano_bstring_intrinsic_contracts[i];
    return NULL;
}
#endif
