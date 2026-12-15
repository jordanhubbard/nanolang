#ifndef NANO_LIST_INTRINSIC_CONTRACTS_H
#define NANO_LIST_INTRINSIC_CONTRACTS_H
#include "nanoisa/isa.h"
#include <string.h>

typedef struct {
    const char *name;
    uint8_t argc, result, parameters[2];
} NanoListIntrinsicContract;

/* I operate on the selected VM heap, without exposing its pointers to C FFI. */
static const NanoListIntrinsicContract nano_list_intrinsic_contracts[] = {
    {"vm_list_reserve_empty", 2, TAG_VOID, {TAG_ARRAY, TAG_INT}},
    {"vm_list_capacity", 1, TAG_INT, {TAG_ARRAY, TAG_VOID}},
};
static inline const NanoListIntrinsicContract *nano_list_intrinsic_contract(const char *name) {
    if (!name || strncmp(name, "vm_list_", 8)) return NULL;
    for (size_t i = 0; i < sizeof nano_list_intrinsic_contracts / sizeof *nano_list_intrinsic_contracts; ++i)
        if (!strcmp(name, nano_list_intrinsic_contracts[i].name)) return &nano_list_intrinsic_contracts[i];
    return NULL;
}
#endif
