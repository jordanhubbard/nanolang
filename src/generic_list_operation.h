#ifndef NANO_GENERIC_LIST_OPERATION_H
#define NANO_GENERIC_LIST_OPERATION_H

#include "nanolang.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* I inspect compound boundaries without adding type lookups or allocations
 * to ordinary new/get/push/free calls. An existing Box_with identity keeps
 * its capacity getter when that spelling could also name Box's constructor. */
static inline const char *nano_list_operation_suffix(Environment *env, const char *name) {
    if (!name || (strncmp(name, "list_", 5) && strncmp(name, "List_", 5))) return NULL;
    const char *last = strrchr(name, '_');
    if (!last || last <= name + 5) return NULL;
    if (last > name + 8 && !strcmp(last - 3, "_is_empty")) return last - 3;
    if (last <= name + 10 || strcmp(last - 5, "_with_capacity")) return last;
    /* My registered primitive constructors keep their reserved identities. */
    if (!strcmp(name, "list_int_with_capacity") || !strcmp(name, "list_bool_with_capacity") ||
        !strcmp(name, "list_string_with_capacity")) return last - 5;
    char *element = strndup(name + 5, (size_t)(last - name - 5));
    if (!element) { fputs("I cannot retain my list element identity.\n", stderr); exit(1); }
    bool known = env && (env_get_struct(env, element) || env_get_enum(env, element));
    free(element);
    return known ? last : last - 5;
}
#endif
