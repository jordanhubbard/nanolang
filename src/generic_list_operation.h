#ifndef NANO_GENERIC_LIST_OPERATION_H
#define NANO_GENERIC_LIST_OPERATION_H

#include "nanolang.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* I preserve an existing longest element identity before trying a compound
 * operation. A record named Box_with keeps its ordinary capacity getter. */
static inline const char *nano_list_operation_suffix(Environment *env, const char *name) {
    if (!name || (strncmp(name, "list_", 5) && strncmp(name, "List_", 5))) return NULL;
    const char *last = strrchr(name, '_');
    if (!last || last <= name + 5) return NULL;
    char *element = strndup(name + 5, (size_t)(last - name - 5));
    if (!element) { fputs("I cannot retain my list element identity.\n", stderr); exit(1); }
    bool known = env && (env_get_struct(env, element) || env_get_enum(env, element));
    free(element);
    /* An element ending in _is does not turn is_empty into an empty operation. */
    if (known && strcmp(last, "_empty")) return last;
    const char *compounds[] = {"_with_capacity", "_is_empty"};
    size_t length = strlen(name);
    for (size_t i = 0; i < sizeof compounds / sizeof *compounds; ++i) {
        size_t suffix_length = strlen(compounds[i]);
        if (length > suffix_length + 5 && !strcmp(name + length - suffix_length, compounds[i]))
            return name + length - suffix_length;
    }
    return last;
}
#endif
