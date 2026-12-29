#ifndef NANOISA_RECORD_DISPLAY_H
#define NANOISA_RECORD_DISPLAY_H

#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>

/* I carry display labels in optional metadata keyed by ordinary aggregate
 * ordinals. The value is a space-separated type (or type.variant) and field
 * names in declaration order. These labels grant no layout authority. */
static inline void nvm_record_display_key(char key[64], bool is_union,
                                          uint32_t type, uint16_t variant) {
    snprintf(key, 64, "nano.record_display.%c.%u.%u", is_union ? 'u' : 's',
             (unsigned)type, (unsigned)variant);
}

#endif
