#include <stdint.h>
#include <string.h>

/* I compute the 32-bit FNV-1a hash of a NUL-terminated string. */
int64_t nl_fnv1a32(const char *text) {
    uint32_t hash = 2166136261u;
    if (!text) return (int64_t)hash;
    for (const unsigned char *p = (const unsigned char *)text; *p; ++p) {
        hash ^= (uint32_t)*p;
        hash *= 16777619u;
    }
    return (int64_t)hash;
}

/* I count bytes equal to a value in a string. */
int64_t nl_count_byte(const char *text, int64_t value) {
    int64_t count = 0;
    if (!text) return 0;
    for (const unsigned char *p = (const unsigned char *)text; *p; ++p) {
        if ((int64_t)*p == value) ++count;
    }
    return count;
}
