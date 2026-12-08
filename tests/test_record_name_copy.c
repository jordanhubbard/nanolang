/* I compare exact metadata bytes at unaligned and protected-page boundaries. */
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif
#include "../src/nanolang.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include "../src/env.c"
int g_argc;
char **g_argv;
#if defined(NANO_SHORT_RECORD_NAMES) && !defined(NANO_DISABLE_SHORT_RECORD_NAMES)
#define SHORT_EXPECTED 1
#else
#define SHORT_EXPECTED 0
#endif
static void copy_checked(char *destination, const char *source, size_t size) {
#ifdef NANO_SHORT_RECORD_NAMES
    copy_struct_name_bytes(destination, source, size);
#else
    memcpy(destination, source, size);
#endif
    assert(memcmp(destination, source, size) == 0);
#ifdef NANO_PACKED_NAME_SPANS
    memset(destination, 0x5a, size);
    copy_struct_packed_name_bytes(destination, source, size);
#endif
}
static void fill_name(char *text, size_t size) {
    assert(size > 0);
    for (size_t i = 0; i + 1 < size; ++i) text[i] = (char)('a' + i % 26);
    text[size - 1] = '\0';
}
static void alignment_boundaries(void) {
    unsigned char source[192], destination[192];
    size_t cases = 0;
    for (size_t size = 1; size <= 129; ++size) {
        for (size_t from = 0; from < 16; ++from) {
            for (size_t to = 0; to < 16; ++to) {
                memset(source, 0x7e, sizeof source); memset(destination, 0x5a, sizeof destination);
                fill_name((char *)source + from, size);
                copy_checked((char *)destination + to, (char *)source + from, size);
                assert(memcmp(source + from, destination + to, size) == 0);
                for (size_t i = 0; i < sizeof destination; ++i)
                    if (i < to || i >= to + size) assert(destination[i] == 0x5a);
                ++cases;
            }
        }
    }
    printf("{\"alignment_cases\":%zu}\n", cases);
}
static void protected_boundaries(void) {
    long measured = sysconf(_SC_PAGESIZE); assert(measured > 129);
    size_t page = (size_t)measured;
    char *source = mmap(NULL, page * 2, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    char *destination = mmap(NULL, page * 2, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    assert(source != MAP_FAILED && destination != MAP_FAILED);
    assert(mprotect(source + page, page, PROT_NONE) == 0);
    assert(mprotect(destination + page, page, PROT_NONE) == 0);
    /* I allow an empty span at an inaccessible page without touching it. */
    copy_checked(destination + page, source + page, 0);
    for (size_t size = 1; size <= 129; ++size) {
        char *from = source + page - size, *to = destination + page - size;
        fill_name(from, size); memset(to, 0x5a, size); to[-1] = 0x5a;
        copy_checked(to, from, size);
        assert(memcmp(from, to, size) == 0 && to[-1] == 0x5a);
    }
    assert(munmap(source, page * 2) == 0 && munmap(destination, page * 2) == 0);
    puts("{\"protected_page_cases\":129}");
}
static void independent_public_names(void) {
    char name[129], field[129];
    for (size_t size = 1; size <= sizeof name; ++size) {
        fill_name(name, size); fill_name(field, size);
        char *names[] = {field};
        StructValue *record = allocate_struct_carrier(name, names, 1);
        assert(record && record->packed_names && record->field_count == 1);
        assert(record->struct_name != name && record->field_names[0] != field);
        assert(memcmp(record->struct_name, name, size) == 0);
        assert(memcmp(record->field_names[0], field, size) == 0);
        memset(name, 'X', size); memset(field, 'Y', size);
        assert(strlen(record->struct_name) == size - 1 && strlen(record->field_names[0]) == size - 1);
        for (size_t i = 0; i + 1 < size; ++i) {
            assert(record->struct_name[i] == (char)('a' + i % 26));
            assert(record->field_names[0][i] == (char)('a' + i % 26));
        }
        release_struct_carrier_names(record); free(record->field_values); free(record);
    }
    puts("{\"independent_public_names\":129}");
}
int main(void) {
    alignment_boundaries(); protected_boundaries(); independent_public_names();
    printf("{\"short_name_copy\":%d}\n", SHORT_EXPECTED);
    puts("I complete my record-name copy controls.");
    return 0;
}
