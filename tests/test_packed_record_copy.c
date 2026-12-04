/* I preserve independent metadata through canonical and edited source layouts. */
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
static const void *watched_names;
static size_t watched_size, packed_copy_calls;
static void *checked_metadata_copy(void *, const void *, size_t);
#pragma push_macro("memcpy")
#undef memcpy
#define memcpy checked_metadata_copy
#include "../src/env.c"
#undef memcpy
#pragma pop_macro("memcpy")
static void *checked_metadata_copy(void *to, const void *from, size_t size) {
    if (from == watched_names && size == watched_size) ++packed_copy_calls;
    return memcpy(to, from, size);
}
int g_argc;
char **g_argv;
#if defined(NANO_PACKED_RECORD_COPY) && !defined(NANO_DISABLE_PACKED_RECORD_COPY)
#define PACKED_EXPECTED 1
#else
#define PACKED_EXPECTED 0
#endif
static Value bind_copy(Environment *env, Value input) {
    env_define_runtime_var(env, "bound", TYPE_STRUCT, false, input);
    Value result = env->symbols[env->symbol_count - 1].value;
    assert(result.type == VAL_STRUCT && result.as.struct_val != input.as.struct_val);
    return result;
}
static void release_input(StructValue *record) {
    release_struct_carrier_names(record); free(record->field_values); free(record);
}
static void metadata_case(int mode) {
    char *fields[] = {"alpha00", "bravo00"};
    Value values[] = {create_int(17), create_int(29)};
    Value input = create_struct("Carrier", fields, values, 2);
    StructValue *source = input.as.struct_val;
    char *first = source->field_names[0], *second = source->field_names[1];
    char replacement[] = "outside";
    if (mode == 1) source->struct_name[0] = 'X';
    if (mode == 2) source->struct_name[3] = '\0';
    if (mode == 3) first[3] = '\0';
    if (mode == 4) second[3] = '\0';
    if (mode == 5) { source->field_names[0] = second; source->field_names[1] = first; }
    if (mode == 6) source->field_names[0] = replacement;
    if (mode == 7) source->packed_names = false;
    bool canonical = mode == 0 || mode == 1 || mode == 4;
#ifdef NANO_PACKED_RECORD_COPY
    bool actual = false;
    StructCarrierLayout layout = struct_carrier_layout_source(source->struct_name,
        source->field_names, 2, source, &actual);
    assert(actual == canonical);
#else
    StructCarrierLayout layout = struct_carrier_layout(source->struct_name, source->field_names, 2);
#endif
    watched_names = source->struct_name;
    watched_size = layout.names - 2 * sizeof(char *); packed_copy_calls = 0;
    Environment *env = create_environment();
    Value result = bind_copy(env, input); StructValue *copy = result.as.struct_val;
    watched_names = NULL;
    assert(packed_copy_calls == (size_t)(canonical && PACKED_EXPECTED));
    assert(copy->field_names != source->field_names && copy->struct_name != source->struct_name);
    assert(copy->field_values != source->field_values && copy->packed_names);
    assert(!strcmp(copy->struct_name, source->struct_name));
    for (int i = 0; i < 2; ++i) {
        assert(copy->field_names[i] != source->field_names[i]);
        assert(!strcmp(copy->field_names[i], source->field_names[i]));
        assert(copy->field_values[i].as.int_val == values[i].as.int_val);
    }
    char old = source->field_names[0][0]; copy->field_names[0][0] = 'Z';
    assert(source->field_names[0][0] == old);
    source->struct_name[0] = 'Y'; assert(copy->struct_name[0] != 'Y');
    source->field_names[0] = first; source->field_names[1] = second; source->packed_names = true;
    release_input(source);
    assert(copy->field_values[0].as.int_val == 17 && copy->field_names[0][0] == 'Z');
    free_environment(env);
    printf("{\"layout_case\":%d,\"canonical\":%s,\"single_copy\":%zu}\n",
        mode, canonical ? "true" : "false", packed_copy_calls);
}
static void empty_and_large(void) {
    for (int count = 0; count <= 1000; count += 1000) {
        char **names = count ? calloc((size_t)count, sizeof *names) : NULL;
        Value *values = count ? calloc((size_t)count, sizeof *values) : NULL;
        for (int i = 0; i < count; ++i) { names[i] = "field00"; values[i] = create_int(i); }
        Value input = create_struct("Carrier", names, values, count);
        free(names); free(values);
        Environment *env = create_environment(); Value result = bind_copy(env, input);
        assert(result.as.struct_val->field_count == count);
        if (count) assert(result.as.struct_val->field_values[999].as.int_val == 999);
        release_input(input.as.struct_val);
        assert(!strcmp(result.as.struct_val->struct_name, "Carrier"));
        free_environment(env);
    }
    puts("{\"empty_and_oversized\":2}");
}
static void protected_names(void) {
    long measured = sysconf(_SC_PAGESIZE); assert(measured > 256);
    size_t page = (size_t)measured, cases = 0;
    for (size_t last = 8; last <= 128; last += 8) {
        char *mapping = mmap(NULL, page * 2, PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        assert(mapping != MAP_FAILED && mprotect(mapping + page, page, PROT_NONE) == 0);
        size_t size = 2 * sizeof(char *) + 16 + last;
        char **fields = (void *)(mapping + page - size);
        char *name = (char *)(fields + 2);
        memcpy(name, "Carrier", 8); fields[0] = name + 8; memcpy(fields[0], "alpha00", 8);
        fields[1] = name + 16; memset(fields[1], 'b', last - 1); fields[1][last - 1] = '\0';
        Value values[] = {create_int(5), create_int(7)};
        StructValue source = {.struct_name=name,.field_names=fields,.field_values=values,
            .field_count=2,.packed_names=true};
        Value input = {.type=VAL_STRUCT}; input.as.struct_val = &source;
        Environment *env = create_environment(); Value result = bind_copy(env, input);
        assert(munmap(mapping, page * 2) == 0);
        StructValue *copy = result.as.struct_val;
        assert(!strcmp(copy->struct_name, "Carrier") && !strcmp(copy->field_names[0], "alpha00"));
        assert(strlen(copy->field_names[1]) == last - 1 && copy->field_values[1].as.int_val == 7);
        free_environment(env); ++cases;
    }
    printf("{\"protected_packed_spans\":%zu}\n", cases);
}
int main(void) {
    for (int mode = 0; mode < 8; ++mode) metadata_case(mode);
    empty_and_large(); protected_names();
    printf("{\"packed_record_copy\":%d}\n", PACKED_EXPECTED);
    puts("I preserve independent packed record metadata and every fallback.");
    return 0;
}
