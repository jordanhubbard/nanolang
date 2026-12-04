/* I observe my actual partial header, while retaining the original fixture verbatim. */
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif
#include "../src/nanolang.h"
#include <assert.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
static bool construction_active;
static Environment *construction_env;
static StructValue *construction_header;
static const Value *construction_source;
static size_t construction_bytes, unpublished_bulk, unpublished_nested;
static void *construction_malloc(size_t, const char *);
static void *construction_memcpy(void *, const void *, size_t);
#pragma push_macro("memcpy")
#undef memcpy
#define memcpy construction_memcpy
#define malloc(bytes) construction_malloc((bytes), __func__)
#define main retained_private_value_main
#include "test_private_value_copy.c"
#undef main
#undef malloc
#undef memcpy
#pragma pop_macro("memcpy")

static void require_unpublished(void) {
    assert(construction_header && construction_header->field_count == 7);
    Value partial = {0}; partial.type = VAL_STRUCT; partial.as.struct_val = construction_header;
    assert(!env_journal_owns(construction_env, partial));
}
static void *construction_malloc(size_t bytes, const char *caller) {
    void *result = malloc(bytes);
    if (construction_active && !strcmp(caller, "allocate_binding_struct")) {
        assert(bytes == sizeof(StructValue) && result);
        if (!construction_header) construction_header = result;
        else {
            /* My child allocation occurs after STRING and FUNCTION reconstruction,
             * before my parent is journaled; I query the real parent header. */
            require_unpublished();
            assert(!strcmp(construction_header->field_values[0].as.string_val, "stable"));
            assert(construction_header->field_values[1].as.function_val.signature);
            ++unpublished_nested;
        }
    }
    return result;
}
static void *construction_memcpy(void *to, const void *from, size_t bytes) {
    void *result = memcpy(to, from, bytes);
    if (construction_active && from == construction_source && bytes == construction_bytes) {
        assert(construction_header && to == construction_header->field_values);
        require_unpublished(); ++unpublished_bulk;
    }
    return result;
}
static Value observed_binding(Environment *env, Value input) {
    reset_watch(); watch_record(0, input.as.struct_val);
    construction_env = env; construction_header = NULL;
    construction_source = input.as.struct_val->field_values;
    construction_bytes = (size_t)input.as.struct_val->field_count * sizeof(Value);
    unpublished_bulk = unpublished_nested = 0; construction_active = true;
    Value result = bind_copy(env, input);
    construction_active = false;
    assert(result.as.struct_val == construction_header);
    assert(env_journal_owns(env, result));
    assert(watched[0].calls == COPY_EXPECTED && unpublished_bulk == COPY_EXPECTED);
    assert(unpublished_nested == 1);
    return result;
}
int main(void) {
    assert(setvbuf(stdout, NULL, _IONBF, 0) == 0);
    /* ARRAY and UNION are borrowed fields under my existing constructor policy.
     * My environment reclaims the shared heap ARRAY once; the UNION view
     * remains alive through teardown and keeps its separate caller lifetime. */
    Value array_value = create_array(VAL_INT, 2, 2);
    Array *array = array_value.as.array_val;
    assert(array && array->data);
    ((long long *)array->data)[0] = 17; ((long long *)array->data)[1] = 23;
    char *union_names[] = {"tag"}; Value union_fields[] = {create_int(31)};
    UnionValue variant = {.union_name="Choice", .variant_index=0, .variant_name="Some",
        .field_names=union_names, .field_values=union_fields, .field_count=1};
    Type parameter = TYPE_INT;
    FunctionSignature signature = {.param_count=1, .param_types=&parameter, .return_type=TYPE_INT};
    char *child_names[] = {"number"}; Value child_fields[] = {create_int(42)};
    StructValue child = {.struct_name="Child", .field_names=child_names,
        .field_values=child_fields, .field_count=1};
    char *names[] = {"text", "action", "child", "array", "nothing", "choice", "number"};
    Value fields[] = {{.type=VAL_STRING, .as.string_val="stable"},
        {.type=VAL_FUNCTION, .as.function_val={"callback", &signature}},
        {.type=VAL_STRUCT, .as.struct_val=&child}, {.type=VAL_ARRAY, .as.array_val=array},
        create_void(), {.type=VAL_UNION, .as.union_val=&variant}, create_int(99)};
    StructValue source = {.struct_name="Mixed", .field_names=names, .field_values=fields, .field_count=7};
    Value input = {.type=VAL_STRUCT, .as.struct_val=&source};
    Environment *env = create_environment();
    Value first = observed_binding(env, input), second = observed_binding(env, first);
    assert(env_journal_owns(env, first) && env_journal_owns(env, second));
    Value *a = first.as.struct_val->field_values, *b = second.as.struct_val->field_values;
    uintptr_t lo = (uintptr_t)a, hi = (uintptr_t)b; size_t bytes = 7 * sizeof(Value);
    assert(lo <= UINTPTR_MAX - bytes && hi <= UINTPTR_MAX - bytes);
    assert(lo + bytes <= hi || hi + bytes <= lo);
    assert(a[0].as.string_val != b[0].as.string_val && !strcmp(a[0].as.string_val, "stable"));
    assert(a[1].as.function_val.signature != b[1].as.function_val.signature);
    assert(a[1].as.function_val.signature->param_types != b[1].as.function_val.signature->param_types);
    assert(a[2].as.struct_val != b[2].as.struct_val);
    for (int i = 0; i < 2; ++i) {
        Value *v = i ? b : a;
        assert(v[3].type == VAL_ARRAY && v[3].as.array_val == array);
        assert(((long long *)v[3].as.array_val->data)[1] == 23);
        assert(v[4].type == VAL_VOID);
        assert(v[5].type == VAL_UNION && v[5].as.union_val == &variant);
        assert(v[5].as.union_val->field_values[0].as.int_val == 31);
        assert(v[6].type == VAL_INT && v[6].as.int_val == 99);
    }
    b[0].as.string_val[0] = 'X'; b[1].as.function_val.signature->param_types[0] = TYPE_BOOL;
    b[2].as.struct_val->field_values[0].as.int_val = -1; b[6].as.int_val = -1;
    assert(!strcmp(a[0].as.string_val, "stable"));
    assert(a[1].as.function_val.signature->param_types[0] == TYPE_INT);
    assert(a[2].as.struct_val->field_values[0].as.int_val == 42 && a[6].as.int_val == 99);
    assert(fields[6].as.int_val == 99 && child_fields[0].as.int_val == 42);
    free_environment(env); reset_watch(); assert(gc_get_stats().num_objects == 0); gc_shutdown();
    printf("{\"mixed_same_arena_cases\":2,\"unpublished_nested_per_case\":1,\"bulk_per_case\":%d}\n", COPY_EXPECTED);
    return 0;
}
