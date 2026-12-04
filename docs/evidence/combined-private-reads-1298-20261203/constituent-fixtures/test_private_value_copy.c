/* I preserve deep ownership while observing only the private Value-array copy. */
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif
#include "../src/nanolang.h"
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
typedef struct { const Value *from; size_t bytes, calls; } CopyWatch;
static CopyWatch watched[2];
static void *checked_value_copy(void *, const void *, size_t);
#pragma push_macro("memcpy")
#undef memcpy
#define memcpy checked_value_copy
#include "../src/env.c"
#undef memcpy
#pragma pop_macro("memcpy")
static void *checked_value_copy(void *to, const void *from, size_t bytes) {
    for (size_t i = 0; i < 2; ++i) {
        if (watched[i].from && from == watched[i].from && bytes == watched[i].bytes) {
            uintptr_t a = (uintptr_t)to, b = (uintptr_t)from;
            assert(bytes <= UINTPTR_MAX - a && bytes <= UINTPTR_MAX - b);
            assert(a + bytes <= b || b + bytes <= a);
            ++watched[i].calls;
        }
    }
    return memcpy(to, from, bytes);
}
int g_argc;
char **g_argv;
#if defined(NANO_PRIVATE_VALUE_COPY) && !defined(NANO_DISABLE_PRIVATE_VALUE_COPY)
#define COPY_EXPECTED 1
#else
#define COPY_EXPECTED 0
#endif
static void reset_watch(void) { memset(watched, 0, sizeof watched); }
static void watch_record(size_t index, StructValue *source) {
    watched[index] = (CopyWatch){source->field_values, (size_t)source->field_count * sizeof(Value), 0};
}
static void release_value(Value value) {
    if (value.type == VAL_STRUCT && value.as.struct_val) {
        StructValue *r = value.as.struct_val;
        for (int i = 0; i < r->field_count; ++i) release_value(r->field_values[i]);
        release_struct_carrier_names(r); free(r->field_values); free(r);
    } else if (value.type == VAL_STRING) {
        if (gc_is_managed(value.as.string_val)) gc_release(value.as.string_val);
        else free(value.as.string_val);
    } else if (value.type == VAL_FUNCTION) {
        free(value.as.function_val.function_name);
        free_function_signature(value.as.function_val.signature);
    }
}
static Value bind_copy(Environment *env, Value input) {
    int before = env->symbol_count;
    env_define_runtime_var(env, "bound", TYPE_STRUCT, false, input);
    assert(env->symbol_count == before + 1);
    Value result = env->symbols[before].value;
    assert(result.type == VAL_STRUCT && result.as.struct_val != input.as.struct_val);
    assert(result.as.struct_val->field_values != input.as.struct_val->field_values);
    return result;
}
static void drop_bindings(Environment *env) {
    env_symbol_index_invalidate(env);
    for (int i = 0; i < env->symbol_count; ++i) {
        free(env->symbols[i].name); free(env->symbols[i].struct_type_name);
    }
    env->symbol_count = 0;
}
static Value scalar_input(int count) {
    char **names = count ? calloc((size_t)count, sizeof *names) : NULL;
    Value *values = count ? calloc((size_t)count, sizeof *values) : NULL;
    assert(!count || (names && values));
    for (int i = 0; i < count; ++i) { names[i] = "number"; values[i] = create_int(i + 7); }
    Value input = create_struct("ValueInput", names, values, count);
    free(names); free(values); return input;
}
static void raw_flags(void) {
    static int targets[2]; size_t copies = 0;
    for (unsigned flags = 0; flags < 16; ++flags) {
        Value source = create_int(123);
        source.is_return = (flags & 1) != 0;
        source.is_break = (flags & 2) != 0;
        source.is_continue = (flags & 4) != 0;
        source.return_target = source.is_return ? &targets[(flags >> 3) & 1] : NULL;
        char *names[] = {"number", "fraction", "truth"};
        Value fields[] = {source, create_float(3.5), create_bool(true)};
        Value input = create_struct("RawFlags", names, fields, 3);
        Environment *env = create_environment(); reset_watch(); watch_record(0, input.as.struct_val);
        Value copy = bind_copy(env, input), field = copy.as.struct_val->field_values[0];
        assert(watched[0].calls == COPY_EXPECTED); copies += watched[0].calls;
        assert(field.type == VAL_INT && field.as.int_val == 123);
        assert(field.is_return == source.is_return && field.is_break == source.is_break);
        assert(field.is_continue == source.is_continue && field.return_target == source.return_target);
        assert(copy.as.struct_val->field_values[1].type == VAL_FLOAT);
        assert(copy.as.struct_val->field_values[1].as.float_val == 3.5);
        assert(copy.as.struct_val->field_values[2].type == VAL_BOOL);
        assert(copy.as.struct_val->field_values[2].as.bool_val);
        input.as.struct_val->field_values[0].as.int_val = -1; release_value(input);
        assert(copy.as.struct_val->field_values[0].as.int_val == 123); free_environment(env);
    }
    printf("{\"raw_flag_cases\":16,\"value_copy_calls\":%zu}\n", copies);
}
static void managed_aliases_and_export(void) {
    char *leaf_names[] = {"number"}; Value number = create_int(42);
    Value leaf = create_struct("ValueLeaf", leaf_names, &number, 1);
    FunctionSignature *signature = calloc(1, sizeof *signature); assert(signature);
    signature->param_count = 1; signature->param_types = malloc(sizeof *signature->param_types);
    assert(signature->param_types); signature->param_types[0] = TYPE_INT; signature->return_type = TYPE_INT;
    Value callback = create_function("value_callback", signature), text = create_string("stable");
    Value absent = {0}; absent.type = VAL_STRUCT; absent.is_return = true; absent.return_target = &watched;
    char *names[] = {"text_a", "text_b", "callback", "child_a", "child_b", "absent"};
    Value fields[] = {text, text, callback, leaf, leaf, absent};
    Value input = create_struct("ValueManaged", names, fields, 6);
    release_value(text); release_value(callback); release_value(leaf);
    StructValue *source = input.as.struct_val;
    Value saved_text = source->field_values[1], saved_leaf = source->field_values[4];
    source->field_values[1] = source->field_values[0]; source->field_values[4] = source->field_values[3];
    Environment *env = create_environment(); reset_watch(); watch_record(0, source);
    Value copy = bind_copy(env, input); size_t copies = watched[0].calls; assert(copies == COPY_EXPECTED);
    source->field_values[1] = saved_text; source->field_values[4] = saved_leaf;
    Value *values = copy.as.struct_val->field_values;
    assert(values[0].as.string_val != source->field_values[0].as.string_val);
    assert(values[0].as.string_val != values[1].as.string_val);
    assert(values[2].as.function_val.function_name != source->field_values[2].as.function_val.function_name);
    assert(values[2].as.function_val.signature != source->field_values[2].as.function_val.signature);
    assert(values[2].as.function_val.signature->param_types != source->field_values[2].as.function_val.signature->param_types);
    assert(values[3].as.struct_val != source->field_values[3].as.struct_val);
    assert(values[3].as.struct_val != values[4].as.struct_val);
    assert(values[5].type == VAL_STRUCT && !values[5].as.struct_val && values[5].is_return);
    assert(values[5].return_target == absent.return_target);
    source->field_values[0].as.string_val[0] = 'X';
    source->field_values[2].as.function_val.function_name[0] = 'X';
    source->field_values[2].as.function_val.signature->param_types[0] = TYPE_BOOL;
    source->field_values[3].as.struct_val->field_values[0].as.int_val = -1;
    release_value(input); drop_bindings(env); env_export_c_value(env, &copy); free_environment(env);
    values = copy.as.struct_val->field_values;
    assert(!strcmp(values[0].as.string_val, "stable") && !strcmp(values[1].as.string_val, "stable"));
    assert(!strcmp(values[2].as.function_val.function_name, "value_callback"));
    assert(values[2].as.function_val.signature->param_types[0] == TYPE_INT);
    assert(values[3].as.struct_val->field_values[0].as.int_val == 42);
    assert(values[4].as.struct_val->field_values[0].as.int_val == 42);
    release_value(copy);
    printf("{\"managed_alias_export_cases\":1,\"value_copy_calls\":%zu}\n", copies);
}
static void fallbacks(void) {
    size_t copies = 0; Value raw = create_int(7); char *names[] = {"number"};
    reset_watch(); watched[0] = (CopyWatch){&raw, sizeof raw, 0};
    Value input = create_struct("ValuePublic", names, &raw, 1);
    assert(watched[0].calls == 0); copies += watched[0].calls; release_value(input);
    Environment *env = create_environment(); reset_watch(); watched[0] = (CopyWatch){&raw, sizeof raw, 0};
    (void)env_create_owned_struct(env, "ValuePublicOwned", names, &raw, 1);
    assert(watched[0].calls == 0); copies += watched[0].calls; free_environment(env);
    for (int mode = 0; mode < 3; ++mode) {
        int count = mode == 0 ? 0 : mode == 1 ? 1000 : 2;
        input = scalar_input(count); env = create_environment();
        if (mode == 2) { assert(env_carrier_enable(env)); assert(env_carrier_enable_collection(env, NULL, 0)); }
        reset_watch(); watch_record(0, input.as.struct_val);
        Value value = bind_copy(env, input); assert(value.as.struct_val->field_count == count);
        assert(watched[0].calls == 0); copies += watched[0].calls;
        if (count) assert(value.as.struct_val->field_values[count - 1].as.int_val == count + 6);
        free_environment(env); release_value(input);
    }
    printf("{\"public_zero_large_carrier_cases\":5,\"value_copy_calls\":%zu}\n", copies);
}
static void nested_fallbacks(void) {
    size_t outer_copies = 0, inner_copies = 0;
    for (int mode = 0; mode < 2; ++mode) {
        Value input;
        if (!mode) {
            Value large = scalar_input(1000); char *names[] = {"child"};
            input = create_struct("ValueParent", names, &large, 1); release_value(large);
        } else {
            input = scalar_input(1000); input.as.struct_val->field_values[0] = scalar_input(2);
        }
        StructValue *source = input.as.struct_val, *child = source->field_values[0].as.struct_val;
        Environment *env = create_environment(); reset_watch(); watch_record(0, source); watch_record(1, child);
        Value value = bind_copy(env, input); StructValue *copy_child = value.as.struct_val->field_values[0].as.struct_val;
        assert(copy_child != child && copy_child->field_values != child->field_values);
        assert(copy_child->field_values[0].as.int_val == 7);
        assert(watched[0].calls == (size_t)(!mode && COPY_EXPECTED));
        assert(watched[1].calls == (size_t)(mode && COPY_EXPECTED));
        outer_copies += watched[0].calls; inner_copies += watched[1].calls;
        release_value(input); assert(copy_child->field_values[0].as.int_val == 7); free_environment(env);
    }
    printf("{\"nested_fallback_cases\":2,\"outer_copy_calls\":%zu,\"inner_copy_calls\":%zu}\n", outer_copies, inner_copies);
}
static void exact_spans(bool protected_page) {
    long page_size = sysconf(_SC_PAGESIZE); assert(page_size > 0); size_t page = (size_t)page_size, copies = 0;
    for (int count = 1; count <= 16; ++count) {
        size_t bytes = (size_t)count * sizeof(Value); assert(bytes < page);
        char *mapping = protected_page ? mmap(NULL, page * 2, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0) : NULL;
        assert(!protected_page || mapping != MAP_FAILED);
        if (protected_page) assert(mprotect(mapping + page, page, PROT_NONE) == 0);
        Value *values = protected_page ? (Value *)(mapping + page - bytes) : malloc(bytes); assert(values);
        char **names = calloc((size_t)count, sizeof *names); assert(names);
        for (int i = 0; i < count; ++i) { values[i] = create_int(i + 7); names[i] = "number"; }
        StructValue source = {.struct_name="ValueProtected", .field_names=names, .field_values=values, .field_count=count};
        Value input = {0}; input.type = VAL_STRUCT; input.as.struct_val = &source;
        Environment *env = create_environment(); reset_watch(); watch_record(0, &source);
        Value value = bind_copy(env, input); assert(watched[0].calls == COPY_EXPECTED); copies += watched[0].calls;
        if (protected_page) assert(munmap(mapping, page * 2) == 0); else free(values);
        free(names);
        for (int i = 0; i < count; ++i) assert(value.as.struct_val->field_values[i].as.int_val == i + 7);
        free_environment(env);
    }
    printf("{\"%s\":16,\"value_copy_calls\":%zu}\n", protected_page ? "protected_value_spans" : "heap_exact_spans", copies);
}
int main(void) {
    assert(setvbuf(stdout, NULL, _IONBF, 0) == 0);
    raw_flags(); managed_aliases_and_export(); fallbacks(); nested_fallbacks(); exact_spans(true); exact_spans(false);
    reset_watch(); assert(gc_get_stats().num_objects == 0); gc_shutdown();
    printf("{\"private_value_copy\":%d}\n", COPY_EXPECTED);
    puts("I preserve private Value snapshots and all managed ownership boundaries.");
    return 0;
}
