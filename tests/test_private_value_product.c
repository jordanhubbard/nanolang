/* I exercise the real env.o without including or interposing its source. */
#include "../src/nanolang.h"
#include "../src/runtime/gc.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
#ifdef NDEBUG
#error I require my production ownership assertions.
#endif
int g_argc;
char **g_argv;
int main(void) {
    Value array_value = create_array(VAL_INT, 2, 2);
    Array *array = array_value.as.array_val;
    assert(array && array->data);
    ((long long *)array->data)[0] = 17; ((long long *)array->data)[1] = 23;
    char *union_names[] = {"tag"}; Value union_fields[] = {create_int(31)};
    UnionValue variant = {.union_name="Choice", .variant_index=0, .variant_name="Some",
        .field_names=union_names, .field_values=union_fields, .field_count=1};
    Type parameter = TYPE_INT;
    FunctionSignature signature = {.param_count=1, .param_types=&parameter, .return_type=TYPE_INT};
    char text[] = "stable", callable[] = "callback";
    char *child_names[] = {"number"}; Value child_fields[] = {create_int(42)};
    StructValue child = {.struct_name="Child", .field_names=child_names,
        .field_values=child_fields, .field_count=1};
    char *names[] = {"text", "action", "child", "array", "nothing", "choice", "number"};
    Value fields[] = {{.type=VAL_STRING, .as.string_val=text},
        {.type=VAL_FUNCTION, .as.function_val={callable, &signature}},
        {.type=VAL_STRUCT, .as.struct_val=&child}, {.type=VAL_ARRAY, .as.array_val=array},
        create_void(), {.type=VAL_UNION, .as.union_val=&variant}, create_int(99)};
    StructValue source = {.struct_name="Mixed", .field_names=names, .field_values=fields, .field_count=7};
    Value input = {.type=VAL_STRUCT, .as.struct_val=&source};
    Environment *env = create_environment();
    env_define_runtime_var(env, "first", TYPE_STRUCT, false, input);
    Value first = env_get_var(env, "first")->value;
    env_define_runtime_var(env, "second", TYPE_STRUCT, false, first);
    Value second = env_get_var(env, "second")->value;
    assert(env_journal_owns(env, first) && env_journal_owns(env, second));
    Value *a = first.as.struct_val->field_values, *b = second.as.struct_val->field_values;
    assert(first.as.struct_val != second.as.struct_val && a != b && a != fields && b != fields);
    assert(a[0].as.string_val != b[0].as.string_val && a[0].as.string_val != text);
    assert(a[1].as.function_val.signature != b[1].as.function_val.signature);
    assert(a[1].as.function_val.signature->param_types != b[1].as.function_val.signature->param_types);
    assert(a[2].as.struct_val != b[2].as.struct_val && a[2].as.struct_val != &child);
    text[0] = callable[0] = 'X'; parameter = TYPE_BOOL; child_fields[0] = create_int(-1);
    b[0].as.string_val[0] = 'Y'; b[1].as.function_val.signature->param_types[0] = TYPE_FLOAT;
    b[2].as.struct_val->field_values[0] = create_int(-2); b[6] = create_int(-2);
    assert(!strcmp(a[0].as.string_val, "stable"));
    assert(!strcmp(a[1].as.function_val.function_name, "callback"));
    assert(a[1].as.function_val.signature->param_types[0] == TYPE_INT);
    assert(a[2].as.struct_val->field_values[0].as.int_val == 42 && a[6].as.int_val == 99);
    for (int i = 0; i < 2; ++i) {
        Value *v = i ? b : a;
        assert(v[3].type == VAL_ARRAY && v[3].as.array_val == array);
        assert(((long long *)v[3].as.array_val->data)[1] == 23);
        assert(v[4].type == VAL_VOID);
        assert(v[5].type == VAL_UNION && v[5].as.union_val == &variant);
        assert(v[5].as.union_val->field_values[0].as.int_val == 31);
    }
    free_environment(env); assert(gc_get_stats().num_objects == 0); gc_shutdown();
    puts("I preserve mixed same-arena snapshots through production env.o.");
    return 0;
}
