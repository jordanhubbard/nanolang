/* I keep partial payload cleanup separate from retained array storage. */
#define main original_ephemeral_cases_main
#include "support/ephemeral_array_cases.inc"
#undef main

static void free_record(StructValue *record) {
    if (!record) return;
    for (int i = 0; i < record->field_count; ++i) {
        Value value = record->field_values[i];
        if (value.type == VAL_STRUCT) free_record(value.as.struct_val);
        else if (value.type == VAL_STRING) {
            if (gc_is_managed(value.as.string_val)) gc_release(value.as.string_val);
            else free(value.as.string_val);
        }
    }
    release_struct_carrier_names(record); free(record->field_values); free(record);
}

static void main_shadow(Fixture f) {
    ASTNode **items = calloc((size_t)f.program->as.program.count, sizeof *items); assert(items);
    ASTNode view = *f.program; view.as.program.items = items; view.as.program.count = 0;
    for (int i = 0; i < f.program->as.program.count; ++i) {
        ASTNode *item = f.program->as.program.items[i];
        if (item->type == AST_LET && !strcmp(item->as.let.name, "base")) continue;
        if (item->type == AST_SHADOW && strcmp(item->as.shadow.function_name, "main")) continue;
        items[view.as.program.count++] = item;
    }
    assert(run_shadow_tests(&view, f.env, false)); free(items);
}

static void partial(const char *mode, size_t expected) {
    bool record = !strcmp(mode, "record") || !strcmp(mode, "nested-record");
    bool nested = !strcmp(mode, "nested-record");
    bool string = !strcmp(mode, "string");
    bool first = !strcmp(mode, "first-element");
    assert(record || string || first || !strcmp(mode, "scalar"));
    char source[4096];
    if (record) {
        int n = snprintf(source, sizeof source,
            "%s struct Point { text: string%s } "
            "let base: Point = Point { text: \"unused\"%s } "
            "effect Stop { point : void -> Point } "
            "fn point() -> Point { return perform Stop.point() } "
            "shadow point { assert (== (owner) 7) } "
            "fn build() -> int { let xs: array<Point> = [base, (point)] return 99 } "
            "shadow build { assert (== (owner) 7) } "
            "fn owner() -> int { let ignored = handle { (build) } with { point -> { return 7 } } return 99 } "
            "shadow owner { assert (== (owner) 7) } "
            "fn main() -> int { return (owner) } shadow main { assert (== (main) 7) }",
            nested ? "struct Leaf { text: string }" : "", nested ? ", child: Leaf" : "",
            nested ? ", child: Leaf { text: \"unused\" }" : "");
        assert(n > 0 && (size_t)n < sizeof source);
    } else {
        const char *type = string ? "string" : "int";
        const char *literal = string ? "\"owned\", (value)" : first ? "(value), 1" : "1, (value)";
        int n = snprintf(source, sizeof source,
            "effect Stop { value : void -> %s } "
            "fn value() -> %s { return perform Stop.value() } "
            "shadow value { assert (== (owner) 7) } "
            "fn build() -> int { let xs: array<%s> = [%s] return 99 } "
            "shadow build { assert (== (owner) 7) } "
            "fn owner() -> int { let ignored = handle { (build) } with { value -> { return 7 } } return 99 } "
            "shadow owner { assert (== (owner) 7) } "
            "fn main() -> int { return (owner) } shadow main { assert (== (main) 7) }",
            type,type,type,literal);
        assert(n > 0 && (size_t)n < sizeof source);
    }
    Fixture f = load(source);
    Value base = create_void();
    if (record) {
        Value text = create_void(); text.type = VAL_STRING; text.as.string_val = "kept";
        Value values[2] = {text,create_void()}; char *names[] = {"text","child"};
        if (nested) {
            Value child_text = text; child_text.as.string_val = "nested";
            char *child_names[] = {"text"};
            values[1] = create_struct("Leaf", child_names, &child_text, 1);
        }
        base = create_struct("Point", names, values, nested ? 2 : 1);
        if (nested) free_record(values[1].as.struct_val);
        Symbol *binding = env_get_var(f.env, "base"); assert(binding);
        binding->value = base; binding->type = TYPE_BORROW_SHARED;
    }
    main_shadow(f);
    size_t before = env_static_array_reclaim_count(); env_clear_variables(f.env);
    size_t actual = env_static_array_reclaim_count()-before; assert(actual == expected);
    if (record) {
        assert(base.as.struct_val->field_values[0].type == VAL_STRING);
        assert(!strcmp(base.as.struct_val->field_values[0].as.string_val,"kept"));
        if (nested) assert(!strcmp(base.as.struct_val->field_values[1].as.struct_val->field_values[0].as.string_val,"nested"));
        free_record(base.as.struct_val);
    }
    release(f);
    printf("{\"case\":\"partial-%s\",\"expected_reclaims\":%zu,\"actual_reclaims\":%zu}\n",mode,expected,actual);
}

static void callback(const char *mode, size_t expected) {
    bool escape = strstr(mode,"-escape") != NULL;
    const char *operation = !strncmp(mode,"map-",4) ? "(map [1, 2, 3] visit)" :
        !strncmp(mode,"filter-",7) ? "(filter [1, 2, 3] keep)" : "(reduce [1, 2, 3] 0 combine)";
    assert(!strncmp(mode,"map-",4) || !strncmp(mode,"filter-",7) || !strncmp(mode,"reduce-",7));
    char source[4096];
    int n=snprintf(source,sizeof source,
        "effect Stop { stop : int -> int } let mut calls: int = 0 "
        "fn visit(x: int) -> int { set calls (+ calls 1) let held: array<int> = [x] "
        "if (== x 2) { return perform Stop.stop(7) } return (at held 0) } "
        "shadow visit { assert (== (owner) %d) } "
        "fn keep(x: int) -> bool { return (> (visit x) 0) } shadow keep { assert (== (owner) %d) } "
        "fn combine(acc: int, x: int) -> int { return (+ acc (visit x)) } shadow combine { assert (== (owner) %d) } "
        "fn owner() -> int { let ignored = handle { %s } with { stop n -> { %s } } return 99 } "
        "shadow owner { assert (== (owner) %d) } "
        "fn main() -> int { return (owner) } shadow main { assert (== (main) %d) assert (== calls %d) }",
        escape?7:99,escape?7:99,escape?7:99,operation,escape?"return n":"n",escape?7:99,escape?7:99,escape?2:3);
    assert(n>0 && (size_t)n<sizeof source);
    Fixture f=load(source); main_shadow(f);
    size_t before=env_static_array_reclaim_count(); env_clear_variables(f.env);
    size_t actual=env_static_array_reclaim_count()-before; assert(actual==expected);
    release(f);
    printf("{\"case\":\"callback-%s\",\"expected_reclaims\":%zu,\"actual_reclaims\":%zu}\n",mode,expected,actual);
}

int main(int argc,char **argv) {
    assert(argc==3); char *end=NULL; unsigned long expected=strtoul(argv[2],&end,10);
    assert(end && !*end && expected<=8);
    if (!strncmp(argv[1],"map-",4) || !strncmp(argv[1],"filter-",7) || !strncmp(argv[1],"reduce-",7)) callback(argv[1],expected);
    else partial(argv[1],expected);
    return 0;
}
