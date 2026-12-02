/* I measure a proposed read-only proof while my original binder still copies. */
#define main original_eval_suite_main
#include "test_eval.c"
#undef main
#include "../src/eval/carrier_runtime.h"
#include "../src/eval/readonly_record_calls.h"
#include "../src/eval/readonly_record_census.h"

static const char *census_prefix =
"struct CensusLeaf { text: string }\n"
"struct CensusRecord { number: int, text: string, items: array<int>, inner: CensusLeaf, legacy: int }\n"
"fn census_make() -> CensusRecord { return CensusRecord { number: 5, text: \"stored\", items: [3, 7], inner: CensusLeaf { text: \"nested\" }, legacy: census_legacy } }\n"
"shadow census_make { assert (== (census_make).number 5) }\n"
"fn census_other(p: CensusRecord) -> int { return p.number }\n"
"shadow census_other { assert (== (census_other (census_make)) 5) }\n"
"fn census_identity(value: int) -> int { return value }\n"
"shadow census_identity { assert (== (census_identity 5) 5) }\n";
static const struct {
    const char *name,*parameters,*type,*body,*arguments,*project;
    int expected;
    size_t bindings,eligible;
    bool false_site;
} census_cases[] = {
    {"number","p: CensusRecord","int","return p.number","value","",5,1,1,false},
    {"string","p: CensusRecord","string","return p.text","value","",6,1,1,false},
    {"operator","p: CensusRecord, offset: int","int","return (+ p.number offset)","value 2","",7,1,1,false},
    {"array-length","p: CensusRecord","int","return (array_length p.items)","value","",2,1,1,false},
    {"array-get","p: CensusRecord, index: int","int","return (at p.items index)","value 1","",7,1,1,false},
    {"list-length","p: CensusRecord","int","return (list_CensusLeaf_length p.legacy)","value","",1,1,1,false},
    {"list-capacity","p: CensusRecord","int","return (list_CensusLeaf_capacity p.legacy)","value","",8,1,1,false},
    {"list-get","p: CensusRecord","CensusLeaf","return (list_CensusLeaf_get p.legacy 0)","value",".text",6,1,1,false},
    {"formal-call-collision","p: CensusRecord, list_CensusLeaf_length: fn(int) -> int","int","return (list_CensusLeaf_length p.number)","value census_identity","",5,1,0,false},
    {"whole-root","p: CensusRecord","CensusRecord","return p","value",".number",5,1,0,false},
    {"nested-record","p: CensusRecord","CensusLeaf","return p.inner","value",".text",6,1,0,false},
    {"nested-read","p: CensusRecord","string","return p.inner.text","value","",6,1,0,false},
    {"array-setter","p: CensusRecord","int","(array_set p.items 0 7) return (at p.items 0)","value","",7,1,0,false},
    {"ordinary-call","p: CensusRecord","int","return (census_other p)","value","",5,1,0,false},
    {"computed-call","p: CensusRecord, action: fn(int) -> int","int","return (action p.number)","value census_identity","",5,1,0,false},
    {"same-object","p: CensusRecord, q: CensusRecord","int","return (+ p.number q.number)","value value","",10,2,2,false},
    {"false-site","p: CensusRecord","int","return p.number","value","",5,1,0,true}
};

static void census_case(size_t index,int carrier) {
    char source[8192],subject_shadow[1024],driver_value[512];
    char *leaf_names[]={"text"};StructValue *caller_leaf=allocate_struct_carrier("CensusLeaf",leaf_names,1);
    caller_leaf->field_values[0]=create_void();caller_leaf->field_values[0].type=VAL_STRING;
    caller_leaf->field_values[0].as.string_val=strdup("nested");ASSERT(caller_leaf->field_values[0].as.string_val);
    List_int *caller_list=list_int_with_capacity(8);list_int_push(caller_list,(int64_t)(intptr_t)caller_leaf);
    const char *kind=census_cases[index].type;
    bool string_result=!strcmp(kind,"string") || !strcmp(census_cases[index].project,".text");
    snprintf(driver_value,sizeof driver_value,"%s(census_subject %s)%s%s",
        string_result?"(str_length ":"",census_cases[index].arguments,census_cases[index].project,string_result?")":"");
    snprintf(subject_shadow,sizeof subject_shadow,
        "let value: CensusRecord = (census_make) assert (== %s %d)",driver_value,census_cases[index].expected);
    int length=snprintf(source,sizeof source,
        "let census_legacy: int = %lld\n%sfn census_subject(%s) -> %s { %s }\nshadow census_subject { %s }\n"
        "fn census_driver() -> int { let value: CensusRecord = (census_make) return %s }\n"
        "shadow census_driver { assert (== (census_driver) %d) }\n"
        "fn main() -> int { return 0 }\nshadow main { assert (== (main) 0) }\n",
        (long long)(intptr_t)caller_list,census_prefix,census_cases[index].parameters,kind,census_cases[index].body,
        subject_shadow,driver_value,census_cases[index].expected);
    ASSERT(length>0 && (size_t)length<sizeof source);
    RunCtx ctx={0};ctx.tokens=tokenize(source,&ctx.token_count);ASSERT(ctx.tokens);
    ctx.program=parse_program(ctx.tokens,ctx.token_count);ASSERT(ctx.program);
    clear_module_cache();ctx.env=create_environment();typecheck_set_current_file("<test>");ASSERT(type_check(ctx.program,ctx.env));
    if(carrier) { ASSERT(env_carrier_enable(ctx.env));ASSERT(env_carrier_enable_collection(ctx.env,NULL,0)); }
    ASSERT(run_program(ctx.program,ctx.env));ASSERT(run_shadow_tests(ctx.program,ctx.env,false));
    nano_test_readonly_record_census_reset();
    ASSERT(run_shadow_tests(ctx.program,ctx.env,false));
    size_t shadow_calls=0,shadow_eligible=0;
    nano_test_readonly_record_census_named("census_subject",&shadow_calls,&shadow_eligible);
    ASSERT(shadow_calls>0);
    if(!carrier && (census_cases[index].eligible || census_cases[index].false_site)) ASSERT(shadow_eligible>0);
    if(carrier || (!census_cases[index].eligible && !census_cases[index].false_site)) ASSERT_EQ(shadow_eligible,0);
    nano_test_readonly_record_census_reset();
    if(census_cases[index].false_site) {
        Function *driver=env_get_function(ctx.env,"census_driver");ASSERT(driver);
        ASTNode *statement=driver->body->as.block.statements[1];ASSERT_EQ(statement->type,AST_RETURN);
        ASSERT_EQ(statement->as.return_stmt.value->type,AST_CALL);statement->as.return_stmt.value->checked_function_name=false;
    }
    Value result=call_function("census_driver",NULL,0,ctx.env);ASSERT_EQ(result.type,VAL_INT);
    ASSERT_EQ(result.as.int_val,census_cases[index].expected);
    size_t calls=0,eligible=0;nano_test_readonly_record_census_named("census_subject",&calls,&eligible);
    ASSERT_EQ(calls,census_cases[index].bindings);ASSERT_EQ(eligible,carrier?0:census_cases[index].eligible);
    printf("{\"census_control\":\"%s\",\"carrier\":%d,\"calls\":%zu,\"eligible\":%zu,\"optimization_enabled\":false}\n",census_cases[index].name,carrier,calls,eligible);
    nano_test_readonly_record_census_reset();run_ctx_free(&ctx);
    list_int_free(caller_list);free(caller_leaf->field_values[0].as.string_val);
    release_struct_carrier_names(caller_leaf);free(caller_leaf->field_values);free(caller_leaf);
    /* My collector outlives the environment. These are shutdown-accounting
     * controls; actual memory safety still requires native sanitizers. */
    GCStats before_shutdown=gc_get_stats();gc_shutdown();GCStats after_shutdown=gc_get_stats();
    ASSERT_EQ(after_shutdown.num_objects,0);ASSERT_EQ(after_shutdown.current_usage,0);
    ASSERT_EQ(after_shutdown.total_allocated,before_shutdown.total_allocated);
    ASSERT_EQ(after_shutdown.total_freed-before_shutdown.total_freed,before_shutdown.current_usage);
    printf("{\"shutdown_accounting\":true,\"carrier\":%d,\"objects_before\":%zu,\"bytes_before\":%zu,\"bytes_reclaimed\":%zu}\n",
        carrier,before_shutdown.num_objects,before_shutdown.current_usage,after_shutdown.total_freed-before_shutdown.total_freed);
}

static void selector_controls(void) {
    const char *names[]={"at","array_get","array_length","list_Item_get","list_Item_length","list_Item_capacity",
                         "list_Item_push","list_Item_set","list_Item_clear","custom_get","list_Item_is_empty","list_Item_with_capacity"};
    EvalReadCall expected[]={EVAL_READ_ARRAY_GET,EVAL_READ_ARRAY_GET,EVAL_READ_ARRAY_LENGTH,EVAL_READ_LIST_GET,EVAL_READ_LIST_LENGTH,EVAL_READ_LIST_CAPACITY,
                            EVAL_READ_NONE,EVAL_READ_NONE,EVAL_READ_NONE,EVAL_READ_NONE,EVAL_READ_NONE,EVAL_READ_LIST_CAPACITY};
    for(size_t i=0;i<sizeof names/sizeof *names;++i) ASSERT_EQ(eval_read_call(names[i],eval_call_name(names[i])),expected[i]);
    ASSERT_EQ(nano_test_readonly_record_census_selector("list_Item_get"),EVAL_READ_LIST_GET);
    ASSERT_EQ(nano_test_readonly_record_census_selector("list_Item_with_capacity"),EVAL_READ_NONE);
    ASSERT_EQ(nano_test_readonly_record_census_selector("list_Item_is_empty"),EVAL_READ_NONE);
    puts("I preserve exact dispatch while refusing compound proof names.");
}
static void owner_controls(void) {
    Environment *a=create_environment(),*b=create_environment();
    char *names[]={"number"};Value five=create_int(5);
    Value caller=create_struct("PrivateProbe",names,&five,1);
    ASSERT(!nano_test_readonly_journal_private(a,caller));
    Value shared=env_create_owned_struct(a,"PrivateProbe",names,&five,1);
    ASSERT(nano_test_readonly_journal_private(a,shared));
    env_share_value_graph(a,b,shared);
    ASSERT(!nano_test_readonly_journal_private(a,shared));ASSERT(!nano_test_readonly_journal_private(b,shared));
    Value exported=env_create_owned_struct(a,"PrivateProbe",names,&five,1);
    ASSERT(nano_test_readonly_journal_private(a,exported));env_export_shadow_value(a,exported);
    ASSERT(!nano_test_readonly_journal_private(a,exported));
    free_environment(a);free_environment(b);
    Value values[]={caller,exported};
    for(size_t i=0;i<2;++i) { StructValue *record=values[i].as.struct_val;
        ASSERT_EQ(record->field_values[0].as.int_val,5);release_struct_carrier_names(record);free(record->field_values);free(record); }
    puts("I refuse shared, exported and unregistered record ownership.");
}

int main(void) {
    ASSERT_EQ(setvbuf(stdout,NULL,_IONBF,0),0);selector_controls();owner_controls();
    for(int carrier=0;carrier<2;++carrier)
        for(size_t i=0;i<sizeof census_cases/sizeof *census_cases;++i)census_case(i,carrier);
    return 0;
}
