/* I keep journal temporaries alive across parameter binding and C escape. */
#define main original_eval_suite_main
#include "test_eval.c"
#undef main
#include "../src/eval/carrier_runtime.h"
#ifndef NANO_EXPECT_FRESH_ARGUMENT_ADOPTION
#define NANO_EXPECT_FRESH_ARGUMENT_ADOPTION 1
#endif
#if NANO_EXPECT_FRESH_ARGUMENT_ADOPTION
void nano_test_reset_fresh_record_arguments(void);
size_t nano_test_fresh_record_arguments(void);
#else
static void nano_test_reset_fresh_record_arguments(void) {}
static size_t nano_test_fresh_record_arguments(void) { return 0; }
#endif
static const char *argument_prefix =
"struct ArgLeaf { text: string, action: fn(int) -> int }\n"
"struct ArgBox { inner: ArgLeaf }\n"
"fn arg_target(x: int) -> int { return (+ x 1) }\n"
"shadow arg_target { assert (== (arg_target 7) 8) }\n"
"fn arg_make() -> ArgBox { return ArgBox { inner: ArgLeaf { text: \"kept\", action: arg_target } } }\n"
"shadow arg_make { assert (== (arg_make).inner.text \"kept\") }\n"
"fn arg_make_text(text: string) -> ArgBox { return ArgBox { inner: ArgLeaf { text: text, action: arg_target } } }\n"
"shadow arg_make_text { assert (== (arg_make_text \"left\").inner.text \"left\") }\n"
"fn arg_ordered_pair(left: ArgBox, right: ArgBox) -> ArgBox { assert (== left.inner.text \"left\") assert (== right.inner.text \"right\") return left }\n"
"shadow arg_ordered_pair { assert (== (arg_ordered_pair (arg_make_text \"left\") (arg_make_text \"right\")).inner.text \"left\") }\n"
"fn arg_forward_one() -> ArgBox { return (arg_make) }\n"
"shadow arg_forward_one { assert (== (arg_forward_one).inner.text \"kept\") }\n"
"fn arg_forward_two() -> ArgBox { return (arg_forward_one) }\n"
"shadow arg_forward_two { assert (== (arg_forward_two).inner.text \"kept\") }\n"
"fn arg_forward_three() -> ArgBox { return (arg_forward_two) }\n"
"shadow arg_forward_three { assert (== (arg_forward_three).inner.text \"kept\") }\n"
"fn arg_named() -> ArgBox { let saved: ArgBox = (arg_make) return saved }\n"
"shadow arg_named { assert (== (arg_named).inner.text \"kept\") }\n"
"fn arg_conditional() -> ArgBox { if true { return (arg_make) } return (arg_make) }\n"
"shadow arg_conditional { assert (== (arg_conditional).inner.text \"kept\") }\n"
"fn arg_pressure(n: int) -> int { let mut i: int = 0 while (< i n) { let saved: ArgBox = (arg_make) assert (== saved.inner.text \"kept\") set i (+ i 1) } return n }\n"
"shadow arg_pressure { assert (== (arg_pressure 2) 2) }\n"
"fn arg_borrow_observe(value: ArgBox, n: int) -> int { assert (== value.inner.text \"kept\") return n }\n"
"shadow arg_borrow_observe { assert (== (arg_borrow_observe (arg_make) 64) 64) }\n"
"fn arg_take_box(value: ArgBox, n: int) -> ArgBox { assert (== n 64) return value }\n"
"shadow arg_take_box { assert (== (arg_take_box (arg_make) 64).inner.text \"kept\") }\n"
"fn arg_take_leaf(value: ArgBox, n: int) -> ArgLeaf { assert (== n 64) return value.inner }\n"
"shadow arg_take_leaf { assert (== (arg_take_leaf (arg_make) 64).text \"kept\") }\n"
"fn arg_take_callback(value: ArgBox, n: int) -> fn(int) -> int { assert (== n 64) return value.inner.action }\n"
"shadow arg_take_callback { let action: fn(int) -> int = (arg_take_callback (arg_make) 64) assert (== (action 7) 8) }\n"
"fn arg_take_text(value: ArgBox, n: int) -> string { assert (== n 64) return value.inner.text }\n"
"shadow arg_take_text { assert (== (arg_take_text (arg_make) 64) \"kept\") }\n"
"fn arg_pair(left: ArgBox, right: ArgBox) -> ArgBox { assert (== left.inner.text \"kept\") assert (== right.inner.text \"kept\") return left }\n"
"shadow arg_pair { assert (== (arg_pair (arg_make) (arg_make)).inner.text \"kept\") }\n"
"fn arg_recursive(n: int, value: ArgBox) -> ArgBox { if (> n 0) { return (arg_recursive (- n 1) (arg_make)) } return value }\n"
"shadow arg_recursive { assert (== (arg_recursive 2 (arg_make)).inner.text \"kept\") }\n"
"fn arg_identity(value: ArgBox) -> ArgBox { return value }\n"
"shadow arg_identity { assert (== (arg_identity (arg_make)).inner.text \"kept\") }\n"
"fn arg_named_field() -> ArgLeaf { let saved: ArgBox = (arg_make) return saved.inner }\n"
"shadow arg_named_field { assert (== (arg_named_field).text \"kept\") }\n"
"fn arg_leaf_identity(value: ArgLeaf) -> ArgLeaf { return value }\n"
"shadow arg_leaf_identity { assert (== (arg_leaf_identity (arg_named_field)).text \"kept\") }\n"
"fn arg_wrap(value: ArgBox) -> ArgBox { return ArgBox { inner: value.inner } }\n"
"shadow arg_wrap { assert (== (arg_wrap (arg_make)).inner.text \"kept\") }\n"
"fn arg_container(value: ArgBox) -> ArgBox { let items: array<ArgBox> = [value] return (at items 0) }\n"
"shadow arg_container { assert (== (arg_container (arg_make)).inner.text \"kept\") }\n";
static const struct ArgumentCase {
 const char *name, *type, *body, *shadow, *expected;
 size_t adoptions;
 bool borrow_parameter, public_call;
} argument_cases[] = {
 {"whole", "ArgBox", "return (arg_take_box (arg_make) (arg_pressure 64))", "assert (== (arg_driver).inner.text \"kept\")", "kept",1,false,false},
 {"nested", "ArgLeaf", "return (arg_take_leaf (arg_make) (arg_pressure 64))", "assert (== (arg_driver).text \"kept\")", "kept",1,false,false},
 {"callable", "fn(int) -> int", "return (arg_take_callback (arg_make) (arg_pressure 64))", "let action: fn(int) -> int = (arg_driver) assert (== (action 7) 8)", "kept",1,false,false},
 {"string", "string", "return (arg_take_text (arg_make) (arg_pressure 64))", "assert (== (arg_driver) \"kept\")", "kept",1,false,false},
 {"two-fresh", "ArgBox", "return (arg_ordered_pair (arg_make_text \"left\") (arg_make_text \"right\"))", "assert (== (arg_driver).inner.text \"left\")", "left",2,false,false},
 {"forwarded", "ArgBox", "return (arg_take_box (arg_forward_three) (arg_pressure 64))", "assert (== (arg_driver).inner.text \"kept\")", "kept",1,false,false},
 {"recursive", "ArgBox", "return (arg_recursive 3 (arg_make))", "assert (== (arg_driver).inner.text \"kept\")", "kept",4,false,false},
 {"named-return", "ArgBox", "return (arg_take_box (arg_named) (arg_pressure 64))", "assert (== (arg_driver).inner.text \"kept\")", "kept",0,false,false},
 {"conditional-return", "ArgBox", "return (arg_take_box (arg_conditional) (arg_pressure 64))", "assert (== (arg_driver).inner.text \"kept\")", "kept",0,false,false},
 {"named-binding", "ArgBox", "let saved: ArgBox = (arg_make) let result: ArgBox = (arg_pair saved saved) assert (== saved.inner.text \"kept\") return result", "assert (== (arg_driver).inner.text \"kept\")", "kept",0,false,false},
 {"computed-consumer", "ArgBox", "let consumer: fn(ArgBox, int) -> ArgBox = arg_take_box return (consumer (arg_make) (arg_pressure 64))", "assert (== (arg_driver).inner.text \"kept\")", "kept",0,false,false},
 {"computed-constructor", "ArgBox", "let maker: fn() -> ArgBox = arg_make return (arg_take_box (maker) (arg_pressure 64))", "assert (== (arg_driver).inner.text \"kept\")", "kept",0,false,false},
 {"borrowed-formal-api", "int", "return (arg_borrow_observe (arg_make) (arg_pressure 64))", "assert (== (arg_driver) 64)", "kept",0,true,false},
 {"public-c-call", "ArgBox", "return (arg_take_box (arg_make) (arg_pressure 64))", "assert (== (arg_driver).inner.text \"kept\")", "kept",0,false,true}
 ,{"identity-return", "ArgBox", "let saved: ArgBox = (arg_make) return (arg_take_box (arg_identity saved) (arg_pressure 64))", "assert (== (arg_driver).inner.text \"kept\")", "kept",0,false,false}
 ,{"repeated-identity-return", "ArgBox", "let saved: ArgBox = (arg_make) return (arg_pair (arg_identity saved) (arg_identity saved))", "assert (== (arg_driver).inner.text \"kept\")", "kept",0,false,false}
 ,{"named-field-return", "ArgLeaf", "return (arg_leaf_identity (arg_named_field))", "assert (== (arg_driver).text \"kept\")", "kept",0,false,false}
 ,{"wrapping-return", "ArgBox", "return (arg_wrap (arg_make))", "assert (== (arg_driver).inner.text \"kept\")", "kept",1,false,false}
 ,{"array-return", "ArgBox", "return (arg_container (arg_make))", "assert (== (arg_driver).inner.text \"kept\")", "kept",1,false,false}
};
static void release_argument_result(Value value) {
 if (value.type == VAL_STRUCT) {
  StructValue *record=value.as.struct_val;
  for(int i=0;i<record->field_count;++i) release_argument_result(record->field_values[i]);
  release_struct_carrier_names(record);free(record->field_values);free(record);
 } else if(value.type==VAL_STRING) {
  if(gc_is_managed(value.as.string_val)) gc_release(value.as.string_val); else free(value.as.string_val);
 } else if(value.type==VAL_FUNCTION) {
  nano_test_metadata_free(value.as.function_val.function_name);free_function_signature(value.as.function_val.signature);
 }
}
static void check_argument_result(Value value,const char *expected) {
 if(value.type==VAL_STRUCT) {
  Value leaf=!strcmp(value.as.struct_val->struct_name,"ArgBox")?eval_test_record_field(value,"inner"):value;
  ASSERT_EQ(leaf.type,VAL_STRUCT);
  Value text=eval_test_record_field(leaf,"text");ASSERT_EQ(text.type,VAL_STRING);ASSERT(!strcmp(text.as.string_val,expected));
  Value action=eval_test_record_field(leaf,"action");ASSERT_EQ(action.type,VAL_FUNCTION);ASSERT(!strcmp(action.as.function_val.function_name,"arg_target"));ASSERT(action.as.function_val.signature);ASSERT_EQ(action.as.function_val.signature->param_count,1);
 } else if(value.type==VAL_STRING) { ASSERT(!strcmp(value.as.string_val,expected)); }
 else if(value.type==VAL_INT) { ASSERT_EQ(value.as.int_val,64); }
 else { ASSERT_EQ(value.type,VAL_FUNCTION);ASSERT(!strcmp(value.as.function_val.function_name,"arg_target"));ASSERT(value.as.function_val.signature);ASSERT_EQ(value.as.function_val.signature->param_count,1); }
}
static void argument_case(size_t index,int carrier) {
 const struct ArgumentCase *test=&argument_cases[index];char source[16384];
 int written=snprintf(source,sizeof source,"%sfn arg_driver() -> %s { %s }\nshadow arg_driver { %s }\nfn main() -> int { return 0 }\nshadow main { assert (== (main) 0) }\n",argument_prefix,test->type,test->body,test->shadow);
 ASSERT(written>0 && (size_t)written<sizeof source);
 RunCtx ctx={0};ctx.tokens=tokenize(source,&ctx.token_count);ASSERT(ctx.tokens);ctx.program=parse_program(ctx.tokens,ctx.token_count);ASSERT(ctx.program);
 clear_module_cache();ctx.env=create_environment();typecheck_set_current_file("<test>");ASSERT(type_check(ctx.program,ctx.env));
 if(carrier) { ASSERT(env_carrier_enable(ctx.env));ASSERT(env_carrier_enable_collection(ctx.env,NULL,0)); }
 ASSERT(run_program(ctx.program,ctx.env));ASSERT(run_shadow_tests(ctx.program,ctx.env,false));
 /* I retire warm shadow values before counting this call; declarations stay live. */
 env_clear_variables(ctx.env);
 if(test->borrow_parameter) { Function *fn=env_get_function(ctx.env,"arg_borrow_observe");ASSERT(fn);fn->params[0].type=TYPE_BORROW_SHARED; }
 nano_test_reset_fresh_record_arguments();s_metadata_allocated=s_metadata_released=0;s_metadata_target="arg_target";s_metadata_tracking=true;
 size_t reclaimed=env_journal_reclaimed_values();Value caller=create_void(),result;
 if(test->public_call) {
  caller=call_function("arg_make",NULL,0,ctx.env);Value arguments[]={caller,create_int(64)};
  result=call_function("arg_take_box",arguments,2,ctx.env);ASSERT(result.as.struct_val!=caller.as.struct_val);
 } else result=call_function("arg_driver",NULL,0,ctx.env);
 size_t adopted=nano_test_fresh_record_arguments();
#if NANO_EXPECT_FRESH_ARGUMENT_ADOPTION
 ASSERT_EQ(adopted,carrier?0:test->adoptions);
#endif
 run_ctx_free(&ctx);check_argument_result(result,test->expected);
 if(test->public_call) { Value inner=eval_test_record_field(caller,"inner");Value text=eval_test_record_field(inner,"text");text.as.string_val[0]='K';check_argument_result(result,"kept");release_argument_result(caller); }
 release_argument_result(result);ASSERT(s_metadata_allocated>0);ASSERT_EQ(s_metadata_allocated,s_metadata_released);s_metadata_tracking=false;
 NlCarrierHeapStats stats=env_carrier_last_retired_stats();if(carrier) { ASSERT_EQ(stats.live,0);ASSERT_EQ(stats.registered,stats.destroyed+stats.transferred); }
 printf("{\"argument_case\":\"%s\",\"carrier\":%d,\"adoptions\":%zu,\"metadata\":%zu,\"journal_reclaimed\":%zu}\n",test->name,carrier,adopted,s_metadata_allocated,env_journal_reclaimed_values()-reclaimed);
 gc_shutdown();
}
int main(void) {
 ASSERT_EQ(setvbuf(stdout,NULL,_IONBF,0),0);
 for(int carrier=0;carrier<2;++carrier) for(size_t i=0;i<sizeof argument_cases/sizeof *argument_cases;++i) argument_case(i,carrier);
 return 0;
}
