/* I distinguish constructor snapshots from shallow and borrowed results. */
#define main original_eval_suite_main
#include "test_eval.c"
#undef main
#include "../src/eval/carrier_runtime.h"
#ifdef NANO_TEST_RECORD_ORIGIN_API
#include "../src/eval/evaluated_binding.h"
#endif

static void release_origin_record(Value value) {
 StructValue *r=value.as.struct_val;
 for(int i=0;i<r->field_count;++i) {
  Value field=r->field_values[i];
  if(field.type==VAL_STRUCT) release_origin_record(field);
  else if(field.type==VAL_STRING) {
   if(gc_is_managed(field.as.string_val)) gc_release(field.as.string_val);
   else free(field.as.string_val);
  } else if(field.type==VAL_FUNCTION) {
   nano_test_metadata_free(field.as.function_val.function_name);
   free_function_signature(field.as.function_val.signature);
  }
 }
 release_struct_carrier_names(r);free(r->field_values);free(r);
}
static const char *prefix=
"struct OriginLeaf { text: string, action: fn(int) -> int }\n"
"struct OriginBox { child: OriginLeaf }\n"
"fn origin_target(x: int) -> int { return (+ x 1) }\n"
"shadow origin_target { assert (== (origin_target 7) 8) }\n";
static const char *suffix=
"shadow maker { assert (== (maker).child.text \"kept\") }\n"
"fn exercise() -> OriginBox { let result: OriginBox = (maker) return result }\n"
"shadow exercise { assert (== (exercise).child.text \"kept\") }\n"
"fn main() -> int { return 0 }\n"
"shadow main { assert (== (main) 0) }\n";
static const struct { const char *name; const char *body; } cases[]={
 {"shallow-local",
  "fn maker() -> OriginBox { let value: OriginBox = OriginBox { child: OriginLeaf { text: \"kept\", action: origin_target } } return value }\n"},
 {"forward-through-binding",
  "fn literal() -> OriginBox { return OriginBox { child: OriginLeaf { text: \"kept\", action: origin_target } } }\n"
  "shadow literal { assert (== (literal).child.text \"kept\") }\n"
  "fn maker() -> OriginBox { let value: OriginBox = (literal) return value }\n"},
 {"conditional-return",
  "fn maker() -> OriginBox { if true { return OriginBox { child: OriginLeaf { text: \"kept\", action: origin_target } } } return OriginBox { child: OriginLeaf { text: \"unreachable\", action: origin_target } } }\n"},
 {"forward-chain-pressure",
  "fn pressure(n: int) -> int { let mut i: int = 0 while (< i n) { let value: OriginLeaf = OriginLeaf { text: \"pressure\", action: origin_target } set i (+ i 1) } return i }\n"
  "shadow pressure { assert (== (pressure 2) 2) }\n"
  "fn literal(n: int) -> OriginBox { assert (== n 128) return OriginBox { child: OriginLeaf { text: \"kept\", action: origin_target } } }\n"
  "shadow literal { assert (== (literal 128).child.text \"kept\") }\n"
  "fn forward(n: int) -> OriginBox { return (literal n) }\n"
  "shadow forward { assert (== (forward 128).child.text \"kept\") }\n"
  "fn maker() -> OriginBox { return (forward (pressure 128)) }\n"}
};
static void source_case(size_t index,int carrier) {
 char source[16384];int n=snprintf(source,sizeof source,"%s%s%s",prefix,cases[index].body,suffix);ASSERT(n>0 && (size_t)n<sizeof source);
 RunCtx ctx={0};ctx.tokens=tokenize(source,&ctx.token_count);ASSERT(ctx.tokens);
 ctx.program=parse_program(ctx.tokens,ctx.token_count);ASSERT(ctx.program);
 clear_module_cache();ctx.env=create_environment();typecheck_set_current_file("<test>");ASSERT(type_check(ctx.program,ctx.env));
 if(carrier) { ASSERT(env_carrier_enable(ctx.env));ASSERT(env_carrier_enable_collection(ctx.env,NULL,0)); }
 ASSERT(run_program(ctx.program,ctx.env));ASSERT(run_shadow_tests(ctx.program,ctx.env,false));
 s_metadata_allocated=s_metadata_released=0;s_metadata_target="origin_target";s_metadata_tracking=true;
 Value result=call_function("exercise",NULL,0,ctx.env);ASSERT_EQ(result.type,VAL_STRUCT);
 run_ctx_free(&ctx);Value child=eval_test_record_field(result,"child");ASSERT_EQ(child.type,VAL_STRUCT);
 Value text=eval_test_record_field(child,"text");ASSERT_EQ(text.type,VAL_STRING);ASSERT(strcmp(text.as.string_val,"kept")==0);
 ASSERT(gc_is_managed(text.as.string_val));ASSERT_EQ(gc_get_header(text.as.string_val)->ref_count,1);
 Value action=eval_test_record_field(child,"action");ASSERT_EQ(action.type,VAL_FUNCTION);ASSERT(strcmp(action.as.function_val.function_name,"origin_target")==0);ASSERT(action.as.function_val.signature);ASSERT_EQ(action.as.function_val.signature->param_count,1);
#ifdef NANO_TEST_RECORD_ORIGIN_API
 static const size_t expected_metadata[]={4,4,4,259};
 ASSERT_EQ(s_metadata_allocated,expected_metadata[index]);
#endif
 release_origin_record(result);ASSERT(s_metadata_allocated>0);ASSERT_EQ(s_metadata_allocated,s_metadata_released);s_metadata_tracking=false;
 GCStats remaining=gc_get_stats();NlCarrierHeapStats stats=env_carrier_last_retired_stats();
 if(carrier) { ASSERT_EQ(remaining.num_objects,0);ASSERT_EQ(remaining.current_usage,0);ASSERT_EQ(stats.live,0);ASSERT_EQ(stats.registered,stats.destroyed+stats.transferred); }
 printf("{\"origin_case\":\"%s\",\"carrier\":%d,\"metadata\":%zu,\"remaining_gc_objects\":%zu,\"remaining_gc_bytes\":%zu}\n",cases[index].name,carrier,s_metadata_allocated,remaining.num_objects,remaining.current_usage);
 gc_shutdown();
}
#ifdef NANO_TEST_RECORD_ORIGIN_API
static void binding_guards(int carrier) {
 Environment *env=create_environment();if(carrier) { ASSERT(env_carrier_enable(env));ASSERT(env_carrier_enable_collection(env,NULL,0)); }env_carrier_enter(env);
 char *names[]={"text"};Value initial=create_void();initial.type=VAL_STRING;initial.as.string_val="before";
 Value caller=create_struct("OriginLeaf",names,&initial,1);ASTNode expression={0};expression.type=AST_CALL;
 env_define_evaluated_runtime_var_with_record_origin(env,"caller_copy",TYPE_STRUCT,TYPE_UNKNOWN,NULL,false,caller,&expression,true,true);
 Symbol *binding=env_get_var(env,"caller_copy");ASSERT(binding);ASSERT(binding->value.as.struct_val!=caller.as.struct_val);
 caller.as.struct_val->field_values[0].as.string_val[0]='B';ASSERT(strcmp(binding->value.as.struct_val->field_values[0].as.string_val,"before")==0);release_origin_record(caller);
 Value owned=env_create_owned_struct(env,"OriginLeaf",names,&initial,1);env_carrier_track(env,owned,true);
 env_define_evaluated_runtime_var_with_record_origin(env,"unproven",TYPE_STRUCT,TYPE_UNKNOWN,NULL,false,owned,&expression,true,false);
 binding=env_get_var(env,"unproven");ASSERT(binding);ASSERT(binding->value.as.struct_val!=owned.as.struct_val);
 env_define_evaluated_runtime_var_with_record_origin(env,"borrowed",TYPE_BORROW_MUT,TYPE_UNKNOWN,NULL,false,owned,&expression,true,true);
 binding=env_get_var(env,"borrowed");ASSERT(binding);ASSERT(binding->value.as.struct_val==owned.as.struct_val);
 env_define_evaluated_runtime_var_with_record_origin(env,"proven",TYPE_STRUCT,TYPE_UNKNOWN,NULL,false,owned,&expression,true,true);
 binding=env_get_var(env,"proven");ASSERT(binding);ASSERT(binding->value.as.struct_val==owned.as.struct_val);
 env_carrier_leave(env);free_environment(env);ASSERT_EQ(gc_get_stats().num_objects,0);ASSERT_EQ(gc_get_stats().current_usage,0);
 printf("I preserve unregistered C roots, unproven copies and borrowed identity in mode %d.\n",carrier);
}
#endif
int main(void) {
 ASSERT_EQ(setvbuf(stdout,NULL,_IONBF,0),0);
 for(int carrier=0;carrier<2;++carrier) {
  for(size_t i=0;i<sizeof cases/sizeof *cases;++i) source_case(i,carrier);
#ifdef NANO_TEST_RECORD_ORIGIN_API
  binding_guards(carrier);
#endif
 }
 return 0;
}
