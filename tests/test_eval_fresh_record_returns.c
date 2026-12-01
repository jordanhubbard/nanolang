/* I preserve fresh return snapshots, nested C custody and borrowed arrays.
 * My opt-in carrier field replacement remains tracked separately in #1213.
 * I keep default mutation assertions; this carrier lane excludes string-field replacement.
 * I compare pre-shutdown GC survivors separately from global GC shutdown. */
#define main original_eval_suite_main
#include "test_eval.c"
#undef main
#include "../src/eval/carrier_runtime.h"
static const char *source =
"struct Leaf { text: string, action: fn(int) -> int }\n"
"struct Box { child: Leaf, items: array<int> }\n"
"fn fresh_return_target(x: int) -> int { return (+ x 1) }\n"
"shadow fresh_return_target { assert (== (fresh_return_target 7) 8) }\n"
"fn leaf(seed: string) -> Leaf { return Leaf { text: seed, action: fresh_return_target } }\n"
"shadow leaf { let a: Leaf = (leaf \"first\") let b: Leaf = (leaf \"second\") set a.text \"changed\" assert (== b.text \"second\") let cb: fn(int) -> int = b.action assert (== (cb 7) 8) }\n"
"fn bound(seed: string) -> Leaf { let value: Leaf = (leaf seed) return value }\n"
"shadow bound { assert (== (bound \"bound\").text \"bound\") }\n"
"fn forwarded(seed: string) -> Leaf { return (leaf seed) }\n"
"shadow forwarded { assert (== (forwarded \"forwarded\").text \"forwarded\") }\n"
"fn branch(seed: string) -> Leaf { if true { return Leaf { text: seed, action: fresh_return_target } } return (leaf \"unreachable\") }\n"
"shadow branch { assert (== (branch \"branch\").text \"branch\") }\n"
"fn nested(seed: string, items: array<int>) -> Box { return Box { child: (leaf seed), items: items } }\n"
"shadow nested { let a: array<int> = [7] let box: Box = (nested \"nested\" a) let child: Leaf = box.child set child.text \"changed\" assert (== box.child.text \"nested\") (array_set a 0 9) assert (== (array_get box.items 0) 9) let cb: fn(int) -> int = box.child.action assert (== (cb 7) 8) }\n"
"fn pressure(n: int) -> int { let mut i: int = 0 while (< i n) { let value: Leaf = (leaf \"pressure\") assert (== value.text \"pressure\") set i (+ i 1) } return i }\n"
"shadow pressure { assert (== (pressure 2) 2) }\n"
"fn join(value: Leaf, count: int) -> int { assert (== value.text \"inflight\") let cb: fn(int) -> int = value.action assert (== (cb count) (+ count 1)) return count }\n"
"shadow join { assert (== (join (leaf \"inflight\") (pressure 128)) 128) }\n"
"fn escape() -> Leaf { return (leaf \"escaped\") }\n"
"shadow escape { assert (== (escape).text \"escaped\") }\n"
"fn escape_box(items: array<int>) -> Box { return (nested \"escaped-box\" items) }\n"
"shadow escape_box { let items: array<int> = [7] let box: Box = (escape_box items) assert (== box.child.text \"escaped-box\") assert (== (array_get box.items 0) 7) }\n"
"fn main() -> int { return 0 }\n"
"shadow main { assert (== (main) 0) }\n";
static void release_record(Value value) {
 StructValue *r=value.as.struct_val;
 for(int i=0;i<r->field_count;++i) {
  Value field=r->field_values[i];
  if(field.type==VAL_STRUCT) release_record(field);
  else if(field.type==VAL_STRING) { if(gc_is_managed(field.as.string_val)) gc_release(field.as.string_val); else free(field.as.string_val); }
  else if(field.type==VAL_FUNCTION) { nano_test_metadata_free(field.as.function_val.function_name);free_function_signature(field.as.function_val.signature); }
 }
 release_struct_carrier_names(r);free(r->field_values);free(r);
}
int main(void) {
 for(int carrier=0;carrier<2;++carrier) {
  size_t objects=gc_get_stats().num_objects, usage=gc_get_stats().current_usage;
  s_metadata_allocated=s_metadata_released=0;s_metadata_target="fresh_return_target";s_metadata_tracking=true;
  char lane_source[16384];ASSERT(strlen(source)<sizeof lane_source);strcpy(lane_source,source);
  if(carrier) {
   const char *stores[]={"set a.text \"changed\"", "set child.text \"changed\""};
   for(size_t i=0;i<2;++i) { char *p=strstr(lane_source,stores[i]);ASSERT(p);memset(p,' ',strlen(stores[i])); }
  }
  RunCtx ctx={0};ctx.tokens=tokenize(lane_source,&ctx.token_count);ASSERT(ctx.tokens);ctx.program=parse_program(ctx.tokens,ctx.token_count);ASSERT(ctx.program);
  clear_module_cache();ctx.env=create_environment();typecheck_set_current_file("<test>");ASSERT(type_check(ctx.program,ctx.env));
  if(carrier) { ASSERT(env_carrier_enable(ctx.env));ASSERT(env_carrier_enable_collection(ctx.env,NULL,0)); }
  ASSERT(run_program(ctx.program,ctx.env));
  ASSERT(run_shadow_tests(ctx.program,ctx.env,false));
  size_t retired_before=env_journal_reclaimed_values();
  Value second=call_function("escape",NULL,0,ctx.env);
  Value escaped=call_function("escape",NULL,0,ctx.env);ASSERT_EQ(escaped.type,VAL_STRUCT);ASSERT(!env_journal_owns(ctx.env,escaped));
  ASSERT(escaped.as.struct_val != second.as.struct_val);
  ASSERT(eval_test_record_field(escaped,"text").as.string_val != eval_test_record_field(second,"text").as.string_val);
  ASSERT(eval_test_record_field(escaped,"action").as.function_val.function_name != eval_test_record_field(second,"action").as.function_val.function_name);
  ASSERT(eval_test_record_field(escaped,"action").as.function_val.signature != eval_test_record_field(second,"action").as.function_val.signature);
  Value input_array=create_array(VAL_INT,1,1);((long long *)input_array.as.array_val->data)[0]=7;
  Value escaped_box=call_function("escape_box",&input_array,1,ctx.env);ASSERT_EQ(escaped_box.type,VAL_STRUCT);ASSERT(!env_journal_owns(ctx.env,escaped_box));
  ASSERT(eval_test_record_field(escaped_box,"items").as.array_val==input_array.as.array_val);
  Value exported_child=eval_test_record_field(escaped_box,"child");ASSERT_EQ(exported_child.type,VAL_STRUCT);ASSERT(!env_journal_owns(ctx.env,exported_child));ASSERT(!env_owns_shadow_array(ctx.env,input_array.as.array_val));
  ASSERT(exported_child.as.struct_val != escaped.as.struct_val && exported_child.as.struct_val != second.as.struct_val);
  ASSERT(eval_test_record_field(exported_child,"text").as.string_val != eval_test_record_field(escaped,"text").as.string_val);
  ASSERT(eval_test_record_field(exported_child,"action").as.function_val.function_name != eval_test_record_field(escaped,"action").as.function_val.function_name);
  if(carrier) ASSERT(env_carrier_collect(ctx.env));
  run_ctx_free(&ctx);
  ASSERT(strcmp(eval_test_record_field(escaped,"text").as.string_val,"escaped")==0);
  Value action=eval_test_record_field(escaped,"action");ASSERT(strcmp(action.as.function_val.function_name,"fresh_return_target")==0);ASSERT(action.as.function_val.signature);ASSERT_EQ(action.as.function_val.signature->param_count,1);
  bool managed=gc_is_managed(eval_test_record_field(escaped,"text").as.string_val);
  if(managed) ASSERT_EQ(gc_get_header(eval_test_record_field(escaped,"text").as.string_val)->ref_count,1);
  release_record(escaped);
  ASSERT(strcmp(eval_test_record_field(second,"text").as.string_val,"escaped")==0);
  ASSERT(strcmp(eval_test_record_field(second,"action").as.function_val.function_name,"fresh_return_target")==0);
  Value second_text=eval_test_record_field(second,"text");
  if(gc_is_managed(second_text.as.string_val)) ASSERT_EQ(gc_get_header(second_text.as.string_val)->ref_count,1);
  release_record(second);
  Value escaped_child=eval_test_record_field(escaped_box,"child");ASSERT_EQ(escaped_child.type,VAL_STRUCT);
  Value child_text=eval_test_record_field(escaped_child,"text");ASSERT(strcmp(child_text.as.string_val,"escaped-box")==0);ASSERT(gc_is_managed(child_text.as.string_val));ASSERT_EQ(gc_get_header(child_text.as.string_val)->ref_count,1);
  Value child_action=eval_test_record_field(escaped_child,"action");ASSERT(strcmp(child_action.as.function_val.function_name,"fresh_return_target")==0);ASSERT(child_action.as.function_val.signature);ASSERT_EQ(child_action.as.function_val.signature->param_count,1);
  ASSERT(eval_test_record_field(escaped_box,"items").as.array_val==input_array.as.array_val);ASSERT_EQ(input_array.as.array_val->length,1);ASSERT_EQ(((long long *)input_array.as.array_val->data)[0],7);
  ((long long *)input_array.as.array_val->data)[0]=9;ASSERT_EQ(((long long *)eval_test_record_field(escaped_box,"items").as.array_val->data)[0],9);
  release_record(escaped_box);ASSERT_EQ(((long long *)input_array.as.array_val->data)[0],9);free(input_array.as.array_val->data);free(input_array.as.array_val);
  ASSERT(s_metadata_allocated>0);ASSERT_EQ(s_metadata_allocated,s_metadata_released);s_metadata_tracking=false;
  GCStats remaining=gc_get_stats();
  NlCarrierHeapStats retired=env_carrier_last_retired_stats();
  printf("{\"carrier\":%d,\"metadata\":%zu,\"journal_reclaimed\":%zu,\"registered\":%zu,\"destroyed\":%zu,\"transferred\":%zu,\"remaining_gc_objects\":%zu,\"remaining_gc_bytes\":%zu,\"escaped_string_managed\":%s}\n",carrier,s_metadata_allocated,env_journal_reclaimed_values()-retired_before,retired.registered,retired.destroyed,retired.transferred,remaining.num_objects,remaining.current_usage,managed?"true":"false");
  /* I close the process-owned GC separately from the environment. */
  gc_shutdown();
  ASSERT_EQ(gc_get_stats().num_objects,objects);ASSERT_EQ(gc_get_stats().current_usage,usage);
  if(carrier) { NlCarrierHeapStats stats=env_carrier_last_retired_stats();ASSERT_EQ(stats.live,0);ASSERT_EQ(stats.registered,stats.destroyed+stats.transferred); }
  printf("I preserve fresh-return snapshots, nested/shared fields and post-close C custody in carrier mode %d.\n",carrier);
 }
 return 0;
}
