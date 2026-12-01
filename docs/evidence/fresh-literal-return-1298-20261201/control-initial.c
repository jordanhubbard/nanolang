/* I check fresh returns against snapshots, nested custody and C escape. */
#define main original_eval_suite_main
#include "/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/fresh-literal-return-1298-20261201/normal/source/tests/test_eval.c"
#undef main
#include "/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/fresh-literal-return-1298-20261201/normal/source/src/eval/carrier_runtime.h"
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
"fn escape() -> Leaf { return (leaf \"escaped\") }\n"
"shadow escape { assert (== (escape).text \"escaped\") }\n"
"fn main() -> int { return 0 }\n"
"shadow main { assert (== (main) 0) }\n";
static void release_record(Value value) {
 StructValue *r=value.as.struct_val;
 for(int i=0;i<r->field_count;++i) {
  Value field=r->field_values[i];
  if(field.type==VAL_STRING) { if(gc_is_managed(field.as.string_val)) gc_release(field.as.string_val); else free(field.as.string_val); }
  else if(field.type==VAL_FUNCTION) { nano_test_metadata_free(field.as.function_val.function_name);free_function_signature(field.as.function_val.signature); }
 }
 release_struct_carrier_names(r);free(r->field_values);free(r);
}
int main(void) {
 for(int carrier=0;carrier<2;++carrier) {
  size_t objects=gc_get_stats().num_objects, usage=gc_get_stats().current_usage;
  s_metadata_allocated=s_metadata_released=0;s_metadata_target="fresh_return_target";s_metadata_tracking=true;
  RunCtx ctx;ASSERT(run_ctx_init(&ctx,source));
  if(carrier) { ASSERT(env_carrier_enable(ctx.env));ASSERT(env_carrier_enable_collection(ctx.env,NULL,0)); }
  ASSERT(run_shadow_tests(ctx.program,ctx.env,false));
  Value escaped=call_function("escape",NULL,0,ctx.env);ASSERT_EQ(escaped.type,VAL_STRUCT);ASSERT(!env_journal_owns(ctx.env,escaped));
  run_ctx_free(&ctx);
  ASSERT(strcmp(eval_test_record_field(escaped,"text").as.string_val,"escaped")==0);
  Value action=eval_test_record_field(escaped,"action");ASSERT(strcmp(action.as.function_val.function_name,"fresh_return_target")==0);ASSERT(action.as.function_val.signature);ASSERT_EQ(action.as.function_val.signature->param_count,1);
  release_record(escaped);ASSERT(s_metadata_allocated>0);ASSERT_EQ(s_metadata_allocated,s_metadata_released);s_metadata_tracking=false;
  ASSERT_EQ(gc_get_stats().num_objects,objects);ASSERT_EQ(gc_get_stats().current_usage,usage);
  if(carrier) { NlCarrierHeapStats stats=env_carrier_last_retired_stats();ASSERT_EQ(stats.live,0);ASSERT_EQ(stats.registered,stats.destroyed+stats.transferred); }
  printf("I preserve fresh-return snapshots, nested/shared fields and post-close C custody in carrier mode %d.\n",carrier);
 }
 return 0;
}
