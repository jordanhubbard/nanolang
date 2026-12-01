/* I preserve fresh return snapshots, nested C custody and borrowed arrays.
 * I exercise STRING-field replacement in both journal and carrier modes under #1213.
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
"shadow leaf { let a: Leaf = (leaf \"first\") let b: Leaf = (leaf \"second\") set a.text \"changed\" set a.action fresh_return_target set a.action a.action assert (== b.text \"second\") let cb: fn(int) -> int = b.action assert (== (cb 7) 8) }\n"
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
static void field_references(void) {
 Environment *env=create_environment();ASSERT(env_carrier_enable(env));
 ASSERT(env_carrier_enable_collection(env,NULL,0));env_carrier_enter(env);
 char *names[]={"text"};Value initial=create_void();initial.type=VAL_STRING;
 initial.as.string_val="initial!";
 Value record=create_struct("FieldRefs",names,&initial,1);env_carrier_track(env,record,true);
 Value *field=&record.as.struct_val->field_values[0];
 GCStats baseline=gc_get_stats();
 for(int i=0;i<128;++i) {
  env_carrier_enter(env);Value next=create_string("changed!");env_carrier_track_string(env,next);
  ASSERT(env_carrier_store_string_field(env,record,0,next));env_carrier_leave(env);
  ASSERT(strcmp(field->as.string_val,"changed!")==0);
  ASSERT_EQ(gc_get_header(field->as.string_val)->ref_count,1);
  ASSERT_EQ(gc_get_stats().num_objects,baseline.num_objects);
  ASSERT_EQ(gc_get_stats().current_usage,baseline.current_usage);
 }
 /* I acquire before releasing even when both field references are identical. */
 env_carrier_enter(env);Value same=*field;env_carrier_borrow_string(env,same);
 ASSERT(env_carrier_store_string_field(env,record,0,same));env_carrier_leave(env);
 ASSERT(field->as.string_val==same.as.string_val);ASSERT_EQ(gc_get_header(field->as.string_val)->ref_count,1);
 /* I copy a raw same-pointer input before retiring its owned old storage. */
 gc_release(field->as.string_val);field->as.string_val=strdup("raw-old");ASSERT(field->as.string_val);
 ASSERT(env_carrier_store_string_field(env,record,0,*field));
 ASSERT(strcmp(field->as.string_val,"raw-old")==0);ASSERT(gc_is_managed(field->as.string_val));
 ASSERT_EQ(gc_get_header(field->as.string_val)->ref_count,1);
 gc_release(field->as.string_val);field->as.string_val=strdup("raw-distinct");ASSERT(field->as.string_val);
 env_carrier_enter(env);Value replacement=create_string("new-distinct");env_carrier_track_string(env,replacement);
 ASSERT(env_carrier_store_string_field(env,record,0,replacement));env_carrier_leave(env);
 ASSERT(strcmp(field->as.string_val,"new-distinct")==0);ASSERT_EQ(gc_get_header(field->as.string_val)->ref_count,1);
 char text[]="stack";Value borrowed=initial;borrowed.as.string_val=text;
 ASSERT(env_carrier_store_string_field(env,record,0,borrowed));text[0]='S';
 ASSERT(strcmp(field->as.string_val,"stack")==0);ASSERT(field->as.string_val!=text);
 Value external=create_string("external");
 ASSERT(env_carrier_store_string_field(env,record,0,external));
 ASSERT(field->as.string_val!=external.as.string_val);ASSERT_EQ(gc_get_header(external.as.string_val)->ref_count,1);
 gc_release(external.as.string_val);ASSERT(strcmp(field->as.string_val,"external")==0);
 ASSERT_EQ(gc_get_header(field->as.string_val)->ref_count,1);
 Value caller=create_struct("Caller",names,&initial,1);char *identity=caller.as.struct_val->field_values[0].as.string_val;
 ASSERT(!env_carrier_store_string_field(env,caller,0,borrowed));
 ASSERT(caller.as.struct_val->field_values[0].as.string_val==identity);release_record(caller);
 identity=field->as.string_val;
 ASSERT(!env_carrier_store_string_field(env,record,-1,borrowed));
 ASSERT(!env_carrier_store_string_field(env,record,1,borrowed));
 ASSERT(!env_carrier_store_string_field(env,record,0,create_int(7)));
 ASSERT(field->as.string_val==identity);
 env_carrier_leave(env);ASSERT(env_carrier_collect(env));
 ASSERT_EQ(gc_get_stats().num_objects,0);ASSERT_EQ(gc_get_stats().current_usage,0);
 free_environment(env);NlCarrierHeapStats stats=env_carrier_last_retired_stats();
 ASSERT_EQ(stats.live,0);ASSERT_EQ(stats.registered,stats.destroyed+stats.transferred);
 puts("I preserve field references across 128 replacements, aliases, raw inputs and caller refusal before GC shutdown.");
}
static void mutated_escape(void) {
 Environment *env=create_environment();ASSERT(env_carrier_enable(env));
 ASSERT(env_carrier_enable_collection(env,NULL,0));env_carrier_enter(env);
 char *cell_names[]={"text"};Value initial=create_void();initial.type=VAL_STRING;
 initial.as.string_val="before";Value original=create_struct("Cell",cell_names,&initial,1);
 char *holder_names[]={"cell"};Value result=create_struct("Holder",holder_names,&original,1);
 release_record(original);env_carrier_track(env,result,true);
 Value child=eval_test_record_field(result,"cell");ASSERT_EQ(child.type,VAL_STRUCT);
 Value next=create_string("after");env_carrier_track_string(env,next);
 ASSERT(env_carrier_store_string_field(env,child,0,next));env_carrier_leave(env);
 env_carrier_export(env,result,false);free_environment(env);
 Value text=eval_test_record_field(child,"text");ASSERT_EQ(text.type,VAL_STRING);
 ASSERT(strcmp(text.as.string_val,"after")==0);ASSERT(gc_is_managed(text.as.string_val));
 ASSERT_EQ(gc_get_header(text.as.string_val)->ref_count,1);
 NlCarrierHeapStats stats=env_carrier_last_retired_stats();ASSERT_EQ(stats.live,0);
 ASSERT_EQ(stats.transferred,2);ASSERT_EQ(stats.registered,stats.destroyed+stats.transferred);
 release_record(result);ASSERT_EQ(gc_get_stats().num_objects,0);ASSERT_EQ(gc_get_stats().current_usage,0);
 puts("I preserve a mutated nested STRING field for my C caller after environment close.");
}
int main(void) {
 for(int carrier=0;carrier<2;++carrier) {
  size_t objects=gc_get_stats().num_objects, usage=gc_get_stats().current_usage;
  s_metadata_allocated=s_metadata_released=0;s_metadata_target="fresh_return_target";s_metadata_tracking=true;
  char lane_source[16384];ASSERT(strlen(source)<sizeof lane_source);strcpy(lane_source,source);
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
 field_references();
 mutated_escape();
 return 0;
}
