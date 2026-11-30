/* I isolate the awaited-record custody question without changing original tests. */
#define main original_eval_suite_main
#include "test_eval.c"
#undef main
int main(void) {
    ASSERT_EQ(setvbuf(stdout, NULL, _IONBF, 0), 0);
    const char *source =
        "struct Item { value: int }\n"
        "async fn echo(item: Item) -> Item { return item }\n"
        "shadow echo { assert (== (echo Item { value: 7 }).value 7) }\n"
        "fn consume() -> int { let result: Item = (echo Item { value: 7 }) return result.value }\n"
        "shadow consume { assert (== (consume) 7) }\n"
        "fn main() -> int { return 0 }\n"
        "shadow main { assert (== (main) 0) }\n";
    RunCtx ctx;
    ASSERT(run_ctx_init(&ctx, source));
    Value result = call_function("consume", NULL, 0, ctx.env);
    ASSERT_EQ(result.type, VAL_INT); ASSERT_EQ(result.as.int_val, 7);
    ASSERT_EQ(nano_scheduler_pending_count(), 0);
    run_ctx_free(&ctx);
    puts("I complete my checked awaited-record assertions and environment teardown.");
    return 0;
}
