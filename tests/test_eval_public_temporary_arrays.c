/* I preserve every original higher-order assertion through the public C entry. */
#define main original_eval_suite_main
#include "test_eval.c"
#undef main

int main(void) {
    ASSERT(setvbuf(stdout, NULL, _IONBF, 0) == 0);
    test_eval_handler_return_higher_order();
    puts("I complete my original public-call temporary-array controls.");
    return 0;
}
