/* I run only the original unchecked-match payload in a fresh process. */
#define main original_eval_suite_main
#include "test_eval.c"
#undef main

int main(void) {
    test_eval_unchecked_match_child();
    return 91;
}
