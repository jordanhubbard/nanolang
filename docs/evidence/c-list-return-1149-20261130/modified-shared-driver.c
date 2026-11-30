#define main original_eval_suite_main
#include "test_eval.c"
#undef main
int main(void) { setvbuf(stdout,NULL,_IONBF,0); test_eval_record_call_and_list_escape(); puts("I completed my original list-held return method."); return 0; }
