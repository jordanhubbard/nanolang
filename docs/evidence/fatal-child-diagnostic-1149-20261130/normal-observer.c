#define main original_eval_main
#include "/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/literal-call-1149-20261130/fixed-normal-source/tests/test_eval.c"
#undef main
int main(int argc,char **argv) { ASSERT_EQ(setvbuf(stdout,NULL,_IONBF,0),0);ASSERT(argc==2);printf("I observe parent pid %ld mode %s.\n",(long)getpid(),argv[1]);if(!strcmp(argv[1],"map-prefix"))test_eval_hashmap_operations();else ASSERT(!strcmp(argv[1],"fatal-only"));test_eval_match_miss_is_terminal();puts("I completed the unchanged original fatal-match method.");return 0;}
