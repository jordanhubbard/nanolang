#define main original_eval_main
#include "/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/literal-call-1149-20261130/fixed-normal-source/tests/test_eval.c"
#undef main
int main(int argc,char **argv) {ASSERT_EQ(setvbuf(stdout,NULL,_IONBF,0),0);ASSERT(argc==2);if(!strcmp(argv[1],"operations"))test_eval_hashmap_operations();else {ASSERT(!strcmp(argv[1],"has-remove"));test_eval_hashmap_has_and_remove();}puts("I completed the unchanged original HashMap method.");return 0;}
