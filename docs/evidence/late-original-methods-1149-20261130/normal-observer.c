#define main original_eval_suite_main
#include "/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/fresh-child-1149-20261130/normal-source/tests/test_eval.c"
#undef main
int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    if (argc != 2) return 2;
    if (strcmp(argv[1], "record_literal_copy_and_escape") == 0) { test_eval_record_literal_copy_and_escape(); puts("I completed my unchanged original method."); return 0; }
    if (strcmp(argv[1], "record_string_local_lifetime") == 0) { test_eval_record_string_local_lifetime(); puts("I completed my unchanged original method."); return 0; }
    if (strcmp(argv[1], "empty_array_aliases") == 0) { test_eval_empty_array_aliases(); puts("I completed my unchanged original method."); return 0; }
    if (strcmp(argv[1], "record_call_and_list_escape") == 0) { test_eval_record_call_and_list_escape(); puts("I completed my unchanged original method."); return 0; }
    if (strcmp(argv[1], "record_alias_across_direct_calls") == 0) { test_eval_record_alias_across_direct_calls(); puts("I completed my unchanged original method."); return 0; }
    if (strcmp(argv[1], "union_with_data") == 0) { test_eval_union_with_data(); puts("I completed my unchanged original method."); return 0; }
    return 2;
}
