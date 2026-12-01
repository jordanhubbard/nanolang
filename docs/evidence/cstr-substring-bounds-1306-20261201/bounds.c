
#include "runtime/nl_string.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static int fail_next, failures;
void *nano_cstr_test_malloc(size_t size) {
    if (fail_next) { fail_next=0; failures++; return NULL; }
    return malloc(size);
}
#define CHECK(c) do { if (!(c)) { fprintf(stderr,"I fail STRING bounds at line %d.\n",__LINE__); return 1; } } while(0)
int main(void) {
    struct Case { const char *text; int64_t start,length; const char *expected; } cases[] = {
        {"abcdef",1,INT64_MAX,"bcdef"}, {"abcdef",5,INT64_MAX,"f"},
        {"abcdef",0,INT64_MAX,"abcdef"}, {"abcdef",INT64_MIN,INT64_MAX,"abcdef"},
        {"abcdef",INT64_MAX,INT64_MAX,""}, {"abcdef",6,INT64_MAX,""},
        {"abcdef",7,1,""}, {"abcdef",1,INT64_MIN,""}, {"abcdef",1,-1,""},
        {"abcdef",1,0,""}, {"abcdef",1,1,"b"}, {"abcdef",1,4,"bcde"},
        {"abcdef",1,5,"bcdef"}, {"abcdef",1,6,"bcdef"}, {"abcdef",-1,2,"ab"},
        {"",0,INT64_MAX,""}, {NULL,INT64_MIN,INT64_MAX,""},
        {"A\xc3\xa9\xe8\x8c\xb6",1,INT64_MAX,"\xc3\xa9\xe8\x8c\xb6"},
        {"A\xc3\xa9\xe8\x8c\xb6",2,1,"\xa9"}
    };
    for (size_t i=0;i<sizeof(cases)/sizeof(cases[0]);i++) {
        char *result=nl_cstr_substring(cases[i].text,cases[i].start,cases[i].length);
        CHECK(result && !strcmp(result,cases[i].expected)); free(result);
    }
    char caller[]="abcdef";
    fail_next=1;
    char *empty=nl_cstr_substring(caller,1,INT64_MAX);
    CHECK(empty && !strcmp(empty,"") && !fail_next && failures==1); free(empty);
    CHECK(!strcmp(caller,"abcdef"));
    char *recovered=nl_cstr_substring(caller,1,INT64_MAX);
    CHECK(recovered && !strcmp(recovered,"bcdef") && recovered!=caller+1);
    recovered[0]='B'; CHECK(!strcmp(caller,"abcdef")); free(recovered);
    puts("CSTR-BOUNDS-OK"); return 0;
}
