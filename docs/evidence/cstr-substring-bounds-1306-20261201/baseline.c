#include "runtime/nl_string.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
int main(void) { char *result=nl_cstr_substring("abcdef",1,INT64_MAX); if(!result || strcmp(result,"bcdef")) return 2; free(result); return 0; }
