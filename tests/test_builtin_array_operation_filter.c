/* I compare exact acceptance with my former two-step classifier. */
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif
#ifdef NDEBUG
#error I require active assertions for my native boundary fixture.
#endif
#include "builtins_registry.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#ifdef NANO_ARRAY_FILTER_COUNTER_OBJECT
static volatile size_t comparisons;
__attribute__((noinline)) static int counted_strcmp(const char *left, const char *right) {
    ++comparisons;
    return strcmp(left, right);
}
/* I instrument a separate diagnostic translation unit, after SDK headers. */
#ifdef strcmp
#pragma push_macro("strcmp")
#undef strcmp
#define RESTORE_FILTER_STRCMP 1
#endif
#define strcmp counted_strcmp
#define builtin_registry counted_builtin_registry
#define builtin_registry_count counted_builtin_registry_count
#define builtin_find counted_builtin_find
#define builtin_c_name counted_builtin_c_name
#define builtin_is_known counted_builtin_is_known
#define builtin_array_operation counted_builtin_array_operation
#define builtin_is_array_operation counted_builtin_is_array_operation
#include "../src/builtins_registry.c"
#endif

/* I retain these two old bodies verbatim apart from their private names. */
static const char *old_array_operation(const char *name) {
    if (!name) return NULL;
    if (!strcmp(name, "array_map")) return "map";
    if (!strcmp(name, "array_filter")) return "filter";
    if (!strcmp(name, "array_fold")) return "reduce";
    return name;
}
static bool old_is_array_operation(const char *name) {
    const char *operation = old_array_operation(name);
    return operation && (!strcmp(operation, "map") || !strcmp(operation, "filter") ||
                         !strcmp(operation, "reduce"));
}

#ifdef NANO_ARRAY_FILTER_COUNTER_OBJECT
#undef strcmp
#ifdef RESTORE_FILTER_STRCMP
#pragma pop_macro("strcmp")
#endif
size_t nano_filter_comparisons(const char *name, bool reference) {
    comparisons = 0;
    bool result = reference ? old_is_array_operation(name) : counted_builtin_is_array_operation(name);
    /* I force the observed predicate result to remain part of this control. */
    assert(result == old_is_array_operation(name));
    /* The oracle above also uses my counter; sample only the requested call. */
    comparisons = 0;
    volatile bool selected = reference ? old_is_array_operation(name) : counted_builtin_is_array_operation(name);
    (void)selected;
    return comparisons;
}
bool nano_filter_counter_enabled(void) {
#if defined(NANO_ARRAY_OPERATION_FILTER) && !defined(NANO_DISABLE_ARRAY_OPERATION_FILTER)
    return true;
#else
    return false;
#endif
}
#else
size_t nano_filter_comparisons(const char *, bool);
bool nano_filter_counter_enabled(void);
static size_t cases, boundary_cases;
static void check(const char *name) {
    assert(builtin_is_array_operation(name) == old_is_array_operation(name));
    const char *actual = builtin_array_operation(name);
    const char *expected = old_array_operation(name);
    if (!name) assert(!actual && !expected);
    else {
        assert(actual && expected);
        if (actual != expected) assert(!strcmp(actual, expected));
        bool alias = !strcmp(name,"array_map") || !strcmp(name,"array_filter") || !strcmp(name,"array_fold");
        if (!alias) assert(actual == name);
        else {
            assert(actual != name);
            assert(actual == builtin_array_operation(name));
        }
    }
    ++cases;
}
static void mutations(const char *name) {
    size_t size = strlen(name);
    unsigned char *text = malloc(size + 2);
    assert(text);
    memcpy(text, name, size+1);
    check((char *)text);
    for (size_t position=0; position<=size; ++position) {
        unsigned char original=text[position];
        for (unsigned int byte=0; byte<=255; ++byte) {
            text[position]=(unsigned char)byte;
            text[size+1]=0;
            check((char *)text);
        }
        text[position]=original;
    }
    free(text);
}
static void boundary(const char *name) {
    long page=sysconf(_SC_PAGESIZE);
    assert(page>0 && (size_t)page>strlen(name));
    char *region=mmap(NULL,(size_t)page*3,PROT_NONE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
    assert(region!=MAP_FAILED);
    assert(!mprotect(region+page,(size_t)page,PROT_READ|PROT_WRITE));
    size_t size=strlen(name);
    for(size_t length=0;length<=size;++length) {
        char *last=region+2*page-length-1;
        memcpy(last,name,length);last[length]=0;check(last);++boundary_cases;
        char *first=region+page;
        memcpy(first,name,length);first[length]=0;check(first);++boundary_cases;
        char *heap=malloc(length+1);assert(heap);
        memcpy(heap,name,length);heap[length]=0;check(heap);++boundary_cases;free(heap);
    }
    assert(!munmap(region,(size_t)page*3));
}
int main(void) {
    const char *names[]={"map","filter","reduce","array_map","array_filter","array_fold", "Map","FILTER","reduce ","map\0x","fold","array_foldx","filter2","Mod.map","#function:0",""};
    check(NULL);
    for(size_t i=0;i<sizeof names/sizeof names[0];++i) {check(names[i]);mutations(names[i]);boundary(names[i]);}
    for(int i=0;i<builtin_registry_count;++i)mutations(builtin_registry[i].name);
    char pair[3]={0,0,0};
    for(unsigned int first=1;first<=255;++first) {
        pair[0]=(char)first;
        for(unsigned int second=0;second<=255;++second) {pair[1]=(char)second;check(pair);}
    }
    char long_prefix[4096];memset(long_prefix,'a',sizeof long_prefix);long_prefix[sizeof long_prefix-1]=0;
    memcpy(long_prefix,"array_fold",10);mutations(long_prefix);boundary(long_prefix);
    assert(nano_filter_comparisons("map",true)>0);
    bool enabled=nano_filter_counter_enabled();
    const char *positive[]={"array_map","filter","map","reduce"};
    for(size_t i=0;i<sizeof positive/sizeof positive[0];++i)assert(nano_filter_comparisons(positive[i],false)>0);
    size_t rejected=0;
    for(unsigned int byte=0;byte<=255;++byte) {
        if(byte=='a'||byte=='f'||byte=='m'||byte=='r')continue;
        char text[2]={(char)byte,0};
        size_t count=nano_filter_comparisons(text,false);
        if(enabled)assert(count==0);else assert(count>0);
        assert(nano_filter_comparisons(text,true)>0);++rejected;
    }
    printf("{\"cases\":%zu,\"boundary_cases\":%zu,\"registry_names\":%d,\"rejected_initials\":%zu,\"filtered\":%d}\n",cases,boundary_cases,builtin_registry_count,rejected,enabled);
    puts("I preserve all six array spellings and canonical pointer boundaries.");
    return 0;
}
#endif
