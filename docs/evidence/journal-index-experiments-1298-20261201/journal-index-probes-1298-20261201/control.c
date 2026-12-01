#include "source/src/env.c"
#include <assert.h>
int g_argc; char **g_argv;
int main(void) {
    JournalValue values[7] = {0}; size_t slots[16] = {0};
    uintptr_t keys[] = {0x1000,0x1080,0x1100,0x1000,0x1180,0x1200,0x1280};
    struct EnvValueJournal j = {.values=values,.count=7,.capacity=7,.slots=slots,.slot_count=16};
    for (size_t i=0;i<7;++i) {
        values[i].value.type=VAL_STRUCT; values[i].value.as.struct_val=(void *)keys[i];
        if (i==3) {values[i].value.type=VAL_UNION;values[i].value.as.union_val=(void *)keys[i];}
        if (i==6) {values[i].value.type=VAL_HASHMAP;values[i].value.as.int_val=(int64_t)keys[i];}
        values[i].shared=(void *)(uintptr_t)1;values[i].resources=(void *)(uintptr_t)1;values[i].record_children=(void *)(uintptr_t)1;
        slots[journal_slot(&j,(void *)keys[i])]=i+1;
    }
    JournalValue original_values[7];size_t original_slots[16];memcpy(original_values,values,sizeof values);memcpy(original_slots,slots,sizeof slots);
    ObserverProbeStats current,alternate;
    assert(observer_probe_table(&j,false,&current));assert(current.unique==6 && current.displacement==15 && current.maximum==5);
    for(size_t i=0;i<6;++i)assert(current.histogram[i]==1);
    assert(observer_probe_table(&j,true,&alternate));assert(alternate.unique==6);
    assert(memcmp(original_values,values,sizeof values)==0 && memcmp(original_slots,slots,sizeof slots)==0);
    size_t save=slots[0];slots[0]=8;assert(!observer_probe_table(&j,false,&current));slots[0]=2;assert(!observer_probe_table(&j,false,&current));slots[0]=save;
    j.count=8;assert(!observer_probe_table(&j,false,&current));j.count=7;
    j.slot_count=12;assert(!observer_probe_table(&j,false,&current));j.slot_count=SIZE_MAX/2+1;assert(!observer_probe_table(&j,false,&current));j.slot_count=16;
    Value old=values[0].value;values[0].value.type=VAL_INT;assert(!observer_probe_table(&j,false,&current));values[0].value=old;
    Environment target={0};env_index_probe_enable(&target);observer_probe_checkpoint(NULL);observer_probe_checkpoint((Environment *)(uintptr_t)1);
    JournalValue *large=calloc(262144,sizeof *large);assert(large);size_t one[16]={0};
    for(size_t i=0;i<262144;++i){large[i].value.type=VAL_STRUCT;large[i].value.as.struct_val=(void *)(uintptr_t)0x1000;}
    struct EnvValueJournal big={.values=large,.count=262143,.capacity=262144,.slots=one,.slot_count=16};one[0]=262143;target.value_journal=&big;
    observer_probe_checkpoint(&target);assert(!observer_probe_emitted);big.count=262144;one[0]=262144;
    observer_probe_checkpoint(&target);assert(observer_probe_emitted);observer_probe_checkpoint(&target);free(large);
    puts("I match real slots, retain duplicate-key history, refuse malformed metadata and observe the threshold once without reading payload pointees.");return 0;
}
