#include "/home/runner/work/nanolang/nanolang/src/nanovm/heap.c"
bool test_shared_slot(const VmHashMap *m,NanoValue k,uint32_t *s,bool *f){return hm_find_slot(m,k,s,f);}
