/* Owning-TU draft. This file has not yet been compiled or executed.
 * Originals mode emits only the six retained selected modules, fail-fast.
 * Synthetic mode emits separately named outcome/ownership controls. */
#define UFE_MAIN retained_union_recipe_controls
#include "test_union_field_execution.c"
#ifndef NANO_UNION_FIELD_PRIVATE_NATIVE
#define NANO_UNION_FIELD_PRIVATE_NATIVE
#endif
#include "../../src/nanoisa/nvm2c.c"
int g_argc;char **g_argv;
static const char *native_directory;
static void native_file(const char *name,const char *suffix,const char *text) {
    char path[4096];int n=snprintf(path,sizeof path,"%s/%s%s",native_directory,name,suffix);
    CHECK(n>0&&(size_t)n<sizeof path);FILE *file=fopen(path,"wb");CHECK(file);
    size_t length=strlen(text);CHECK(fwrite(text,1,length,file)==length);CHECK(!fclose(file));
}
static char *native_translate(const NvmModule *module) {
    char error[512]={0};
    Nvm2cUnionTargetResult target=nvm2c_prepare_union_target_source(module);
    if(target.eligibility.status!=NVM_ARRAY_ELIGIBLE)
        fprintf(stderr,"target status=%u: %s\n",target.eligibility.status,target.eligibility.message);
    CHECK(target.eligibility.status==NVM_ARRAY_ELIGIBLE);
    char *text=nvm2c_emit_union_source(module,error,sizeof error);
    if(!text)fprintf(stderr,"private native lowering: %s\n",error);
    CHECK(text);return text;
}
static void native_companion(const char *name,const char *suffix,const char *body) {
    /* Test-owned companion only. Raw emitted text stays separately retained. */
    char header[512];int n=snprintf(header,sizeof header,
        "#define main original_guest_main\n#include \"%s.c\"\n#undef main\n"
        "#define REQUIRE(x) do { if (!(x)) { fprintf(stderr, \"control failed: %%s\\n\", #x); abort(); } } while (0)\n",name);
    CHECK(n>0&&(size_t)n<sizeof header);
    size_t length=strlen(header)+strlen(body)+1;char *probe=malloc(length);CHECK(probe);
    snprintf(probe,length,"%s%s",header,body);native_file(name,suffix,probe);free(probe);
}
static void native_emit(const char *name,const NvmModule *module,const char *body) {
    char *text=native_translate(module);native_file(name,".c",text);free(text);
    native_companion(name,"-probe.c",body);
}
static void native_original(const char *path,unsigned index) {
    FILE *file=fopen(path,"rb");CHECK(file);CHECK(!fseek(file,0,SEEK_END));long size=ftell(file);
    CHECK(size>0&&(unsigned long)size<=UINT32_MAX);rewind(file);uint8_t *bytes=malloc((size_t)size);CHECK(bytes);
    CHECK(fread(bytes,1,(size_t)size,file)==(size_t)size);CHECK(!fclose(file));
    NvmV2Module wire={0};CHECK(nvm_v2_module_deserialize(bytes,(size_t)size,&wire)==NVM_V2_OK);
    NvmModule *module=NULL;CHECK(nvm_v2_to_nvm_module(&wire,&module)==NVM_V2_OK&&module);
    CHECK(module->layout_size&&module->ownership_size);
    bool needs=false;CHECK(nvm_ownership_contracts_validate(module,&needs)==NVM_V2_OK&&needs);
    CHECK(!nvm_verify(module).ok);char error[512]={0};CHECK(!nvm2c_emit(module,error,sizeof error));
    char *text=native_translate(module);
    nvm_module_free(module);nvm_v2_module_free(&wire);memset(bytes,0xa5,(size_t)size);free(bytes);
    char name[40];snprintf(name,sizeof name,"original-%u",index);native_file(name,".c",text);free(text);
}
static void native_witness(uint8_t *code,size_t *n) {
    proof_i64(code,n,42);proof_pack(code,n,AGG_VARIANT,0,1);
    proof_pack(code,n,AGG_RECORD,0,1);u8(code,n,OP_POP);
}
static void native_global(uint8_t *code,size_t *n,uint8_t op,uint32_t slot) {u8(code,n,op);u32(code,n,slot);}
static void native_local(uint8_t *code,size_t *n,uint8_t op,uint16_t slot) {u8(code,n,op);u16(code,n,slot);}
static size_t native_branch(uint8_t *code,size_t *n) {size_t at=*n;u8(code,n,OP_JMP_FALSE);u32(code,n,0);return at;}
static void native_bind(uint8_t *code,size_t branch,size_t target) {patch(code,branch+1,(uint32_t)(target-branch));}
static void native_get(uint8_t *code,size_t *n) {u8(code,n,OP_AGG_GET);u16(code,n,0);}
static const char *native_retire=
    "    memset(nglobal,0,sizeof nglobal); nmap_collect();\n"
    "    REQUIRE(!nroot_head && !nrec_owned_head && !nagg_live_bytes && !nmap_live_bytes);\n";
static void native_counter(bool initializer) {
    UnionCase v;union_case(&v);uint8_t code[512];size_t n=0;native_witness(code,&n);
    native_global(code,&n,OP_LOAD_GLOBAL,0);u8(code,&n,OP_TYPE_CHECK);u8(code,&n,TAG_VOID);
    size_t existing=native_branch(code,&n);
    proof_i64(code,&n,initializer?0:1);native_global(code,&n,OP_STORE_GLOBAL,0);
    if(!initializer) {proof_i64(code,&n,123);u8(code,&n,OP_HALT);}
    native_bind(code,existing,n);
    if(initializer) {
        native_global(code,&n,OP_LOAD_GLOBAL,0);proof_i64(code,&n,1);u8(code,&n,OP_I64_ADD);
        u8(code,&n,OP_DUP);native_global(code,&n,OP_STORE_GLOBAL,0);
    } else {
        u8(code,&n,OP_PUSH_VOID);native_global(code,&n,OP_STORE_GLOBAL,0);
        proof_i64(code,&n,42);
    }
    u8(code,&n,OP_RET);proof_header(&v,code,n);
    char *strings[7];uint32_t lengths[7];
    if(initializer) {
        for(unsigned i=0;i<6;i++){strings[i]=v.c.module.strings[i];lengths[i]=v.c.module.string_lengths[i];}
        strings[6]="__init__";lengths[6]=8;v.c.module.strings=strings;v.c.module.string_lengths=lengths;
        v.c.module.string_count=7;v.function.name_idx=6;
    }
    char body[4096];snprintf(body,sizeof body,"int main(void) {\n    int64_t out=7654321;\n%s%s    return 0;\n}\n",
        initializer?
        "    REQUIRE(nunion_invoke(&out)==NUNION_RETURNED && out==2 && nglobal[0].integer==2);\n"
        "    REQUIRE(nunion_invoke(&out)==NUNION_RETURNED && out==4 && nglobal[0].integer==4);\n":
        "    REQUIRE(nunion_invoke(&out)==NUNION_HALTED && out==7654321 && nglobal[0].integer==1);\n"
        "    REQUIRE(!nunion_busy && !nroot_head && !nfx_depth);\n"
        "    REQUIRE(nunion_invoke(&out)==NUNION_RETURNED && out==42 && !nfx_halted);\n"
        "    REQUIRE(nglobal[0].kind==0); out=9876;\n"
        "    REQUIRE(nunion_invoke(&out)==NUNION_HALTED && out==9876);\n",native_retire);
    native_emit(initializer?"initializer-is-entry":"halt-return-reset",&v.c.module,body);
}
static void native_initializer_halt(void) {
    UnionCase v;union_case(&v);uint8_t code[512];size_t n=0;NvmFunctionEntry f[2]={{0}};
    f[0].result_count=1;f[0].result_tag=TAG_INT;
    native_global(code,&n,OP_LOAD_GLOBAL,0);proof_i64(code,&n,16);u8(code,&n,OP_EQ);u8(code,&n,OP_ASSERT);
    proof_i64(code,&n,99);native_global(code,&n,OP_STORE_GLOBAL,0);
    proof_i64(code,&n,42);proof_pack(code,&n,AGG_VARIANT,0,1);proof_pack(code,&n,AGG_RECORD,0,1);
    native_get(code,&n);native_get(code,&n);u8(code,&n,OP_RET);f[0].code_length=(uint32_t)n;
    f[1].name_idx=6;f[1].code_offset=(uint32_t)n;f[1].result_count=1;f[1].result_tag=TAG_INT;
    proof_i64(code,&n,16);native_global(code,&n,OP_STORE_GLOBAL,0);
    u8(code,&n,OP_PUSH_BOOL);u8(code,&n,0);size_t halt=native_branch(code,&n);
    proof_i64(code,&n,16);u8(code,&n,OP_RET);native_bind(code,halt,n);
    proof_i64(code,&n,777);u8(code,&n,OP_HALT);f[1].code_length=(uint32_t)n-f[1].code_offset;
    proof_header(&v,code,n);char *strings[7];uint32_t lengths[7];
    for(unsigned i=0;i<6;i++){strings[i]=v.c.module.strings[i];lengths[i]=v.c.module.string_lengths[i];}
    strings[6]="__init__";lengths[6]=8;v.c.module.strings=strings;v.c.module.string_lengths=lengths;v.c.module.string_count=7;
    proof_functions(&v,f,2);char body[3072];snprintf(body,sizeof body,
        "int main(void) { int64_t out=7654321;\n"
        "    REQUIRE(nunion_invoke(&out)==NUNION_RETURNED && out==42);\n"
        "    REQUIRE(nglobal[0].kind==1 && nglobal[0].integer==99 && !nfx_halted);\n"
        "    out=8765432; REQUIRE(nunion_invoke(&out)==NUNION_RETURNED && out==42);\n"
        "    REQUIRE(nglobal[0].integer==99 && !nunion_busy && !nroot_head && !nfx_depth);\n%s    return 0; }\n",native_retire);
    native_emit("initializer-halt-order",&v.c.module,body);
    native_companion("initializer-halt-order","-reject-probe.c",
        "#include <signal.h>\n#include <unistd.h>\n"
        "static int64_t test_output=7654321; static unsigned expected_busy,expected_depth,expected_handlers;\n"
        "static nroot_frame *expected_root; static nfx_handler *expected_head,*expected_floor;\n"
        "static nfx_frame *expected_unwind; static nfx_activation *expected_enter;\n"
        "static void rejected(int signal_number) {\n"
        "    if (signal_number!=SIGABRT || test_output!=7654321 || nglobal[0].kind!=0 ||\n"
        "        nunion_busy!=expected_busy || nfx_depth!=expected_depth || nfx_handlers!=expected_handlers ||\n"
        "        nroot_head!=expected_root || nfx_head!=expected_head || nfx_floor!=expected_floor ||\n"
        "        nfx_unwind!=expected_unwind || nfx_enter!=expected_enter || nfx_halted!=1) _exit(87);\n"
        "    static const char message[]=\"pre-effect state preserved\\n\";\n"
        "    (void)write(2,message,sizeof message-1); _exit(86);\n}\n"
        "int main(int argc,char **argv) {\n"
        "    REQUIRE(argc==2); nroot_frame root={0}; nfx_handler handler={0};\n"
        "    nfx_frame frame={0}; nfx_activation activation={0}; nfx_halted=1;\n"
        "    int null_output=!strcmp(argv[1],\"null\");\n"
        "    if (!strcmp(argv[1],\"busy\")) nunion_busy=1;\n"
        "    else if (!strcmp(argv[1],\"root\")) nroot_head=&root;\n"
        "    else if (!strcmp(argv[1],\"depth\")) nfx_depth=1;\n"
        "    else if (!strcmp(argv[1],\"handlers\")) nfx_handlers=1;\n"
        "    else if (!strcmp(argv[1],\"head\")) nfx_head=&handler;\n"
        "    else if (!strcmp(argv[1],\"floor\")) nfx_floor=&handler;\n"
        "    else if (!strcmp(argv[1],\"unwind\")) nfx_unwind=&frame;\n"
        "    else if (!strcmp(argv[1],\"enter\")) nfx_enter=&activation;\n"
        "    else REQUIRE(null_output);\n"
        "    expected_busy=nunion_busy; expected_depth=nfx_depth; expected_handlers=nfx_handlers;\n"
        "    expected_root=nroot_head; expected_head=nfx_head; expected_floor=nfx_floor;\n"
        "    expected_unwind=nfx_unwind; expected_enter=nfx_enter;\n"
        "    REQUIRE(signal(SIGABRT,rejected)!=SIG_ERR);\n"
        "    (void)nunion_invoke(null_output?NULL:&test_output); return 88;\n}\n");
}
static void native_call_halt(bool tail) {
    UnionCase v;union_case(&v);uint8_t code[512];size_t n=0;NvmFunctionEntry f[3]={{0}};
    uint8_t tag=TAG_BOOL;uint8_t *parameters[3]={NULL,&tag,&tag};
    f[0].result_tag=TAG_INT;f[0].result_count=1;
    u8(code,&n,OP_PUSH_BOOL);u8(code,&n,0);u8(code,&n,OP_CALL);u32(code,&n,1);
    proof_pack(code,&n,AGG_RECORD,0,1);native_get(code,&n);native_get(code,&n);u8(code,&n,OP_RET);
    f[0].code_length=(uint32_t)n;
    for(unsigned i=1;i<3;i++) {
        f[i].name_idx=i;f[i].code_offset=(uint32_t)n;f[i].arity=1;f[i].local_count=1;
        f[i].result_count=1;f[i].result_tag=TAG_UNION;native_local(code,&n,OP_LOAD_LOCAL,0);
        if(i==1){u8(code,&n,tail?OP_TAIL_CALL:OP_CALL);u32(code,&n,2);if(!tail)u8(code,&n,OP_RET);}
        else {
            size_t halt=native_branch(code,&n);proof_i64(code,&n,42);proof_pack(code,&n,AGG_VARIANT,0,1);u8(code,&n,OP_RET);
            native_bind(code,halt,n);proof_i64(code,&n,999);u8(code,&n,OP_HALT);
        }
        f[i].code_length=(uint32_t)n-f[i].code_offset;
    }
    proof_header(&v,code,n);v.c.module.function_param_types=parameters;proof_functions(&v,f,3);
    char name[64];fn_c_name(&v.c.module,1,name,sizeof name);char body[4096];
    snprintf(body,sizeof body,
        "int main(void) { int64_t out=13579;\n"
        "    REQUIRE(nunion_invoke(&out)==NUNION_HALTED && out==13579);\n"
        "    REQUIRE(!nunion_busy && !nroot_head && !nfx_depth);\n"
        "    nrec_t saved, result; memset(&result,0xa5,sizeof result); saved=result;\n"
        "    nfx_halted=0; %s(&result,0);\n"
        "    REQUIRE(nfx_halted && !memcmp(&result,&saved,sizeof result));\n"
        "    REQUIRE(!nroot_head && !nfx_depth);\n"
        "    nfx_halted=0; %s(&result,1);\n"
        "    REQUIRE(!nfx_halted && nunion_require(&result,1,1)->f[0]==42);\n"
        "    nmap_collect(); REQUIRE(!nrec_owned_head && !nagg_live_bytes); return 0; }\n",name,name);
    native_emit(tail?"tail-aggregate-halt":"call-aggregate-halt",&v.c.module,body);
}
static void native_none(void) {
    UnionCase v;union_case(&v);uint8_t code[512];size_t n=0;NvmFunctionEntry f[3]={{0}};
    f[0].result_tag=TAG_INT;f[0].result_count=1;
    u8(code,&n,OP_CALL);u32(code,&n,1);u8(code,&n,OP_DUP);native_global(code,&n,OP_STORE_GLOBAL,0);
    proof_pack(code,&n,AGG_RECORD,0,1);u8(code,&n,OP_DUP);native_global(code,&n,OP_STORE_GLOBAL,1);
    u8(code,&n,OP_CALL);u32(code,&n,2);u8(code,&n,OP_POP);native_get(code,&n);u8(code,&n,OP_AGG_TAG);u8(code,&n,OP_RET);
    f[0].code_length=(uint32_t)n;f[1].name_idx=1;f[1].code_offset=(uint32_t)n;f[1].result_count=1;f[1].result_tag=TAG_UNION;
    proof_pack(code,&n,AGG_VARIANT,1,0);u8(code,&n,OP_RET);f[1].code_length=(uint32_t)n-f[1].code_offset;
    f[2].name_idx=2;f[2].code_offset=(uint32_t)n;f[2].result_count=1;f[2].result_tag=TAG_INT;
    proof_i64(code,&n,0);u8(code,&n,OP_RET);f[2].code_length=(uint32_t)n-f[2].code_offset;
    proof_header(&v,code,n);proof_functions(&v,f,3);
    char body[3072];snprintf(body,sizeof body,
        "int main(void) { int64_t out=0;\n"
        "    REQUIRE(nunion_invoke(&out)==NUNION_RETURNED && out==1);\n"
        "    const nrec_t *u=(const nrec_t *)nglobal[0].text, *r=(const nrec_t *)nglobal[1].text;\n"
        "    REQUIRE(nglobal[0].kind==10 && nglobal[1].kind==8);\n"
        "    REQUIRE(nunion_require(u,1,2)->n==0 && nunion_require(r,0,3)->rec[0]==u);\n"
        "    nmap_collect(); REQUIRE(r->rec[0]==u && u->n==0);\n"
        "    REQUIRE(nunion_invoke(&out)==NUNION_RETURNED && out==1);\n%s    return 0; }\n",native_retire);
    native_emit("none-helper-global",&v.c.module,body);
}
static void native_u8(bool tail) {
    UnionCase v;union_case(&v);uint8_t code[512];size_t n=0;NvmFunctionEntry f[3]={{0}};
    uint8_t tag=TAG_U8;uint8_t *parameters[3]={NULL,&tag,&tag};
    f[0].result_count=1;f[0].result_tag=TAG_INT;native_witness(code,&n);
    u8(code,&n,OP_PUSH_U8);u8(code,&n,231);u8(code,&n,OP_CALL);u32(code,&n,1);u8(code,&n,OP_CAST_INT);u8(code,&n,OP_RET);
    f[0].code_length=(uint32_t)n;
    for(unsigned i=1;i<3;i++) {
        f[i].name_idx=i;f[i].code_offset=(uint32_t)n;f[i].arity=1;f[i].local_count=1;f[i].result_count=1;f[i].result_tag=TAG_U8;
        native_local(code,&n,OP_LOAD_LOCAL,0);
        if(i==1){u8(code,&n,tail?OP_TAIL_CALL:OP_CALL);u32(code,&n,2);}
        if(i==2||!tail)u8(code,&n,OP_RET);
        f[i].code_length=(uint32_t)n-f[i].code_offset;
    }
    proof_header(&v,code,n);v.c.module.function_param_types=parameters;proof_functions(&v,f,3);
    native_emit(tail?"u8-tail":"u8-call",&v.c.module,
        "int main(void) { int64_t out=0; REQUIRE(nunion_invoke(&out)==NUNION_RETURNED && out==231);\n"
        "    REQUIRE(nunion_invoke(&out)==NUNION_RETURNED && out==231);\n"
        "    nmap_collect(); REQUIRE(!nroot_head && !nrec_owned_head && !nagg_live_bytes); return 0; }\n");
}
static void native_alias(void) {
    UnionCase v;union_case(&v);uint8_t code[512];size_t n=0;NvmFunctionEntry f[2]={{0}};
    f[0].local_count=2;f[0].result_count=1;f[0].result_tag=TAG_INT;
    proof_i64(code,&n,42);proof_pack(code,&n,AGG_VARIANT,0,1);u8(code,&n,OP_DUP);native_local(code,&n,OP_STORE_LOCAL,1);
    proof_pack(code,&n,AGG_RECORD,0,1);native_local(code,&n,OP_STORE_LOCAL,0);
    native_local(code,&n,OP_LOAD_LOCAL,0);proof_pack(code,&n,AGG_VARIANT,1,0);u8(code,&n,OP_AGG_SET);u16(code,&n,0);
    native_global(code,&n,OP_STORE_GLOBAL,0);native_local(code,&n,OP_LOAD_LOCAL,1);native_global(code,&n,OP_STORE_GLOBAL,1);
    u8(code,&n,OP_CALL);u32(code,&n,1);u8(code,&n,OP_POP);
    native_local(code,&n,OP_LOAD_LOCAL,1);native_get(code,&n);u8(code,&n,OP_RET);f[0].code_length=(uint32_t)n;
    f[1].name_idx=1;f[1].code_offset=(uint32_t)n;f[1].result_count=1;f[1].result_tag=TAG_INT;
    proof_i64(code,&n,0);u8(code,&n,OP_RET);f[1].code_length=(uint32_t)n-f[1].code_offset;
    proof_header(&v,code,n);proof_functions(&v,f,2);char body[3072];snprintf(body,sizeof body,
        "int main(void) { int64_t out=0; REQUIRE(nunion_invoke(&out)==NUNION_RETURNED && out==42);\n"
        "    const nrec_t *r=(const nrec_t *)nglobal[0].text, *old=(const nrec_t *)nglobal[1].text;\n"
        "    REQUIRE(nglobal[0].kind==8 && nglobal[1].kind==10);\n"
        "    REQUIRE(nunion_require(r,0,3)->rec[0]!=old && r->rec[0]->tag==1);\n"
        "    REQUIRE(nunion_require(old,1,1)->f[0]==42); nmap_collect();\n"
        "    REQUIRE(old->f[0]==42 && r->rec[0]->tag==1);\n%s    return 0; }\n",native_retire);
    native_emit("retained-old-alias",&v.c.module,body);
}
int main(int argc,char **argv) {
    CHECK(argc==2||argc==8);native_directory=argv[1];
    if(argc==8) {for(unsigned i=0;i<6;i++)native_original(argv[i+2],i);}
    else {native_counter(true);native_counter(false);native_initializer_halt();native_call_halt(false);native_call_halt(true);
          native_none();native_u8(false);native_u8(true);native_alias();}
    printf("PASS %u private union native emission checks; originals=%u; generated execution is separate\n",checks,argc==8?6u:0u);
    return 0;
}
