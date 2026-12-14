/* The caller's argument root snapshot remains attached across this call.
 * Return temporaries are never published/rooted before the terminal guard. */
static int emit_union_call(Nvm2cBuf *b,Nvm2cStack *st,const NvmModule *mod,
                          uint32_t idx,uint32_t callee,const uint8_t *kinds,
                          const uint8_t *result_fields,int tail) {
    if(callee>=mod->function_count)return 0;
    const NvmFunctionEntry *cf=&mod->functions[callee];
    int aggregate=cf->result_count==1 && aggregate_value_tag(cf->result_tag);
    const char *rt=c_result_type(b,cf,callee);
    char call[NVM2C_CALL_SIZE];
    if(!rt || !build_direct_call_output(b,st,mod,idx,callee,kinds,call,sizeof call,tail,
                                       aggregate?"&nunion_temporary":NULL))return 0;
    if(tail && st->sp) {nvm2c_fail(b,"I require an empty union tail operand remainder");return 0;}
    nvm2c_puts(b,"    {\n");
    if(aggregate)nvm2c_puts(b,"    nrec_t nunion_temporary = {0};\n");
    else if(cf->result_count)nvm2c_printf(b,"    %s nunion_temporary = {0};\n",rt);
    if(!aggregate && cf->result_count)nvm2c_printf(b,"    nunion_temporary = %s;\n",call);
    else nvm2c_printf(b,"    %s;\n",call);
    if(b->has_unwind)nvm2c_puts(b,"    if (nfx_halted) goto L_return;\n");
    if(aggregate)nvm2c_printf(b,"    (void)nunion_require(&nunion_temporary, %u, 3);\n",
                              cf->result_tag==TAG_UNION?AGG_VARIANT:AGG_RECORD);
    if(tail) {
        if(cf->result_count)nvm2c_puts(b,aggregate?"    *nresult = nunion_temporary;\n":"    nresult = nunion_temporary;\n");
        nvm2c_puts(b,"    goto L_return;\n");
    } else if(aggregate) {
        int result=stack_push_rec(b,st,NULL);
        if(result<0)return 0;
        nvm2c_printf(b,"    r[%d] = nunion_temporary;\n",result);
        memcpy(st->rec_k[result],result_fields+(size_t)callee*b->record_width,b->record_width);
    } else if(cf->result_count) {
        if(cf->result_tag==TAG_INT)stack_push_temp(b,st,"nunion_temporary");
        else if(cf->result_tag==TAG_BOOL)stack_push_bool(b,st,"nunion_temporary");
        else if(cf->result_tag==TAG_FLOAT)stack_push_float(b,st,"nunion_temporary");
        else if(cf->result_tag==TAG_STRING)stack_push_str(b,st,"nunion_temporary");
        else if(cf->result_tag==TAG_U8)stack_push_value(b,st,"nunion_temporary");
        else {nvm2c_fail(b,"I cannot publish this private union call result");return 0;}
    }
    nvm2c_puts(b,"    }\n");return !b->failed;
}
#ifdef NANO_UNION_FIELD_PRIVATE_NATIVE
static int union_guard_operand(Nvm2cBuf *b,const Nvm2cStack *st,unsigned depth,
                               unsigned kind,unsigned variants) {
    if(depth>=(unsigned)st->sp) {nvm2c_fail(b,"I lost a union guard operand");return 0;}
    unsigned at=(unsigned)st->sp-1-depth;int slot=st->slots[at];
    if(st->kinds[at]==NVM2C_VK_REC)
        nvm2c_printf(b,"    (void)nunion_require(&r[%d], %u, %u);\n",slot,kind,variants);
    else if(st->kinds[at]==NVM2C_VK_VALUE)
        nvm2c_printf(b,"    if (v[%d].kind != %u || !v[%d].text) NVM2C_ABORT();\n"
                      "    (void)nunion_require((const nrec_t *)v[%d].text, %u, %u);\n",
                      slot,kind==AGG_VARIANT?TAG_UNION:TAG_STRUCT,slot,slot,kind,variants);
    else {nvm2c_fail(b,"I require aggregate storage at a union guard");return 0;}
    return !b->failed;
}
static unsigned union_variant_mask(Nvm2cBuf *b,const Nvm2cUnionTargetContext *c,uint64_t origins) {
    unsigned result=0;
    for(unsigned i=0;i<64;i++)if(origins&(UINT64_C(1)<<i)) {
        NvmUnionFieldOrigin origin;
        if(!nvm_union_field_image_origin(c->image,i,&origin) || origin.kind!=NVM_UNION_FIELD_ORIGIN || origin.variant>=2) {
            nvm2c_fail(b,"I lost union result variant identities");return 0;
        }
        result|=1u<<origin.variant;
    }
    return result;
}
#endif
static int emit_union_site_guards(Nvm2cBuf *b,const Nvm2cStack *st,
                                 const Nvm2cUnionTargetContext *context,uint32_t function,uint32_t pc) {
    if(!context)return 1;
#ifdef NANO_UNION_FIELD_PRIVATE_NATIVE
    NvmUnionFieldExecutionInstruction row;
    if(!union_site(b,context,function,pc,&row))return 0;
    if(row.site.state==UFS_NOT_REQUIRED)return 1;
    if(row.site.state!=UFS_PROVED) {nvm2c_fail(b,"I cannot emit an unestablished union site");return 0;}
    switch(row.site.operation) {
    case UFS_RECORD_PACK:
        return union_guard_operand(b,st,0,AGG_VARIANT,union_variant_mask(b,context,row.site.input.origins));
    case UFS_VARIANT_PACK:
        if(row.site.member) {
            if(!st->sp) {nvm2c_fail(b,"I lost the INT union payload");return 0;}
            unsigned at=(unsigned)st->sp-1;
            if(st->kinds[at]==NVM2C_VK_VALUE)
                nvm2c_printf(b,"    if (v[%d].kind != %u) NVM2C_ABORT();\n",st->slots[at],TAG_INT);
            else if(st->kinds[at]!=NVM2C_VK_INT) {nvm2c_fail(b,"I require INT union payload storage");return 0;}
        }
        return !b->failed;
    case UFS_RECORD_GET:return union_guard_operand(b,st,0,AGG_RECORD,3);
    case UFS_RECORD_SET:
        return union_guard_operand(b,st,1,AGG_RECORD,3) &&
               union_guard_operand(b,st,0,AGG_VARIANT,union_variant_mask(b,context,row.site.input.origins));
    case UFS_PAYLOAD_GET:case UFS_TAG:
        return union_guard_operand(b,st,0,AGG_VARIANT,union_variant_mask(b,context,row.site.receiver.origins));
    case UFS_HALT:return 1;
    default:nvm2c_fail(b,"I cannot emit this union site operation");return 0;
    }
#else
    (void)b;(void)st;(void)function;(void)pc;return 0;
#endif
}
/* Validate the complete input tuple before pop, tail local replacement,
 * root-list mutation or collection. Generated checks allocate nothing. */
static int emit_union_arguments(Nvm2cBuf *b,const Nvm2cStack *st,
                                const Nvm2cUnionTargetContext *context,uint32_t callee) {
    if(!context)return 1;
#ifdef NANO_UNION_FIELD_PRIVATE_NATIVE
    NvmRecordArrayExecutionFunction function;
    if(!nvm_union_field_image_function(context->image,callee,&function) ||
       st->sp<0 || function.signature.arity>(unsigned)st->sp) {
        nvm2c_fail(b,"I lost the private union call input tuple");return 0;
    }
    for(uint16_t i=0;i<function.signature.arity;i++) {
        uint8_t tag;
        if(!nvm_union_field_image_parameter(context->image,callee,i,&tag)) {
            nvm2c_fail(b,"I lost a private union call parameter tag");return 0;
        }
        unsigned depth=function.signature.arity-1u-i;
        unsigned at=(unsigned)st->sp-1u-depth;int slot=st->slots[at];
        if(tag==TAG_STRUCT || tag==TAG_UNION) {
            if(!union_guard_operand(b,st,depth,tag==TAG_UNION?AGG_VARIANT:AGG_RECORD,3))return 0;
        } else if(st->kinds[at]==NVM2C_VK_VALUE) {
            nvm2c_printf(b,"    if (v[%d].kind != %u) NVM2C_ABORT();\n",slot,tag);
            if(tag==TAG_STRING)nvm2c_printf(b,"    if (!v[%d].text) NVM2C_ABORT();\n",slot);
        } else {
            uint8_t expected=tag==TAG_INT?NVM2C_VK_INT:tag==TAG_BOOL?NVM2C_VK_BOOL:
                             tag==TAG_FLOAT?NVM2C_VK_FLOAT:tag==TAG_STRING?NVM2C_VK_STR:NVM2C_VK_UNK;
            if(expected==NVM2C_VK_UNK || st->kinds[at]!=expected) {
                nvm2c_fail(b,"I require exact private union call argument storage");return 0;
            }
            if(tag==TAG_STRING)nvm2c_printf(b,"    if (!s[%d]) NVM2C_ABORT();\n",slot);
        }
    }
    return !b->failed;
#else
    (void)b;(void)st;(void)callee;return 0;
#endif
}
