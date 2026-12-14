/* Emitter-local borrows only. No context is accepted at an external entry. */
#ifdef NANO_UNION_FIELD_PRIVATE_NATIVE
static int union_site(Nvm2cBuf *b,const Nvm2cUnionTargetContext *context,
                      uint32_t function,uint32_t pc,NvmUnionFieldExecutionInstruction *out) {
    NvmRecordArrayExecutionFunction f;
    if(!context || !nvm_union_field_image_function(context->image,function,&f))goto invalid;
    uint32_t lo=0,hi=f.instruction_count;
    while(lo<hi) {
        uint32_t mid=lo+(hi-lo)/2;
        if(!nvm_union_field_image_instruction(context->image,f.instruction_start+mid,out))goto invalid;
        if(out->base.pc<pc)lo=mid+1;else hi=mid;
    }
    if(lo>=f.instruction_count ||
       !nvm_union_field_image_instruction(context->image,f.instruction_start+lo,out) ||
       out->base.pc!=pc)goto invalid;
    return 1;
invalid:
    nvm2c_fail(b,"I lost the private union native instruction correspondence");return 0;
}
#endif
static int union_sim_pack(Nvm2cBuf *b,const Nvm2cUnionTargetContext *context,
                          uint32_t function,uint32_t pc,uint8_t kind,
                          uint16_t index,NvmShapeId field) {
    if(!context)return 1;
#ifdef NANO_UNION_FIELD_PRIVATE_NATIVE
    NvmUnionFieldExecutionInstruction row;
    if(!union_site(b,context,function,pc,&row))return 0;
    if(row.site.state!=UFS_PROVED || index!=0 ||
       (kind==AGG_RECORD && row.site.operation!=UFS_RECORD_PACK) ||
       (kind==AGG_VARIANT && row.site.operation!=UFS_VARIANT_PACK)) {
        nvm2c_fail(b,"I require the exact union native pack site");return 0;
    }
    /* A containing field is an aggregate identity, never its INT payload. */
    if(kind==AGG_RECORD)return shape_type(b,field,NVM_SHAPE_RECORD);
    return 1; /* Existing variant boxing preserves the INT tag. */
#else
    (void)b;(void)function;(void)pc;(void)kind;(void)index;(void)field;return 0;
#endif
}
/* Declaration shape describes permitted storage, not active variant presence.
 * Runtime site guards still establish count/variant before payload access. */
static int union_shape_exact(Nvm2cBuf *b,NvmShapeId shape,uint8_t tag) {
    if(!shape_type(b,shape,NVM_SHAPE_RECORD))return 0;
    if(tag==TAG_STRUCT) {
        shape=shape_child(b,shape,0);
        if(!shape_type(b,shape,NVM_SHAPE_RECORD))return 0;
    }
    NvmShapeId payload=shape_child(b,shape,0);
    return shape_type(b,payload,NVM_SHAPE_OPTIONAL) &&
           shape_type(b,shape_child(b,payload,0),NVM_SHAPE_VARIANT_SCALAR);
}
static int union_seed_function(Nvm2cBuf *b,const Nvm2cUnionTargetContext *context,
                               const NvmModule *mod,uint32_t function) {
    if(!context)return 1;
#ifdef NANO_UNION_FIELD_PRIVATE_NATIVE
    const NvmFunctionEntry *f=&mod->functions[function];
    if(f->result_count && (f->result_tag==TAG_STRUCT || f->result_tag==TAG_UNION) &&
       !union_shape_exact(b,shape_variable(b,&b->shape_results[function]),f->result_tag))return 0;
    for(uint16_t p=0;p<f->arity;p++) {
        uint8_t tag;
        if(!nvm_union_field_image_parameter(context->image,function,p,&tag)) {
            nvm2c_fail(b,"I lost a copied union parameter");return 0;
        }
        if((tag==TAG_STRUCT || tag==TAG_UNION) &&
           !union_shape_exact(b,shape_variable(b,&b->shape_locals[(size_t)function*b->local_width+p]),tag))return 0;
    }
    return 1;
#else
    (void)b;(void)mod;(void)function;return 0;
#endif
}
static int union_seed_global_load(Nvm2cBuf *b,const Nvm2cUnionTargetContext *context,
                                  uint32_t global,NvmShapeId value) {
    if(!context)return 1;
#ifdef NANO_UNION_FIELD_PRIVATE_NATIVE
    NvmRecordValueOrigins facts;
    if(!nvm_union_field_image_global(context->image,global,&facts)) {
        nvm2c_fail(b,"I lost a copied union global history");return 0;
    }
    uint16_t tags=facts.tags&~(uint16_t)(1u<<TAG_VOID);
    if(tags==(1u<<TAG_STRUCT) || tags==(1u<<TAG_UNION))
        return union_shape_exact(b,shape_child(b,value,0),tags==(1u<<TAG_UNION)?TAG_UNION:TAG_STRUCT);
    return 1; /* Mixed/scalar histories keep existing checked tagged storage. */
#else
    (void)b;(void)global;(void)value;return 0;
#endif
}
