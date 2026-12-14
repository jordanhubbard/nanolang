static int emit_union_identity(Nvm2cBuf *b,const Nvm2cUnionTargetContext *context) {
#ifdef NANO_UNION_FIELD_PRIVATE_NATIVE
    nvm2c_printf(b,"#define NUNION_RECORD_ORDINAL %u\n#define NUNION_UNION_ORDINAL %u\n"
                  "#define NUNION_PAYLOAD_VARIANT %u\n#define NUNION_EMPTY_VARIANT %u\n",
                  context->record_ordinal,context->union_ordinal,
                  context->payload_variant,context->empty_variant);
    nvm2c_puts(b,
#include "nvm2c_union_identity_private.inc"
    );
    return !b->failed;
#else
    (void)context;nvm2c_fail(b,"Private union native generation is not enabled");return 0;
#endif
}
static void emit_union_idle_check(Nvm2cBuf *b) {
    nvm2c_puts(b,"    if (nroot_head) NVM2C_ABORT();\n");
    if(b->has_unwind)nvm2c_puts(b,
        "    if (nfx_depth || nfx_handlers || nfx_head || nfx_floor || nfx_unwind || nfx_enter) NVM2C_ABORT();\n");
}
static void emit_union_marker_reset(Nvm2cBuf *b) {
    if(b->has_unwind)nvm2c_puts(b,"    nfx_halted = 0; nfx_top = 0; nfx_halt_result = 0;\n");
}
static int emit_union_invoke(Nvm2cBuf *b,const Nvm2cUnionTargetContext *context) {
#ifdef NANO_UNION_FIELD_PRIVATE_NATIVE
    NvmRecordArrayExecutionCounts counts;
    if(!nvm_union_field_image_counts(context->image,&counts)) {
        nvm2c_fail(b,"I lost private union root identities");return 0;
    }
    char name[64];
    nvm2c_puts(b,"typedef enum { NUNION_RETURNED, NUNION_HALTED } nunion_outcome;\n"
                 "static unsigned char nunion_busy;\n"
                 "static nunion_outcome nunion_invoke(int64_t *returned_value) {\n"
                 "    if (!returned_value || nunion_busy) NVM2C_ABORT();\n");
    emit_union_idle_check(b);
    nvm2c_puts(b,"    nunion_busy = 1;\n");
    emit_union_marker_reset(b);
    if(counts.initializer!=UINT32_MAX) {
        fn_c_name(context->module,counts.initializer,name,sizeof name);
        nvm2c_printf(b,"    (void)%s();\n",name);
        emit_union_idle_check(b);
        emit_union_marker_reset(b);
    }
    fn_c_name(context->module,counts.entry,name,sizeof name);
    nvm2c_printf(b,"    int64_t result = %s();\n",name);
    emit_union_idle_check(b);
    if(b->has_unwind)nvm2c_puts(b,"    if (nfx_halted) { nunion_busy = 0; return NUNION_HALTED; }\n");
    nvm2c_puts(b,"    *returned_value = result; nunion_busy = 0; return NUNION_RETURNED;\n}\n");
    return !b->failed;
#else
    (void)context; (void)emit_union_idle_check; (void)emit_union_marker_reset;
    nvm2c_fail(b,"Private union native generation is not enabled");return 0;
#endif
}
