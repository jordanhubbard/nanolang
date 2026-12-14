/* Owning TU only: no caller-supplied prepared context/image capability. */
static char *nvm2c_emit_union_source(const NvmModule *source,char *error,size_t error_size) {
    NvmUnionFieldExecutionPlan *plan=NULL;
    NvmUnionFieldImage *image=NULL;
    NvmArrayEligibilityResult result=nvm_prepare_union_field_execution(source,&plan);
    char *text=NULL;
    if(result.status==NVM_ARRAY_ELIGIBLE)result=nvm_union_field_image_copy(plan,&image);
    nvm_union_field_execution_free(plan);
    if(result.status==NVM_ARRAY_ELIGIBLE) {
        Nvm2cUnionTargetContext context;
        Nvm2cUnionTargetResult target=nvm2c_union_target(image,UFN_WORK_LIMIT,&context);
        result=target.eligibility;
        if(result.status==NVM_ARRAY_ELIGIBLE)
            text=nvm2c_emit_context(context.module,error,error_size,NULL,TAG_VOID,&context);
    }
    if(result.status!=NVM_ARRAY_ELIGIBLE && error && error_size)
        snprintf(error,error_size,"%s",result.message);
    nvm_union_field_image_free(image);
    return text;
}
