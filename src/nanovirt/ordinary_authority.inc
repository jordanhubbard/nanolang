/* I publish complete ordinary declarations, independently of instruction flow. */
#include "../nanoisa/ownership_contracts.h"
#include "../nanoisa/retained_layouts.h"
#include "../nanoisa/record_array_admission.h"
#include "../nanoisa/record_map_publication.h"
#include "../nanoisa/verifier.h"
static void ordinary_word(uint8_t *out,uint32_t value,unsigned width) {
    for(unsigned i=0;i<width;i++)out[i]=(uint8_t)(value>>(i*8));
}
static uint32_t ordinary_record_index(ASTNode *const *records,unsigned count,const char *name) {
    if(name)for(unsigned i=0;i<count;i++)
        if(!strcmp(name,records[i]->as.struct_def.name))return i;
    return NVM_V2_NO_INDEX;
}
static uint32_t ordinary_enum_index(ASTNode *const *enums,unsigned count,const char *name) {
    if(name)for(unsigned i=0;i<count;i++)
        if(!strcmp(name,enums[i]->as.enum_def.name))return i;
    return NVM_V2_NO_INDEX;
}
static uint32_t ordinary_union_index(ASTNode *const *unions,unsigned count,const char *name) {
    if(name)for(unsigned i=0;i<count;i++)
        if(!strcmp(name,unions[i]->as.union_def.name))return i;
    return NVM_V2_NO_INDEX;
}
/* I omit optional facts for cyclic declarations without rejecting source. */
static bool ordinary_graph(const NvmV2Layouts *layouts,ASTNode *const *records,
                           unsigned struct_count,unsigned union_count) {
    if (layouts->count > 256) return false;
    uint8_t colors[256] = {0};
    uint32_t stack[256], next[256] = {0};
    for (uint32_t root = 0; root < layouts->count; root++) {
        if (colors[root]) continue;
        unsigned depth = 1; stack[0] = root; colors[root] = 1;
        while (depth) {
            uint32_t current = stack[depth - 1];
            const NvmV2Layout *record = &layouts->items[current];
            if (next[current] == record->field_count) {
                colors[current] = 2; depth--; continue;
            }
            uint16_t field_idx = (uint16_t)next[current]++;
            uint32_t child = record->fields[field_idx].nested_idx;
            if (child == NVM_V2_NO_INDEX && record->fields[field_idx].type_tag == TAG_ARRAY &&
                current >= union_count && current < union_count + struct_count) {
                ASTNode *node = records[current - union_count];
                TypeInfo *info = node->as.struct_def.field_type_info ? node->as.struct_def.field_type_info[field_idx] : NULL;
                TypeInfo *elem = info ? info->element_type : NULL;
                if (elem && elem->base_type == TYPE_STRUCT) {
                    uint32_t target = ordinary_record_index(records, struct_count, elem->generic_name);
                    if (target != NVM_V2_NO_INDEX) child = union_count + target;
                }
            }
            if (child == NVM_V2_NO_INDEX) continue;
            if (child >= layouts->count || colors[child] == 1) return false;
            if (colors[child] == 2) continue;
            colors[child] = 1; stack[depth++] = child;
        }
    }
    return true;
}
/* I cover loaded declarations by identity, not by source spelling. */
static bool ordinary_declarations(CG *cg, ASTNode *program, ModuleList *modules,
                                  ASTNode **records, ASTNode **enums, ASTNode **unions) {
    bool seen_struct[MAX_STRUCT_DEFS]={0}, seen_enum[MAX_ENUM_DEFS]={0}, seen_union[MAX_UNION_DEFS]={0};
    unsigned sc=cg->struct_count, ec=cg->enum_count, uc=cg->union_count;
    int imported=modules?modules->count:0;
    for(int source=0;source<=imported;source++) {
        ASTNode *tree=source==imported?program:get_cached_module_ast(modules->module_paths[source]);
        if(!tree || tree->type!=AST_PROGRAM)return false;
        for(int i=0;i<tree->as.program.count;i++) {
            ASTNode *node=bytecode_declaration(tree->as.program.items[i]);
            if(node->type==AST_IMPORT && !imported)return false;
            if(node->type==AST_STRUCT_DEF) {
                unsigned ordinal=0;
                while(ordinal<sc && cg->structs[ordinal].declaration!=node)ordinal++;
                if(ordinal==sc)return false;
                seen_struct[ordinal]=true;
            } else if(node->type==AST_ENUM_DEF) {
                unsigned ordinal=0;
                while(ordinal<ec && cg->enums[ordinal].declaration!=node)ordinal++;
                if(ordinal==ec)return false;
                seen_enum[ordinal]=true;
            } else if(node->type==AST_UNION_DEF) {
                unsigned ordinal=0;
                while(ordinal<uc && cg->unions[ordinal].declaration!=node)ordinal++;
                if(ordinal==uc)return false;
                seen_union[ordinal]=true;
            }
        }
    }
    for(unsigned i=0;i<sc;i++) {
        const CgStructDef *registered=&cg->structs[i];
        ASTNode *node=registered->declaration;
        if(!seen_struct[i] || !node || registered->declaration_ambiguous || node->type!=AST_STRUCT_DEF ||
           registered->def_idx!=i || registered->name!=node->as.struct_def.name ||
           node->as.struct_def.is_resource || node->as.struct_def.is_extern ||
           strchr(node->as.struct_def.name,'<'))return false;
        for(unsigned k=0;k<i;k++)
            if(!strcmp(node->as.struct_def.name,records[k]->as.struct_def.name))return false;
        records[i]=node;
    }
    for(unsigned i=0;i<ec;i++) {
        const CgEnumDef *registered=&cg->enums[i];
        ASTNode *node=registered->declaration;
        if(!seen_enum[i] || !node || registered->declaration_ambiguous || node->type!=AST_ENUM_DEF ||
           registered->def_idx!=i || registered->name!=node->as.enum_def.name ||
           node->as.enum_def.is_extern || strchr(node->as.enum_def.name,'<'))return false;
        for(unsigned k=0;k<i;k++)
            if(!strcmp(node->as.enum_def.name,enums[k]->as.enum_def.name))return false;
        enums[i]=node;
    }
    for(unsigned i=0;i<uc;i++) {
        const CgUnionDef *registered=&cg->unions[i];
        ASTNode *node=registered->declaration;
        if(!seen_union[i] || !node || registered->declaration_ambiguous || node->type!=AST_UNION_DEF ||
           registered->def_idx!=i || registered->name!=node->as.union_def.name ||
           node->as.union_def.is_extern || node->as.union_def.generic_param_count ||
           node->as.union_def.variant_count<=0 || (unsigned)node->as.union_def.variant_count>NVM_OWNERSHIP_MAX_VARIANTS ||
           strchr(node->as.union_def.name,'<'))return false;
        for(unsigned k=0;k<i;k++)
            if(!strcmp(node->as.union_def.name,unions[k]->as.union_def.name))return false;
        unions[i]=node;
    }
    return true;
}

/* I recognize exact declaration structure, never an executable map opcode. */
static bool ordinary_map_plain(const TypeInfo *t) {
    return t && !t->service_declaration && !t->service_module && !t->service_ordinal &&
        !t->service_category && !t->element_type && !t->tuple_types && !t->tuple_elements &&
        !t->tuple_type_names && !t->tuple_element_count && !t->opaque_type_name && !t->fn_sig &&
        !t->is_open_row && !t->row_var_name && !t->row_field_names && !t->row_field_types &&
        !t->row_field_type_info && !t->row_field_type_names && !t->row_field_count &&
        !t->type_var_names && !t->type_var_count;
}
static bool ordinary_map_pair(const TypeInfo *t,uint8_t *value_out) {
    if(!ordinary_map_plain(t) || t->base_type!=TYPE_HASHMAP || !t->generic_name ||
       strcmp(t->generic_name,"HashMap") || t->type_param_count!=2 || !t->type_params)return false;
    for(unsigned i=0;i<2;i++) {
        const TypeInfo *leaf=t->type_params[i];
        if(!ordinary_map_plain(leaf) || (i?(leaf->base_type!=TYPE_INT && leaf->base_type!=TYPE_STRING):leaf->base_type!=TYPE_STRING) ||
           leaf->generic_name || leaf->type_params || leaf->type_param_count)return false;
    }
    *value_out=t->type_params[1]->base_type==TYPE_INT?TAG_INT:TAG_STRING;
    return true;
}

static void publish_ordinary_authority(CG *cg,ASTNode *program,ModuleList *modules) {
    NvmModule *module=cg->module;
    if(!cg->struct_count || cg->extern_count || cg->passive ||
       module->layout_size || module->ownership_size)return;
    unsigned sc=cg->struct_count, ec=cg->enum_count, uc=cg->union_count;
    unsigned total_layouts=uc+sc+ec;
    if(total_layouts>256 || uc>NVM_OWNERSHIP_MAX_UNIONS)return;
    ASTNode *records[MAX_STRUCT_DEFS]={0};
    ASTNode *enums[MAX_ENUM_DEFS]={0};
    ASTNode *unions[MAX_UNION_DEFS]={0};
    if(!ordinary_declarations(cg,program,modules,records,enums,unions))return;
    /* I bound new map staging before allocating, without changing old allocations. */
    bool has_map=false,bad_fields=false;uint64_t total_fields=0;
    for(unsigned i=0;i<sc;i++) {
        int fields=records[i]->as.struct_def.field_count;
        if(fields<0 || fields>UINT16_MAX){bad_fields=true;continue;}
        total_fields+=(unsigned)fields;
        for(int j=0;j<fields;j++) {
            TypeInfo *info=records[i]->as.struct_def.field_type_info?records[i]->as.struct_def.field_type_info[j]:NULL;
            if(records[i]->as.struct_def.field_types[j]==TYPE_HASHMAP || (info && info->base_type==TYPE_HASHMAP))has_map=true;
        }
    }
    if(has_map && (bad_fields || uc || ec || total_layouts>256 || total_fields>65536))return;
    size_t size=8+((total_layouts+3u)&~3u)+4;
    for(uint32_t f=0;f<module->function_count;f++) {
        NvmFunctionEntry *fn=&module->functions[f];
        if(fn->upvalue_count || fn->arity>fn->local_count || fn->result_count>1)return;
        size_t part=4+((size_t)fn->local_count+1)*8;
        if(size>UINT32_MAX-part)return;
        size+=part;
    }
    uint8_t *data=calloc(size,1);
    NvmV2Layout *items=calloc(total_layouts,sizeof *items);
    if(!data || !items){free(data);free(items);cg_error(cg,0,"I cannot allocate ordinary declaration facts");return;}
    NvmV2Layouts layouts={items,total_layouts};
    bool supported=true;
    uint32_t arrays=0,maps=0,union_fields=0,total_variants=0;
    uint8_t elements[16]={0},map_value=TAG_VOID;
    bool nominal_elements[MAX_STRUCT_DEFS]={0};
    bool union_referenced[MAX_UNION_DEFS]={0};
    /* 1. Union layouts at 0..uc-1 so struct union fields are strictly prior. */
    for(unsigned u=0;u<uc && supported;u++) {
        ASTNode *node=unions[u];
        int vc=node->as.union_def.variant_count;
        uint32_t ufields=0;
        for(int v=0;v<vc;v++) {
            int fc=node->as.union_def.variant_field_counts?node->as.union_def.variant_field_counts[v]:0;
            if(fc<0 || (uint32_t)fc>UINT16_MAX-ufields || !node->as.union_def.variant_names ||
               !node->as.union_def.variant_names[v]){supported=false;break;}
            for(int prior=0;prior<v;prior++)
                if(!strcmp(node->as.union_def.variant_names[prior],node->as.union_def.variant_names[v])){supported=false;break;}
            if(!supported)break;
            for(int f=0;f<fc;f++) {
                TypeInfo *info=(node->as.union_def.variant_field_type_info && node->as.union_def.variant_field_type_info[v])
                    ?node->as.union_def.variant_field_type_info[v][f]:NULL;
                Type ft=info?info->base_type:node->as.union_def.variant_field_types[v][f];
                uint8_t tag=ordinary_slot_tag(ft);
                if(ft==TYPE_ENUM || tag<TAG_INT || tag>TAG_STRING ||
                   (info && (info->element_type || info->type_param_count || info->service_declaration)) ||
                   !node->as.union_def.variant_field_names || !node->as.union_def.variant_field_names[v] ||
                   !node->as.union_def.variant_field_names[v][f]){supported=false;break;}
            }
            if(!supported)break;
            ufields+=(uint32_t)fc;
        }
        if(!supported)break;
        total_variants+=(uint32_t)vc;
        uint32_t uname=nvm_add_string(module,node->as.union_def.name,(uint32_t)strlen(node->as.union_def.name));
        if(uname==UINT32_MAX){supported=false;break;}
        items[u]=(NvmV2Layout){NVM_V2_LAYOUT_UNION,(uint16_t)ufields,uname,NULL};
        items[u].fields=ufields?calloc(ufields,sizeof *items[u].fields):NULL;
        if(ufields && !items[u].fields){cg_error(cg,0,"I cannot allocate ordinary union fields");supported=false;break;}
        uint32_t offset=0;
        for(int v=0;v<vc && supported;v++) {
            int fc=node->as.union_def.variant_field_counts[v];
            for(int f=0;f<fc;f++) {
                TypeInfo *info=(node->as.union_def.variant_field_type_info && node->as.union_def.variant_field_type_info[v])
                    ?node->as.union_def.variant_field_type_info[v][f]:NULL;
                Type ft=info?info->base_type:node->as.union_def.variant_field_types[v][f];
                const char *fname=node->as.union_def.variant_field_names[v][f];
                uint32_t fidx=nvm_add_string(module,fname,(uint32_t)strlen(fname));
                if(fidx==UINT32_MAX){supported=false;break;}
                items[u].fields[offset++]=(NvmV2LayoutField){ordinary_slot_tag(ft),NVM_V2_NO_INDEX,fidx};
            }
        }
    }
    /* 2. Struct layouts at uc..uc+sc-1. */
    for(unsigned i=0;i<sc && supported;i++) {
        ASTNode *node=records[i];int fields=node->as.struct_def.field_count;
        if(fields<0 || fields>UINT16_MAX){supported=false;break;}
        unsigned li=uc+i;
        items[li]=(NvmV2Layout){NVM_V2_LAYOUT_STRUCT,(uint16_t)fields,NVM_V2_NO_INDEX,NULL};
        items[li].fields=fields?calloc((size_t)fields,sizeof *items[li].fields):NULL;
        if(fields && !items[li].fields){cg_error(cg,0,"I cannot allocate ordinary record fields");supported=false;break;}
        for(int j=0;j<fields;j++) {
            TypeInfo *info=node->as.struct_def.field_type_info?node->as.struct_def.field_type_info[j]:NULL;
            if(node->as.struct_def.field_types[j]==TYPE_HASHMAP && (!info || info->base_type!=TYPE_HASHMAP)){supported=false;break;}
            if(info && info->base_type!=TYPE_HASHMAP && (info->type_param_count || (info->element_type && info->base_type!=TYPE_ARRAY))){supported=false;break;}
            Type declared=info?info->base_type:node->as.struct_def.field_types[j];
            uint8_t tag=declared==TYPE_ENUM?TAG_ENUM:ordinary_slot_tag(declared);
            uint32_t child=NVM_V2_NO_INDEX;
            if(tag==TAG_HASHMAP) {
                uint8_t value=TAG_VOID;
                if(node->as.struct_def.field_types[j]!=TYPE_HASHMAP || !ordinary_map_pair(info,&value) ||
                   (map_value!=TAG_VOID && map_value!=value)) {supported=false;break;}
                map_value=value;maps++;
            }
            if(tag==TAG_ARRAY) {
                TypeInfo *element=info?info->element_type:NULL;
                uint8_t elem=element?(element->base_type==TYPE_ENUM?TAG_ENUM:ordinary_slot_tag(element->base_type)):TAG_COUNT;
                if(!element || element->type_param_count || element->service_declaration ||
                   (element->generic_name && elem!=TAG_STRUCT) ||
                   (node->as.struct_def.field_element_types && node->as.struct_def.field_element_types[j]!=element->base_type)) {supported=false;break;}
                if(elem==TAG_STRUCT) {
                    uint32_t record=ordinary_record_index(records,sc,element->generic_name);
                    if(record==NVM_V2_NO_INDEX || element->element_type){supported=false;break;}
                    nominal_elements[record]=true;arrays++;
                    items[li].fields[j]=(NvmV2LayoutField){tag,child,NVM_V2_NO_INDEX};
                    continue;
                }
                if(elem==TAG_ARRAY) {
                    TypeInfo *inner=element->element_type;
                    bool depth_three=inner && inner->base_type==TYPE_ARRAY;
                    if(depth_three) {
                        if(inner->type_param_count || inner->service_declaration || inner->generic_name){supported=false;break;}
                        inner=inner->element_type;
                    }
                    if(!inner || inner->base_type==TYPE_ENUM ||
                       (ordinary_slot_tag(inner->base_type)<TAG_INT || ordinary_slot_tag(inner->base_type)>TAG_STRING) || inner->element_type || inner->type_param_count ||
                       inner->service_declaration || inner->generic_name){supported=false;break;}
                    uint8_t leaf=ordinary_slot_tag(inner->base_type);
                    elements[leaf-1]=1;
                    elem=leaf==TAG_INT?7:leaf==TAG_STRING?8:(uint8_t)(7+leaf);
                    if(depth_three){elements[elem-1]=1;elem=(uint8_t)(11+leaf);}
                } else if(elem<TAG_INT || elem>TAG_STRING || element->element_type){supported=false;break;}
                elements[elem-1]=1;arrays++;
            }
            if(tag==TAG_STRUCT) {
                const char *name=node->as.struct_def.field_type_names?node->as.struct_def.field_type_names[j]:NULL;
                uint32_t record=ordinary_record_index(records,sc,name);
                if(record!=NVM_V2_NO_INDEX) {
                    child=uc+record;
                } else {
                    uint32_t eord=ordinary_enum_index(enums,ec,name);
                    uint32_t uord=ordinary_union_index(unions,uc,name);
                    if(eord!=NVM_V2_NO_INDEX && uord==NVM_V2_NO_INDEX) {
                        tag=TAG_ENUM;child=uc+sc+eord;
                    } else if(uord!=NVM_V2_NO_INDEX && eord==NVM_V2_NO_INDEX) {
                        tag=TAG_UNION;child=uord;union_referenced[uord]=true;union_fields++;
                    } else {supported=false;break;}
                }
            } else if(tag==TAG_ENUM) {
                const char *name=node->as.struct_def.field_type_names?node->as.struct_def.field_type_names[j]:NULL;
                uint32_t ordinal=ordinary_enum_index(enums,ec,name);
                if(ordinal==NVM_V2_NO_INDEX){supported=false;break;}
                child=uc+sc+ordinal;
            } else if(tag==TAG_UNION) {
                const char *name=node->as.struct_def.field_type_names?node->as.struct_def.field_type_names[j]:NULL;
                uint32_t ordinal=ordinary_union_index(unions,uc,name);
                if(ordinal==NVM_V2_NO_INDEX){supported=false;break;}
                child=ordinal;union_referenced[ordinal]=true;union_fields++;
            }
            if(tag==TAG_COUNT){supported=false;break;}
            items[li].fields[j]=(NvmV2LayoutField){tag,child,NVM_V2_NO_INDEX};
        }
    }
    /* 3. Enum layouts at uc+sc..total_layouts-1. */
    for(unsigned e=0;e<ec && supported;e++)
        items[uc+sc+e]=(NvmV2Layout){NVM_V2_LAYOUT_ENUM,0,NVM_V2_NO_INDEX,NULL};
    if (supported && uc && !union_fields && !arrays) supported=false;
    if (supported && !ordinary_graph(&layouts,records,sc,uc)) supported=false;
    ordinary_word(data,1,4);ordinary_word(data+4,total_layouts,4);
    for(unsigned u=0;u<uc;u++)data[8+u]=union_referenced[u]?NVM_LAYOUT_COMPLETE:0;
    memset(data+8+uc,NVM_LAYOUT_COMPLETE,sc+ec);
    size_t at=8+((total_layouts+3u)&~3u);ordinary_word(data+at,module->function_count,4);at+=4;
    for(uint32_t f=0;f<module->function_count && supported;f++) {
        NvmFunctionEntry *fn=&module->functions[f];
        ordinary_word(data+at,fn->local_count,2);ordinary_word(data+at+2,fn->arity,2);at+=4;
        data[at]=fn->result_count?fn->result_tag:TAG_VOID;
        ordinary_word(data+at+4,NVM_V2_NO_INDEX,4);at+=8;
        for(uint16_t local=0;local<fn->local_count;local++) {
            uint8_t tag=TAG_COUNT;bool conflict=false;
            for(CgAuthoritySlot *fact=*cg->authority_slots;fact;fact=fact->next) {
                if(fact->function!=f || fact->slot!=local)continue;
                if(tag!=TAG_COUNT && tag!=fact->tag)conflict=true;
                if(fact->tag==TAG_COUNT)conflict=true;
                tag=fact->tag;
            }
            if(local<fn->arity) {
                if(!module->function_param_types || !module->function_param_types[f] ||
                   module->function_param_types[f][local]!=tag)conflict=true;
            }
            if(conflict || tag==TAG_COUNT || (tag==TAG_ARRAY && !arrays) ||
               (tag==TAG_HASHMAP && !maps) || (tag==TAG_UNION && !uc)){supported=false;break;}
            data[at]=tag;ordinary_word(data+at+4,NVM_V2_NO_INDEX,4);at+=8;
        }
    }
    if(supported && (uc || arrays || maps)) {
        uint32_t types=0,index[16]={0};
        for(unsigned i=0;i<16;i++)if(elements[i])index[i]=types++;
        uint32_t record_index[MAX_STRUCT_DEFS]={0};
        for(unsigned i=0;i<sc;i++)if(nominal_elements[i])record_index[i]=types++;
        size_t union_payload=uc?(4u+(size_t)uc*8u+(size_t)total_variants*8u):0u;
        size_t extra=12u+(uc?8u+union_payload:0u)+
            (arrays?16u+(size_t)types*8u+(size_t)arrays*12u:0u)+
            (maps?(map_value==TAG_INT?44u:36u)+(size_t)maps*12u:0u);
        if(extra>UINT32_MAX-size){supported=false;}
        else {
            uint8_t *grown=realloc(data,size+extra);
            if(!grown){cg_error(cg,0,"I cannot allocate flat-array declaration facts");supported=false;}
            else {
                data=grown;memset(data+size,0,extra);ordinary_word(data,3,4);at=size;
                ordinary_word(data+at,4,4);at+=8; /* Empty bounded path table. */
                ordinary_word(data+at,(uc?1u:0u)+(arrays?1u:0u)+(maps?1u:0u),4);at+=4;
                if(uc) {
                    ordinary_word(data+at,1,2);ordinary_word(data+at+2,1,2);
                    ordinary_word(data+at+4,(uint32_t)union_payload,4);at+=8;
                    ordinary_word(data+at,uc,4);at+=4;
                    for(unsigned u=0;u<uc && supported;u++) {
                        ASTNode *node=unions[u];
                        uint16_t vc=(uint16_t)node->as.union_def.variant_count;
                        ordinary_word(data+at,u,4);ordinary_word(data+at+4,vc,2);at+=8;
                        uint16_t offset=0;
                        for(uint16_t v=0;v<vc;v++) {
                            const char *vname=node->as.union_def.variant_names[v];
                            uint32_t vidx=nvm_add_string(module,vname,(uint32_t)strlen(vname));
                            if(vidx==UINT32_MAX){supported=false;break;}
                            uint16_t fc=(uint16_t)node->as.union_def.variant_field_counts[v];
                            ordinary_word(data+at,vidx,4);ordinary_word(data+at+4,offset,2);
                            ordinary_word(data+at+6,fc,2);at+=8;
                            offset=(uint16_t)(offset+fc);
                        }
                    }
                }
                if(supported && arrays) {
                ordinary_word(data+at,2,2);ordinary_word(data+at+2,1,2);
                ordinary_word(data+at+4,(uint32_t)(8u+types*8u+arrays*12u),4);at+=8;
                ordinary_word(data+at,types,4);at+=4;
                for(unsigned i=0;i<16;i++)if(elements[i]) {
                    data[at]=(uint8_t)(i>=6?TAG_ARRAY:i+1);
                    uint32_t reference=i==6?index[TAG_INT-1]:i==7?index[TAG_STRING-1]:
                        i>=11?index[i==11?6:i==15?7:i-4]:
                        i>=8?index[i-7]:NVM_V2_NO_INDEX;
                    ordinary_word(data+at+4,reference,4);at+=8;
                }
                for(unsigned i=0;i<sc;i++)if(nominal_elements[i]) {
                    data[at]=TAG_STRUCT;
                    ordinary_word(data+at+4,uc+i,4);at+=8;
                }
                ordinary_word(data+at,arrays,4);at+=4;
                for(unsigned i=0;i<sc;i++)for(unsigned j=0;j<items[uc+i].field_count;j++)
                    if(items[uc+i].fields[j].type_tag==TAG_ARRAY) {
                        TypeInfo *element=records[i]->as.struct_def.field_type_info[j]->element_type;
                        uint8_t elem=ordinary_slot_tag(element->base_type);
                        if(elem==TAG_ARRAY) {
                            TypeInfo *inner=records[i]->as.struct_def.field_type_info[j]->element_type->element_type;
                            if(inner->base_type==TYPE_ARRAY)elem=(uint8_t)(11+ordinary_slot_tag(inner->element_type->base_type));
                            else {uint8_t leaf=ordinary_slot_tag(inner->base_type);
                                if(leaf==TAG_STRING)elem=8;else if(leaf!=TAG_INT)elem=(uint8_t)(7+leaf);}
                        }
                        uint32_t type=element->base_type==TYPE_STRUCT
                            ?record_index[ordinary_record_index(records,sc,element->generic_name)]
                            :index[elem-1];
                        ordinary_word(data+at,uc+i,4);ordinary_word(data+at+4,j,2);
                        ordinary_word(data+at+8,type,4);at+=12;
                    }
                }
                if(supported && maps) {
                    ordinary_word(data+at,5,2);ordinary_word(data+at+2,1,2);
                    ordinary_word(data+at+4,(map_value==TAG_INT?36u:28u)+maps*12u,4);at+=8;
                    ordinary_word(data+at,map_value==TAG_INT?2u:1u,4);at+=4;
                    if(map_value==TAG_INT){data[at]=TAG_INT;ordinary_word(data+at+4,NVM_V2_NO_INDEX,4);at+=8;}
                    data[at]=TAG_STRING;ordinary_word(data+at+4,NVM_V2_NO_INDEX,4);at+=8;
                    ordinary_word(data+at,1,4);at+=4;
                    ordinary_word(data+at,map_value==TAG_INT?1u:0u,4);at+=8; /* Key STRING; value always row0. */
                    ordinary_word(data+at,maps,4);at+=4;
                    for(unsigned i=0;i<sc;i++)for(unsigned j=0;j<items[uc+i].field_count;j++)
                        if(items[uc+i].fields[j].type_tag==TAG_HASHMAP) {
                            ordinary_word(data+at,uc+i,4);ordinary_word(data+at+4,j,2);at+=12;
                        }
                }
                size+=extra;
                if(supported && at!=size){cg_error(cg,0,"I cannot size ordinary declaration facts");supported=false;}
            }
        }
    }
    if(supported) {
        /* My shallow staged view owns only the two new optional buffers. */
        NvmModule staged=*module;staged.layout_data=NULL;staged.layout_size=0;
        staged.ownership_data=data;staged.ownership_size=(uint32_t)size;
        NvmV2Result result=NVM_V2_OK;bool needs=false;
        if(arrays || maps || union_fields) {
            /* My legacy retained decoder excludes mixed forward array DAGs.
             * These private bytes acquire authority only after the selected proof. */
            size_t layout_bytes=nvm_v2_layouts_encoded_size(&layouts);
            if(layout_bytes>UINT32_MAX)result=NVM_V2_ERR_INDEX_RANGE;
            else {
                staged.layout_data=malloc(layout_bytes);
                if(!staged.layout_data)result=NVM_V2_ERR_TRUNCATED;
                else {
                    staged.layout_size=(uint32_t)layout_bytes;
                    result=nvm_v2_layouts_encode(&layouts,staged.layout_data,layout_bytes);
                }
            }
        } else result=nvm_retain_layouts(&staged,&layouts);
        bool eligible=false,omitted=false;
        if(result==NVM_V2_OK && maps) {
            NvmArrayEligibilityResult admission=nvm_record_map_publication(&staged);
            omitted=admission.status==NVM_ARRAY_UNRESOLVED || admission.status==NVM_ARRAY_LIMIT;
            if(admission.status==NVM_ARRAY_ELIGIBLE)eligible=nvm_verify(&staged).ok;
        } else if(result==NVM_V2_OK && (arrays || union_fields)) {
            NvmRecordArrayExecutionPlan *plan=NULL;
            NvmArrayEligibilityResult admission=nvm_record_array_admit(&staged,&plan);
            nvm_record_array_execution_free(plan);
            omitted=admission.status==NVM_ARRAY_UNRESOLVED || admission.status==NVM_ARRAY_LIMIT;
            if(admission.status==NVM_ARRAY_ELIGIBLE)eligible=nvm_verify(&staged).ok;
        } else if(result==NVM_V2_OK) {
            result=nvm_ownership_contracts_validate(&staged,&needs);
            eligible=result==NVM_V2_OK && !needs;
        }
        if(eligible) {
            module->layout_data=staged.layout_data;module->layout_size=staged.layout_size;
            module->ownership_data=data;module->ownership_size=(uint32_t)size;data=NULL;
        } else {free(staged.layout_data);if(!omitted)cg_error(cg,0,"I cannot validate ordinary declaration publication");}
    }
    free(data);nvm_v2_layouts_free(&layouts);
}
