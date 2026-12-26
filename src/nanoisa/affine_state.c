#include "affine_state.h"
#include "isa.h"
#include <stdlib.h>
#include <string.h>
#include <limits.h>

typedef struct { uint8_t tag, mode; uint32_t layout; } Slot;
typedef struct {
    uint32_t users;
    NvmV2Layouts layouts;
    uint8_t *flags;
    Slot result, *locals;
    NvmOwnershipEffectTypes *arrays;
    uint16_t count, params;
    const NvmModule *module;
    uint32_t function;
} Facts;
typedef struct {
    bool live;
    uint32_t region, parent;
    NvmReferencePlace place;
} Reference;
typedef struct { uint64_t invocation; uint16_t local; uint32_t layout; } CallerOrigin;
struct NvmAffineState {
    Facts *facts;
    bool *live;
    uint16_t *variants;
    Reference *refs;
    uint32_t ref_count, region;
    bool caller_bound;
    bool handler;
    uint16_t handler_first;
    uint32_t handler_key;
    NvmAffineType resume_type;
    uint64_t invocation;
    uint16_t origin_count;
    CallerOrigin origins[NVM_AFFINE_MAX_PARAMETERS];
};
static bool scalar(uint8_t tag) {
    return tag == TAG_INT || tag == TAG_U8 || tag == TAG_FLOAT || tag == TAG_BOOL;
}
static bool array_leaf(const Facts *f,Slot slot,Slot *leaf) {
    for (uint32_t depth=0;depth<=NVM_OWNERSHIP_MAX_EFFECT_TYPES;depth++) {
        if (slot.tag!=TAG_ARRAY) { *leaf=slot;return true; }
        if (slot.mode || !f->arrays || slot.layout>=f->arrays->count) return false;
        NvmOwnershipEffectValue value=f->arrays->items[slot.layout];
        slot=(Slot){value.tag,0,value.layout};
    }
    return false;
}
static bool resource(const Facts *f, Slot slot) {
    if (!array_leaf(f,slot,&slot)) return false;
    return (slot.tag==TAG_STRUCT || slot.tag==TAG_UNION) &&
           slot.layout<f->layouts.count &&
           (f->flags[slot.layout] & NVM_LAYOUT_RESOURCE);
}
static bool union_ordinal(const Facts *f,uint32_t layout,uint32_t *ordinal) {
    if (!f || !ordinal || layout>=f->layouts.count ||
        f->layouts.items[layout].kind!=NVM_V2_LAYOUT_UNION) return false;
    uint32_t found=0;
    for (uint32_t i=0;i<layout;i++)
        if (f->layouts.items[i].kind==NVM_V2_LAYOUT_UNION) found++;
    *ordinal=found;return true;
}
static bool union_value(const Facts *f, Slot slot) {
    uint32_t ordinal;NvmUnionVariantFact fact;
    return slot.tag==TAG_UNION && slot.mode==0 &&
           union_ordinal(f,slot.layout,&ordinal) &&
           nvm_ownership_union_variant(f->module,ordinal,0,&fact)==NVM_V2_OK &&
           fact.layout==slot.layout;
}
static bool supported(const Facts *f,Slot slot) {
    return (slot.tag==TAG_ARRAY && !slot.mode && f->arrays && slot.layout<f->arrays->count) ||
           scalar(slot.tag) ||
           (slot.tag == TAG_STRING && slot.layout == NVM_V2_NO_INDEX) ||
           (slot.tag == TAG_STRUCT && slot.layout != NVM_V2_NO_INDEX) ||
           union_value(f,slot);
}
static bool same(const Facts *f,Slot a, Slot b) {
    if (a.mode!=b.mode) return false;
    for (uint32_t depth=0;depth<=NVM_OWNERSHIP_MAX_EFFECT_TYPES;depth++) {
        if (a.tag!=b.tag) return false;
        if (a.tag!=TAG_ARRAY) return a.layout==b.layout;
        if (!f->arrays || a.layout>=f->arrays->count || b.layout>=f->arrays->count) return false;
        NvmOwnershipEffectValue x=f->arrays->items[a.layout],y=f->arrays->items[b.layout];
        a=(Slot){x.tag,0,x.layout};b=(Slot){y.tag,0,y.layout};
    }
    return false;
}
static bool slot_read(NvmV2Cursor *c, Slot *s) {
    uint16_t reserved;
    return nvm_v2_u8(c,&s->tag)==NVM_V2_OK && nvm_v2_u8(c,&s->mode)==NVM_V2_OK &&
           nvm_v2_u16(c,&reserved)==NVM_V2_OK && nvm_v2_u32(c,&s->layout)==NVM_V2_OK;
}
static void facts_free(Facts *f) {
    if (!f || --f->users) return;
    nvm_v2_layouts_free(&f->layouts); free(f->flags); free(f->locals); free(f->arrays); free(f);
}
bool nvm_affine_has_complete_unions(const NvmAffineState *s) {
    if (!s) return false;
    for (uint32_t i=0;i<s->facts->layouts.count;i++)
        if (s->facts->layouts.items[i].kind==NVM_V2_LAYOUT_UNION &&
            (s->facts->flags[i]&NVM_LAYOUT_COMPLETE)) return true;
    return false;
}
void nvm_affine_state_free(NvmAffineState *s) {
    if (!s) return;
    if (s->refs) for (uint32_t i=0;i<s->ref_count;i++) free((void*)s->refs[i].place.fields);
    free(s->refs); free(s->variants); free(s->live); facts_free(s->facts); free(s);
}
NvmAffineState *nvm_affine_state_create(const NvmModule *m, uint32_t function,
                                       uint32_t references) {
    bool needs;
    /* Local facts do not grant global storage authority. The bytecode analysis
     * separately checks global flow, and the verifier gates execution. */
    if (!m || !m->ownership_size || function >= m->function_count ||
        nvm_ownership_contracts_validate(m,&needs)!=NVM_V2_OK) return NULL;
    NvmAffineState *s=calloc(1,sizeof(*s));
    if (!s) return NULL;
    s->facts=calloc(1,sizeof(*s->facts));
    if (!s->facts) { free(s); return NULL; }
    Facts *f=s->facts; f->users=1; f->module=m; f->function=function;
    s->invocation=1;
    NvmOwnershipEffectTypes arrays;
    NvmV2Result array_status=nvm_ownership_effect_types(m,&arrays);
    if (array_status!=NVM_V2_OK && array_status!=NVM_V2_ERR_INDEX_RANGE) goto fail;
    if (array_status==NVM_V2_OK && arrays.count) {
        f->arrays=malloc(sizeof(*f->arrays));if (!f->arrays) goto fail;
        *f->arrays=arrays;
    }
    if (nvm_v2_layouts_decode(m->layout_data,m->layout_size,&f->layouts)!=NVM_V2_OK) goto fail;
    NvmV2Cursor c; nvm_v2_cursor_init(&c,m->ownership_data,m->ownership_size);
    uint32_t ignored, count; const uint8_t *flags;
    if (nvm_v2_u32(&c,&ignored)!=NVM_V2_OK || nvm_v2_u32(&c,&count)!=NVM_V2_OK ||
        nvm_v2_take(&c,count,&flags)!=NVM_V2_OK) goto fail;
    f->flags=malloc(count ? count : 1);
    if (!f->flags) goto fail;
    memcpy(f->flags,flags,count);
    if (nvm_v2_align4(&c)!=NVM_V2_OK || nvm_v2_u32(&c,&ignored)!=NVM_V2_OK) goto fail;
    uint16_t params=0;
    for (uint32_t i=0;i<=function;i++) {
        uint16_t locals; Slot result;
        if (nvm_v2_u16(&c,&locals)!=NVM_V2_OK || nvm_v2_u16(&c,&params)!=NVM_V2_OK ||
            !slot_read(&c,&result)) goto fail;
        if (i==function) {
            if (result.tag != TAG_VOID && !supported(f,result)) goto fail;
            f->count=locals; f->params=params; f->result=result;
            f->locals=calloc(locals ? locals : 1,sizeof(*f->locals));
            if (!f->locals) goto fail;
        }
        for (uint16_t j=0;j<locals;j++) {
            Slot slot; if (!slot_read(&c,&slot)) goto fail;
            if (i==function) {
                /* I require an exact supported declaration for each local. */
                if (!supported(f,slot)) goto fail;
                f->locals[j]=slot;
            }
        }
    }
    s->ref_count=references;
    s->live=calloc(f->count ? f->count : 1,sizeof(*s->live));
    s->variants=malloc((f->count ? f->count : 1)*sizeof(*s->variants));
    s->refs=calloc(references ? references : 1,sizeof(*s->refs));
    if (!s->live || !s->variants || !s->refs) goto fail;
    for (uint16_t i=0;i<f->count;i++) s->variants[i]=NVM_AFFINE_UNKNOWN_VARIANT;
    for (uint16_t i=0;i<params;i++) {
        Slot slot=f->locals[i]; s->live[i]=true;
        if (slot.mode) {
            if (i>=references) goto fail;
            s->refs[i]=(Reference){true,0,UINT32_MAX,
                {1,i,slot.layout,NULL,0,slot.layout,(NvmReferenceMode)slot.mode}};
        }
    }
    return s;
fail:
    nvm_affine_state_free(s); return NULL;
}
NvmAffineState *nvm_affine_state_clone(const NvmAffineState *s) {
    if (!s || s->facts->users==UINT32_MAX) return NULL;
    NvmAffineState *out=calloc(1,sizeof(*out));
    if (!out) return NULL;
    out->facts=s->facts; out->facts->users++;
    out->ref_count=s->ref_count; out->region=s->region;
    out->caller_bound=s->caller_bound; out->invocation=s->invocation;
    out->handler=s->handler;out->handler_first=s->handler_first;
    out->handler_key=s->handler_key;out->resume_type=s->resume_type;
    out->origin_count=s->origin_count;
    memcpy(out->origins,s->origins,sizeof(out->origins));
    out->live=malloc((s->facts->count ? s->facts->count : 1)*sizeof(*s->live));
    out->variants=malloc((s->facts->count ? s->facts->count : 1)*sizeof(*s->variants));
    out->refs=calloc(s->ref_count ? s->ref_count : 1,sizeof(*s->refs));
    if (!out->live || !out->variants || !out->refs) goto fail;
    memcpy(out->live,s->live,s->facts->count*sizeof(*s->live));
    memcpy(out->variants,s->variants,s->facts->count*sizeof(*s->variants));
    for (uint32_t i=0;i<s->ref_count;i++) {
        out->refs[i]=s->refs[i]; out->refs[i].place.fields=NULL;
        uint16_t count=s->refs[i].place.field_count;
        if (count) {
            uint16_t *path=malloc(count*sizeof(*path)); if (!path) goto fail;
            memcpy(path,s->refs[i].place.fields,count*sizeof(*path));
            out->refs[i].place.fields=path;
        }
    }
    return out;
fail:
    nvm_affine_state_free(out); return NULL;
}
NvmAffineState *nvm_affine_handler_enter(const NvmAffineState *s,
                                         uint32_t key_idx,uint16_t first) {
    if (!s || s->region || s->caller_bound || first>s->facts->count ||
        (s->handler && first<s->handler_first)) return NULL;
    for (uint32_t i=0;i<s->ref_count;i++) if (s->refs[i].live) return NULL;
    NvmOwnershipEffect effect;
    if (nvm_ownership_effect(s->facts->module,key_idx,&effect)!=NVM_V2_OK ||
        effect.parameter_count>s->facts->count-first) return NULL;
    for (uint16_t p=0;p<effect.parameter_count;p++) {
        NvmOwnershipEffectValue value=effect.parameters[p];
        if (!same(s->facts,s->facts->locals[first+p],(Slot){value.tag,0,value.layout})) return NULL;
    }
    NvmAffineState *arm=nvm_affine_state_clone(s);
    if (!arm) return NULL;
    arm->handler=true;arm->handler_first=first;arm->handler_key=effect.key_idx;
    arm->resume_type=(NvmAffineType){effect.result.tag,effect.result.layout};
    for (uint16_t i=0;i<arm->facts->count;i++) {
        Slot slot=arm->facts->locals[i];
        if (i>=first || slot.mode || resource(arm->facts,slot)) {
            arm->live[i]=false;arm->variants[i]=NVM_AFFINE_UNKNOWN_VARIANT;
        }
    }
    for (uint16_t p=0;p<effect.parameter_count;p++) arm->live[first+p]=true;
    return arm;
}

bool nvm_affine_can_suspend(const NvmAffineState *s) {
    if (!s || s->region) return false;
    for (uint32_t i=0;i<s->ref_count;i++) if (s->refs[i].live) return false;
    for (uint16_t i=0;i<s->facts->count;i++)
        if (s->live[i] && resource(s->facts,s->facts->locals[i])) return false;
    return true;
}

bool nvm_affine_can_resume(const NvmAffineState *s,NvmAffineType result) {
    return s && s->handler && same(s->facts,(Slot){s->resume_type.tag,0,s->resume_type.layout},(Slot){result.tag,0,result.layout}) && nvm_affine_can_suspend(s);
}

static bool state_equal(const NvmAffineState *a, const NvmAffineState *b, bool meet_scalars) {
    if (!a || !b || a->facts!=b->facts || a->region!=b->region ||
        a->ref_count!=b->ref_count || a->caller_bound!=b->caller_bound ||
        a->invocation!=b->invocation || a->origin_count!=b->origin_count ||
        a->handler!=b->handler || a->handler_first!=b->handler_first ||
        a->handler_key!=b->handler_key || a->resume_type.tag!=b->resume_type.tag ||
        a->resume_type.layout!=b->resume_type.layout) return false;
    for (uint16_t i=0;i<a->facts->count;i++) {
        Slot slot=a->facts->locals[i];
        if (meet_scalars && !slot.mode &&
            (scalar(slot.tag) || slot.tag==TAG_STRING ||
             ((slot.tag==TAG_UNION || slot.tag==TAG_STRUCT || slot.tag==TAG_ARRAY) && !resource(a->facts,slot)))) continue;
        if (a->live[i]!=b->live[i]) return false;
        if (!meet_scalars && slot.tag==TAG_UNION && a->live[i] &&
            a->variants[i]!=b->variants[i]) return false;
    }
    for (uint16_t i=0;i<a->origin_count;i++)
        if(a->origins[i].invocation!=b->origins[i].invocation ||
           a->origins[i].local!=b->origins[i].local ||
           a->origins[i].layout!=b->origins[i].layout) return false;
    for (uint32_t i=0;i<a->ref_count;i++) {
        const Reference *x=&a->refs[i],*y=&b->refs[i];
        if (x->live!=y->live) return false;
        if (!x->live) continue;
        const NvmReferencePlace *p=&x->place,*q=&y->place;
        if (x->region!=y->region || x->parent!=y->parent || p->invocation!=q->invocation ||
            p->local!=q->local || p->root_layout!=q->root_layout || p->field_count!=q->field_count ||
            p->referent_layout!=q->referent_layout || p->mode!=q->mode ||
            (p->field_count && memcmp(p->fields,q->fields,p->field_count*sizeof(*p->fields)))) return false;
    }
    return true;
}
bool nvm_affine_state_equal(const NvmAffineState *a, const NvmAffineState *b) {
    return state_equal(a,b,false);
}
bool nvm_affine_state_meet_initialization(NvmAffineState *destination,
                                          const NvmAffineState *incoming,bool *changed) {
    if (!changed) return false;
    *changed=false;
    /* I validate every authoritative fact before changing any scalar proof. */
    if (!state_equal(destination,incoming,true)) return false;
    for (uint16_t i=0;i<destination->facts->count;i++) {
        Slot slot=destination->facts->locals[i];
        if (!slot.mode && (scalar(slot.tag) || slot.tag==TAG_STRING ||
            ((slot.tag==TAG_UNION || slot.tag==TAG_STRUCT || slot.tag==TAG_ARRAY) && !resource(destination->facts,slot))) && destination->live[i] && !incoming->live[i]) {
            destination->live[i]=false;
            if (slot.tag==TAG_UNION) destination->variants[i]=NVM_AFFINE_UNKNOWN_VARIANT;
            *changed=true;
        }
        if (!slot.mode && slot.tag==TAG_UNION && destination->live[i] && incoming->live[i] &&
            destination->variants[i]!=incoming->variants[i] &&
            destination->variants[i]!=NVM_AFFINE_UNKNOWN_VARIANT) {
            destination->variants[i]=NVM_AFFINE_UNKNOWN_VARIANT;*changed=true;
        }
    }
    return true;
}
static bool value_local(const NvmAffineState *s, uint16_t local) {
    return s && local<s->facts->count && !s->facts->locals[local].mode &&
        !(s->handler && local<s->handler_first && resource(s->facts,s->facts->locals[local]));
}
static bool resolve(const NvmAffineState *s,uint16_t local,const uint16_t *path,
                    uint16_t count,Slot *out) {
    if (!s || local>=s->facts->count || (count && !path)) return false;
    Slot slot=s->facts->locals[local];
    for (uint16_t i=0;i<count;i++) {
        if (slot.tag!=TAG_STRUCT || slot.layout>=s->facts->layouts.count) return false;
        const NvmV2Layout *layout=&s->facts->layouts.items[slot.layout];
        if (layout->kind!=NVM_V2_LAYOUT_STRUCT || path[i]>=layout->field_count) return false;
        NvmV2LayoutField field=layout->fields[path[i]];
        slot=(Slot){field.type_tag,0,field.nested_idx};
    }
    *out=slot; return scalar(slot.tag) ||
        (slot.tag==TAG_STRING && slot.layout==NVM_V2_NO_INDEX) ||
        slot.layout!=NVM_V2_NO_INDEX;
}
bool nvm_affine_owner_access(const NvmAffineState *s,uint16_t local,
                              const uint16_t *path,uint16_t count,bool write) {
    Slot slot;
    if (!value_local(s,local) || !s->live[local] || !resolve(s,local,path,count,&slot)) return false;
    NvmReferencePlace place={s->invocation,local,s->facts->locals[local].layout,path,count,
                              slot.layout,NVM_REFERENCE_SHARED};
    for (uint32_t i=0;i<s->ref_count;i++) if (s->refs[i].live &&
        nvm_reference_owner_access_conflicts(&s->refs[i].place,&place,write)) return false;
    return true;
}
static bool destination(const NvmAffineState *s,uint16_t local) {
    if (!value_local(s,local)) return false;
    if (!s->live[local]) return true;
    if (s->facts->locals[local].tag==TAG_UNION)
        return !resource(s->facts,s->facts->locals[local]);
    return !resource(s->facts,s->facts->locals[local]) &&
           nvm_affine_owner_access(s,local,NULL,0,true);
}
bool nvm_affine_scalar_define(NvmAffineState *s,uint16_t local) {
    if (!destination(s,local) || !scalar(s->facts->locals[local].tag)) return false;
    s->live[local]=true; return true;
}
bool nvm_affine_string_define(NvmAffineState *s,uint16_t local) {
    if (!destination(s,local) || s->facts->locals[local].tag!=TAG_STRING ||
        s->facts->locals[local].layout!=NVM_V2_NO_INDEX) return false;
    s->live[local]=true;return true;
}
bool nvm_affine_union_define(NvmAffineState *s,uint16_t local,uint32_t layout,
                              uint16_t variant) {
    uint32_t ordinal;NvmUnionVariantFact fact;
    if (!destination(s,local) || s->facts->locals[local].layout!=layout ||
        !union_value(s->facts,s->facts->locals[local]) ||
        resource(s->facts,s->facts->locals[local]) ||
        !union_ordinal(s->facts,layout,&ordinal)) return false;
    if (variant!=NVM_AFFINE_UNKNOWN_VARIANT &&
        (nvm_ownership_union_variant(s->facts->module,ordinal,variant,&fact)!=NVM_V2_OK ||
         fact.layout!=layout)) return false;
    s->live[local]=true;s->variants[local]=variant;return true;
}
bool nvm_affine_union_refine(NvmAffineState *s,uint16_t local,uint16_t variant) {
    uint32_t ordinal;NvmUnionVariantFact fact;
    if (!value_local(s,local) || !s->live[local] ||
        !union_value(s->facts,s->facts->locals[local]) ||
        (s->variants[local]!=NVM_AFFINE_UNKNOWN_VARIANT &&
         s->variants[local]!=variant) ||
        !union_ordinal(s->facts,s->facts->locals[local].layout,&ordinal) ||
        nvm_ownership_union_variant(s->facts->module,ordinal,variant,&fact)!=NVM_V2_OK)
        return false;
    s->variants[local]=variant;return true;
}
bool nvm_affine_union_variant(const NvmAffineState *s,uint16_t local,
                               uint16_t *variant) {
    if (!variant || !value_local(s,local) || !s->live[local] ||
        !union_value(s->facts,s->facts->locals[local]) ||
        s->variants[local]==NVM_AFFINE_UNKNOWN_VARIANT) return false;
    *variant=s->variants[local];return true;
}
bool nvm_affine_move(NvmAffineState *s,uint16_t from,uint16_t to) {
    if (from==to || !destination(s,to) || !nvm_affine_owner_access(s,from,NULL,0,true) ||
        !same(s->facts,s->facts->locals[from],s->facts->locals[to])) return false;
    s->live[from]=false; s->live[to]=true;
    if (s->facts->locals[from].tag==TAG_UNION) {
        s->variants[to]=s->variants[from];
        s->variants[from]=NVM_AFFINE_UNKNOWN_VARIANT;
    }
    return true;
}
static bool fields_check(const NvmAffineState *s,uint16_t root,const uint16_t *fields,
                          uint16_t count,bool unpack) {
    if (!value_local(s,root) || (count && !fields)) return false;
    Slot slot=s->facts->locals[root];
    if (slot.tag!=TAG_STRUCT || slot.layout>=s->facts->layouts.count) return false;
    const NvmV2Layout *layout=&s->facts->layouts.items[slot.layout];
    if (layout->kind!=NVM_V2_LAYOUT_STRUCT || count!=layout->field_count) return false;
    if (unpack ? !nvm_affine_owner_access(s,root,NULL,0,true) : !destination(s,root)) return false;
    for (uint16_t i=0;i<count;i++) {
        uint16_t local=fields[i]; NvmV2LayoutField field=layout->fields[i];
        if (local==root || !value_local(s,local) ||
            !same(s->facts,s->facts->locals[local],(Slot){field.type_tag,0,field.nested_idx})) return false;
        for (uint16_t j=0;j<i;j++) if (fields[j]==local &&
            (unpack || resource(s->facts,s->facts->locals[local]))) return false;
        if (unpack ? !destination(s,local) :
            !nvm_affine_owner_access(s,local,NULL,0,resource(s->facts,s->facts->locals[local]))) return false;
    }
    return true;
}
bool nvm_affine_pack(NvmAffineState *s,uint16_t to,const uint16_t *fields,uint16_t count) {
    if (!fields_check(s,to,fields,count,false)) return false;
    for (uint16_t i=0;i<count;i++) if (resource(s->facts,s->facts->locals[fields[i]])) {
        s->live[fields[i]]=false;s->variants[fields[i]]=NVM_AFFINE_UNKNOWN_VARIANT;
    }
    s->live[to]=true; return true;
}
bool nvm_affine_unpack(NvmAffineState *s,uint16_t from,const uint16_t *fields,uint16_t count) {
    if (!fields_check(s,from,fields,count,true)) return false;
    s->live[from]=false;
    for (uint16_t i=0;i<count;i++) {
        s->live[fields[i]]=true;s->variants[fields[i]]=NVM_AFFINE_UNKNOWN_VARIANT;
    }
    return true;
}
/* I check the entire selected payload before publishing any transfer. */
static bool union_fields_check(const NvmAffineState *s,uint16_t root,uint16_t variant,
                               const uint16_t *fields,uint16_t count,bool unpack) {
    uint32_t ordinal;NvmUnionVariantFact fact;
    if (!value_local(s,root) || (count && !fields) ||
        !union_value(s->facts,s->facts->locals[root]) ||
        !union_ordinal(s->facts,s->facts->locals[root].layout,&ordinal) ||
        nvm_ownership_union_variant(s->facts->module,ordinal,variant,&fact)!=NVM_V2_OK ||
        fact.field_count!=count) return false;
    if (unpack) {
        if (!s->live[root] || s->variants[root]!=variant ||
            !nvm_affine_owner_access(s,root,NULL,0,true)) return false;
    } else if (!destination(s,root)) return false;
    const NvmV2Layout *layout=&s->facts->layouts.items[fact.layout];
    for (uint16_t i=0;i<count;i++) {
        uint16_t local=fields[i];NvmV2LayoutField field=layout->fields[fact.field_offset+i];
        if (local==root || !value_local(s,local) ||
            !same(s->facts,s->facts->locals[local],(Slot){field.type_tag,0,field.nested_idx})) return false;
        for (uint16_t j=0;j<i;j++) if (fields[j]==local &&
            (unpack || resource(s->facts,s->facts->locals[local]))) return false;
        if (unpack ? !destination(s,local) :
            !nvm_affine_owner_access(s,local,NULL,0,resource(s->facts,s->facts->locals[local]))) return false;
    }
    return true;
}
bool nvm_affine_union_pack(NvmAffineState *s,uint16_t destination,uint16_t variant,
                            const uint16_t *fields,uint16_t count) {
    if (!union_fields_check(s,destination,variant,fields,count,false)) return false;
    for (uint16_t i=0;i<count;i++) if (resource(s->facts,s->facts->locals[fields[i]])) {
        s->live[fields[i]]=false;s->variants[fields[i]]=NVM_AFFINE_UNKNOWN_VARIANT;
    }
    s->live[destination]=true;s->variants[destination]=variant;return true;
}
bool nvm_affine_union_unpack(NvmAffineState *s,uint16_t source,uint16_t variant,
                              const uint16_t *fields,uint16_t count) {
    if (!union_fields_check(s,source,variant,fields,count,true)) return false;
    s->live[source]=false;s->variants[source]=NVM_AFFINE_UNKNOWN_VARIANT;
    for (uint16_t i=0;i<count;i++) {
        s->live[fields[i]]=true;s->variants[fields[i]]=NVM_AFFINE_UNKNOWN_VARIANT;
    }
    return true;
}
bool nvm_affine_region_begin(NvmAffineState *s) {
    if (!s || s->region==UINT32_MAX) return false;
    s->region++; return true;
}
bool nvm_affine_region_end(NvmAffineState *s) {
    if (!s || !s->region) return false;
    for (uint32_t i=0;i<s->ref_count;i++) if (s->refs[i].live && s->refs[i].region==s->region) {
        free((void*)s->refs[i].place.fields); memset(&s->refs[i],0,sizeof(s->refs[i]));
    }
    s->region--; return true;
}
static bool ancestor(const NvmAffineState *s,uint32_t possible,uint32_t child) {
    for (uint32_t n=0;n<s->ref_count && child!=UINT32_MAX;n++) {
        if (child==possible) return true;
        child=s->refs[child].parent;
    }
    return false;
}
static uint32_t authoritative_root(const NvmAffineState *s,const NvmReferencePlace *place) {
    if(place->invocation==s->invocation && place->local<s->facts->count)
        return s->facts->locals[place->local].layout;
    for(uint16_t i=0;i<s->origin_count;i++)
        if(s->origins[i].invocation==place->invocation && s->origins[i].local==place->local)
            return s->origins[i].layout;
    return NVM_V2_NO_INDEX;
}
static bool borrow_install(NvmAffineState *s,uint32_t id,NvmReferencePlace place,uint32_t parent) {
    if (!s || !s->region || id>=s->ref_count || s->refs[id].live ||
        !nvm_reference_place_valid(&s->facts->layouts,authoritative_root(s,&place),&place) ||
        !resource(s->facts,(Slot){TAG_STRUCT,0,place.referent_layout})) return false;
    for (uint32_t i=0;i<s->ref_count;i++) if (s->refs[i].live &&
        !ancestor(s,i,parent) && nvm_reference_holds_conflict(&s->refs[i].place,&place)) return false;
    uint16_t *path=NULL;
    if (place.field_count) {
        path=malloc(place.field_count*sizeof(*path)); if (!path) return false;
        memcpy(path,place.fields,place.field_count*sizeof(*path));
    }
    place.fields=path;
    s->refs[id]=(Reference){true,s->region,parent,place}; return true;
}
bool nvm_affine_borrow(NvmAffineState *s,uint32_t id,uint16_t root,
                        const uint16_t *path,uint16_t count,NvmReferenceMode mode) {
    Slot slot;
    if (!value_local(s,root) || !s->live[root] || s->facts->locals[root].tag==TAG_ARRAY ||
        !resolve(s,root,path,count,&slot)) return false;
    return borrow_install(s,id,(NvmReferencePlace){s->invocation,root,s->facts->locals[root].layout,
        path,count,slot.layout,mode},UINT32_MAX);
}
bool nvm_affine_reborrow(NvmAffineState *s,uint32_t id,uint32_t parent,NvmReferenceMode mode) {
    if (!s || parent>=s->ref_count || !s->refs[parent].live ||
        s->refs[parent].region>=s->region ||
        (mode==NVM_REFERENCE_EXCLUSIVE && s->refs[parent].place.mode!=NVM_REFERENCE_EXCLUSIVE)) return false;
    NvmReferencePlace place=s->refs[parent].place; place.mode=mode;
    return borrow_install(s,id,place,parent);
}
bool nvm_affine_reference_access(const NvmAffineState *s,uint32_t id,uint16_t field,bool write) {
    if (!s || id>=s->ref_count || !s->refs[id].live) return false;
    const Reference *ref=&s->refs[id];
    const NvmV2Layout *layout=&s->facts->layouts.items[ref->place.referent_layout];
    if (field>=layout->field_count || !scalar(layout->fields[field].type_tag) ||
        (write && ref->place.mode!=NVM_REFERENCE_EXCLUSIVE)) return false;
    for (uint32_t i=0;i<s->ref_count;i++) if (i!=id && s->refs[i].live &&
        ancestor(s,id,i) && (write || s->refs[i].place.mode==NVM_REFERENCE_EXCLUSIVE)) return false;
    return true;
}
bool nvm_affine_reference_field(const NvmAffineState *s,uint32_t id,uint16_t field,
                                  bool write,uint8_t *tag) {
    if (!tag || !nvm_affine_reference_access(s,id,field,write)) return false;
    *tag=s->facts->layouts.items[s->refs[id].place.referent_layout].fields[field].type_tag;
    return true;
}
bool nvm_affine_can_exit(const NvmAffineState *s,uint16_t result) {
    if (!s || s->region) return false;
    if (result==UINT16_MAX) { if (s->facts->result.tag!=TAG_VOID) return false; }
    else if (!value_local(s,result) || !s->live[result] ||
             !same(s->facts,s->facts->locals[result],s->facts->result)) return false;
    for (uint16_t i=0;i<s->facts->count;i++) if (i!=result && s->live[i] &&
        !s->facts->locals[i].mode && resource(s->facts,s->facts->locals[i])) return false;
    return true;
}

bool nvm_affine_local_info(const NvmAffineState *s,uint16_t local,
                            uint8_t *tag,uint8_t *mode) {
    if (!s || local>=s->facts->count || !s->live[local] || !tag || !mode) return false;
    Slot slot=s->facts->locals[local];
    if (s->caller_bound && slot.mode) return false;
    if (!slot.mode && slot.tag!=TAG_UNION &&
        !nvm_affine_owner_access(s,local,NULL,0,false)) return false;
    *tag=slot.tag; *mode=slot.mode; return true;
}
bool nvm_affine_scalar_field(const NvmAffineState *s,uint16_t local,
                              uint16_t field,uint8_t *tag) {
    if (!s || local>=s->facts->count || !s->live[local] || !tag) return false;
    Slot root=s->facts->locals[local];
    if (root.tag!=TAG_STRUCT || root.layout>=s->facts->layouts.count) return false;
    const NvmV2Layout *layout=&s->facts->layouts.items[root.layout];
    if (field>=layout->field_count || !scalar(layout->fields[field].type_tag)) return false;
    bool allowed=root.mode ? nvm_affine_reference_access(s,local,field,false)
        : nvm_affine_owner_access(s,local,&field,1,false);
    if (!allowed) return false;
    *tag=layout->fields[field].type_tag; return true;
}
bool nvm_affine_string_field(const NvmAffineState *s,uint16_t local,
                              uint16_t field,uint8_t *tag) {
    if (!s || local>=s->facts->count || !s->live[local] || !tag) return false;
    Slot root=s->facts->locals[local];
    if (root.mode || root.tag!=TAG_STRUCT || root.layout>=s->facts->layouts.count) return false;
    const NvmV2Layout *layout=&s->facts->layouts.items[root.layout];
    if (field>=layout->field_count || layout->fields[field].type_tag!=TAG_STRING ||
        layout->fields[field].nested_idx!=NVM_V2_NO_INDEX ||
        !nvm_affine_owner_access(s,local,&field,1,false)) return false;
    *tag=TAG_STRING;return true;
}
bool nvm_affine_can_exit_scalar(const NvmAffineState *s,uint8_t tag) {
    if (!s || s->region || (tag!=TAG_VOID && !scalar(tag)) ||
        s->facts->result.tag!=tag) return false;
    for (uint16_t i=0;i<s->facts->count;i++) if (s->live[i] &&
        !s->facts->locals[i].mode && resource(s->facts,s->facts->locals[i])) return false;
    return true;
}

bool nvm_affine_local_type(const NvmAffineState *s,uint16_t local,NvmAffineType *type) {
    if (!s || local>=s->facts->count || !type) return false;
    Slot slot=s->facts->locals[local];
    if (slot.mode) return false;
    *type=(NvmAffineType){slot.tag,slot.layout}; return true;
}
bool nvm_affine_type_is_owned(const NvmAffineState *s,NvmAffineType type) {
    if (s && type.tag==TAG_ARRAY)
        return supported(s->facts,(Slot){type.tag,0,type.layout}) && resource(s->facts,(Slot){type.tag,0,type.layout});
    if (!s || type.layout>=s->facts->layouts.count ||
        !(s->facts->flags[type.layout]&NVM_LAYOUT_COMPLETE)) return false;
    uint8_t kind=s->facts->layouts.items[type.layout].kind;
    return ((type.tag==TAG_STRUCT && kind==NVM_V2_LAYOUT_STRUCT) ||
            (type.tag==TAG_UNION && kind==NVM_V2_LAYOUT_UNION)) &&
         resource(s->facts,(Slot){type.tag,0,type.layout});
}
bool nvm_affine_has_array_types(const NvmAffineState *s) { return s && s->facts->arrays; }
bool nvm_affine_types_equal(const NvmAffineState *s,NvmAffineType a,NvmAffineType b) {
    return s && same(s->facts,(Slot){a.tag,0,a.layout},(Slot){b.tag,0,b.layout});
}
bool nvm_affine_array_define(NvmAffineState *s,uint16_t local,uint32_t element) {
    Slot type={TAG_ARRAY,0,element};
    if (!s || !supported(s->facts,type) || resource(s->facts,type) ||
        !destination(s,local) || !same(s->facts,s->facts->locals[local],type)) return false;
    s->live[local]=true;return true;
}
bool nvm_affine_array_element(const NvmAffineState *s,NvmAffineType type,NvmAffineType *out) {
    if (!s || !out || type.tag!=TAG_ARRAY || !s->facts->arrays || type.layout>=s->facts->arrays->count) return false;
    NvmOwnershipEffectValue value=s->facts->arrays->items[type.layout];
    *out=(NvmAffineType){value.tag,value.layout};return true;
}
bool nvm_affine_array_type(const NvmAffineState *s,NvmAffineType element,NvmAffineType *out) {
    if (!s || !out || !s->facts->arrays) return false;
    for (uint32_t i=0;i<s->facts->arrays->count;i++) {
        NvmOwnershipEffectValue row=s->facts->arrays->items[i];
        if (same(s->facts,(Slot){row.tag,0,row.layout},(Slot){element.tag,0,element.layout})) {
            *out=(NvmAffineType){TAG_ARRAY,i};return true;
        }
    }
    return false;
}
bool nvm_affine_array_tag_type(const NvmAffineState *s,uint8_t tag,NvmAffineType *out) {
    if (!s || !out || !s->facts->arrays) return false;
    uint32_t selected=NVM_V2_NO_INDEX;
    for (uint32_t i=0;i<s->facts->arrays->count;i++) {
        if (s->facts->arrays->items[i].tag!=tag) continue;
        if (selected!=NVM_V2_NO_INDEX && !same(s->facts,(Slot){TAG_ARRAY,0,selected},(Slot){TAG_ARRAY,0,i})) return false;
        selected=i;
    }
    if (selected==NVM_V2_NO_INDEX) return false;
    *out=(NvmAffineType){TAG_ARRAY,selected};return true;
}
bool nvm_affine_record_is_copyable(const NvmAffineState *s,uint32_t layout) {
    return s && layout<s->facts->layouts.count &&
        s->facts->layouts.items[layout].kind==NVM_V2_LAYOUT_STRUCT &&
        (s->facts->flags[layout]&(NVM_LAYOUT_COMPLETE|NVM_LAYOUT_RESOURCE))==NVM_LAYOUT_COMPLETE;
}
bool nvm_affine_record_define(NvmAffineState *s,uint16_t local,uint32_t layout) {
    if (!nvm_affine_record_is_copyable(s,layout) || !destination(s,local) ||
        s->facts->locals[local].tag!=TAG_STRUCT || s->facts->locals[local].layout!=layout) return false;
    s->live[local]=true;return true;
}
bool nvm_affine_owned_local_fields(const NvmAffineState *s,uint16_t local,
    NvmAffineType *fields,uint16_t capacity,uint16_t *count) {
    NvmAffineType type;uint16_t variant;
    if (!nvm_affine_local_type(s,local,&type) || !nvm_affine_type_is_owned(s,type)) return false;
    if (type.tag==TAG_UNION)
        return nvm_affine_union_variant(s,local,&variant) &&
            nvm_affine_union_fields(s,type.layout,variant,fields,capacity,count);
    return type.tag==TAG_STRUCT && nvm_affine_record_fields(s,type.layout,fields,capacity,count);
}
bool nvm_affine_take_local(NvmAffineState *s,uint16_t local,NvmAffineType *type) {
    NvmAffineType found;
    if (!type || !nvm_affine_local_type(s,local,&found) || !nvm_affine_type_is_owned(s,found) ||
        found.layout==NVM_V2_NO_INDEX || !nvm_affine_owner_access(s,local,NULL,0,true)) return false;
    s->live[local]=false;s->variants[local]=NVM_AFFINE_UNKNOWN_VARIANT; *type=found; return true;
}
bool nvm_affine_put_local(NvmAffineState *s,uint16_t local,NvmAffineType type) {
    NvmAffineType wanted;
    if (!nvm_affine_local_type(s,local,&wanted) || !nvm_affine_type_is_owned(s,type) ||
        type.layout==NVM_V2_NO_INDEX || !same(s->facts,(Slot){wanted.tag,0,wanted.layout},(Slot){type.tag,0,type.layout}) ||
        !destination(s,local)) return false;
    s->live[local]=true;s->variants[local]=NVM_AFFINE_UNKNOWN_VARIANT; return true;
}
bool nvm_affine_record_fields(const NvmAffineState *s,uint32_t layout,
                               NvmAffineType *fields,uint16_t capacity,uint16_t *count) {
    if (!s || !count || layout>=s->facts->layouts.count ||
        !(s->facts->flags[layout]&NVM_LAYOUT_COMPLETE)) return false;
    const NvmV2Layout *record=&s->facts->layouts.items[layout];
    if (record->kind!=NVM_V2_LAYOUT_STRUCT || record->field_count>capacity ||
        (record->field_count && !fields)) return false;
    for (uint16_t i=0;i<record->field_count;i++)
        fields[i]=(NvmAffineType){record->fields[i].type_tag,record->fields[i].nested_idx};
    *count=record->field_count; return true;
}
bool nvm_affine_union_fields(const NvmAffineState *s,uint32_t layout,
                              uint16_t variant,NvmAffineType *fields,
                              uint16_t capacity,uint16_t *count) {
    uint32_t ordinal;NvmUnionVariantFact fact;
    if (!s || !count || (capacity && !fields) ||
        !union_ordinal(s->facts,layout,&ordinal) ||
        nvm_ownership_union_variant(s->facts->module,ordinal,variant,&fact)!=NVM_V2_OK ||
        fact.layout!=layout || fact.field_count>capacity) return false;
    const NvmV2Layout *shape=&s->facts->layouts.items[layout];
    for (uint16_t i=0;i<fact.field_count;i++) {
        const NvmV2LayoutField *field=&shape->fields[fact.field_offset+i];
        fields[i]=(NvmAffineType){field->type_tag,field->nested_idx};
    }
    *count=fact.field_count;return true;
}
bool nvm_affine_can_exit_type(const NvmAffineState *s,NvmAffineType type) {
    if (!s || s->region || !same(s->facts,s->facts->result,(Slot){type.tag,0,type.layout})) return false;
    for (uint16_t i=0;i<s->facts->count;i++) if (s->live[i] &&
        !s->facts->locals[i].mode && resource(s->facts,s->facts->locals[i])) return false;
    return true;
}

/* I validate each borrowed formal against the caller's live holds. I use
 * positional reference slots, leaving holes for the stack-carried arguments. */
static bool caller_places(const NvmAffineState *callee,const NvmAffineState *caller,
                          uint32_t reference,NvmReferencePlace *places) {
    if (!callee || !caller || callee->facts->module!=caller->facts->module) return false;
    uint16_t count=callee->facts->params;
    if (!count || count>NVM_AFFINE_MAX_PARAMETERS || count>callee->facts->count) return false;
    bool borrowed=false;
    for(uint16_t p=0;p<count;p++) {
        Slot param=callee->facts->locals[p];
        if(!param.mode) continue;
        borrowed=true;
        if(reference>=caller->ref_count || p>=caller->ref_count-reference) return false;
        uint32_t source=reference+p;
        if(!caller->refs[source].live) return false;
        NvmReferencePlace place=caller->refs[source].place;
        if(param.tag!=TAG_STRUCT || param.layout!=place.referent_layout ||
           (param.mode==NVM_REFERENCE_EXCLUSIVE && place.mode!=NVM_REFERENCE_EXCLUSIVE)) return false;
        place.mode=(NvmReferenceMode)param.mode;
        for(uint32_t i=0;i<caller->ref_count;i++) if(caller->refs[i].live &&
            !ancestor(caller,i,source) && nvm_reference_holds_conflict(&caller->refs[i].place,&place)) return false;
        if(!nvm_reference_place_valid(&caller->facts->layouts,authoritative_root(caller,&place),&place)) return false;
        for(uint16_t i=0;i<p;i++) if(callee->facts->locals[i].mode &&
            nvm_reference_holds_conflict(&places[i],&place)) return false;
        places[p]=place;
    }
    return borrowed;
}
bool nvm_affine_check_references(const NvmAffineState *callee,const NvmAffineState *caller,
                                 uint32_t reference) {
    NvmReferencePlace places[NVM_AFFINE_MAX_PARAMETERS];
    return caller_places(callee,caller,reference,places);
}

bool nvm_affine_bind_caller(NvmAffineState *callee,const NvmAffineState *caller,
                             uint32_t reference) {
    if (!callee || !caller || callee->caller_bound || caller->caller_bound ||
        caller->facts->function!=0 || callee->facts->function!=1 || callee->region)
        return false;
    uint16_t count=callee->facts->params;
    if(count>callee->ref_count) return false;
    for(uint32_t i=count;i<callee->ref_count;i++) if(callee->refs[i].live) return false;
    for(uint16_t i=count;i<callee->facts->count;i++) if(callee->live[i]) return false;
    NvmReferencePlace places[NVM_AFFINE_MAX_PARAMETERS];
    if(!caller_places(callee,caller,reference,places)) return false;
    uint16_t *paths[NVM_AFFINE_MAX_PARAMETERS]={0};
    for(uint16_t p=0;p<count;p++) if(callee->facts->locals[p].mode && places[p].field_count) {
        paths[p]=malloc(places[p].field_count*sizeof(*paths[p]));
        if(!paths[p]) {
            for(uint16_t i=0;i<p;i++) free(paths[i]);
            return false;
        }
        memcpy(paths[p],places[p].fields,places[p].field_count*sizeof(*paths[p]));
    }
    for(uint16_t p=0;p<count;p++) if(callee->facts->locals[p].mode) {
        free((void*)callee->refs[p].place.fields);places[p].fields=paths[p];
        callee->refs[p]=(Reference){true,0,UINT32_MAX,places[p]};
        callee->origins[callee->origin_count++]=(CallerOrigin){places[p].invocation,places[p].local,
            caller->facts->locals[places[p].local].layout};
    }
    callee->caller_bound=true;callee->invocation=2;
    return true;
}
bool nvm_affine_parameter_at(const NvmAffineState *s,uint16_t parameter,
                               NvmAffineType *type,NvmReferenceMode *mode) {
    if(!s || !type || !mode || !s->facts->params ||
       s->facts->params>NVM_AFFINE_MAX_PARAMETERS || parameter>=s->facts->params ||
       parameter>=s->ref_count || !s->refs[parameter].live ||
       !s->facts->locals[parameter].mode) return false;
    Slot param=s->facts->locals[parameter];
    NvmReferencePlace place={1,parameter,param.layout,NULL,0,param.layout,(NvmReferenceMode)param.mode};
    if(!resource(s->facts,param) ||
       !nvm_reference_place_valid(&s->facts->layouts,param.layout,&place)) return false;
    *type=(NvmAffineType){param.tag,param.layout};*mode=(NvmReferenceMode)param.mode;
    return true;
}
/* I expand each reachable prior-index layout once. A larger parent index
 * propagates its maximum depth before I visit the child, including shared DAGs. */
static bool nested_result_tree(const Facts *facts,uint32_t root) {
    uint8_t *depth=calloc((size_t)root+1,sizeof(*depth));
    if (!depth) return false;
    depth[root]=1;
    bool owned=(facts->flags[root]&NVM_LAYOUT_RESOURCE)!=0;
    for (uint32_t next=root+1;next>0;) {
        uint32_t index=--next;
        if (!depth[index]) continue;
        const NvmV2Layout *layout=&facts->layouts.items[index];
        if (!(facts->flags[index]&NVM_LAYOUT_COMPLETE) ||
            ((facts->flags[index]&NVM_LAYOUT_RESOURCE)!=0)!=owned ||
            (layout->kind!=NVM_V2_LAYOUT_STRUCT && layout->kind!=NVM_V2_LAYOUT_UNION) ||
            layout->field_count>NVM_AFFINE_MAX_RESULT_FIELDS) goto refused;
        for (uint16_t f=0;f<layout->field_count;f++) {
            const NvmV2LayoutField *field=&layout->fields[f];
            if (field->type_tag==TAG_STRUCT || field->type_tag==TAG_UNION) {
                uint32_t child=field->nested_idx;
                if (child>=index || depth[index]>=NVM_AFFINE_MAX_RESULT_DEPTH)
                    goto refused;
                uint8_t child_depth=(uint8_t)(depth[index]+1);
                if (depth[child]<child_depth) depth[child]=child_depth;
            } else if ((field->type_tag!=TAG_INT && field->type_tag!=TAG_BOOL &&
                        field->type_tag!=TAG_U8 && field->type_tag!=TAG_STRING) || field->nested_idx!=NVM_V2_NO_INDEX)
                goto refused;
        }
    }
    free(depth);return true;
refused:
    free(depth);return false;
}
bool nvm_affine_value_result(const NvmAffineState *s,NvmAffineType *type,
                              uint16_t *field_count) {
    if (!s || !type || !field_count) return false;
    Slot result=s->facts->result;
    const NvmFunctionEntry *fn=&s->facts->module->functions[s->facts->function];
    if (result.mode || fn->result_tag!=result.tag ||
        fn->result_count!=(result.tag==TAG_VOID?0:1)) return false;
    uint16_t fields=0;
    if (result.tag==TAG_STRUCT) {
        if (result.layout>=s->facts->layouts.count ||
            !(s->facts->flags[result.layout]&NVM_LAYOUT_COMPLETE)) return false;
        const NvmV2Layout *layout=&s->facts->layouts.items[result.layout];
        if (layout->kind!=NVM_V2_LAYOUT_STRUCT) return false;
        bool nested=false;
        for (uint16_t i=0;i<layout->field_count;i++) {
            const NvmV2LayoutField *field=&layout->fields[i];
            if (field->type_tag==TAG_STRUCT || field->type_tag==TAG_UNION) nested=true;
            else if ((field->type_tag!=TAG_INT && field->type_tag!=TAG_BOOL && field->type_tag!=TAG_U8 && field->type_tag!=TAG_STRING) ||
                     field->nested_idx!=NVM_V2_NO_INDEX) return false;
        }
        /* I preserve the allocation-free scalar-leaf query. */
        if (nested && !nested_result_tree(s->facts,result.layout)) return false;
        fields=layout->field_count;
    } else if (result.tag==TAG_UNION) {
        if (!union_value(s->facts,result)) return false;
    } else if (result.tag==TAG_ARRAY) {
        if (!supported(s->facts,result)) return false;
    } else if ((result.tag!=TAG_VOID && result.tag!=TAG_INT &&
                result.tag!=TAG_BOOL && result.tag!=TAG_U8) ||
               result.layout!=NVM_V2_NO_INDEX) return false;
    *type=(NvmAffineType){result.tag,result.layout};*field_count=fields;
    return true;
}

bool nvm_affine_call_parameters(const NvmAffineState *s,NvmAffineType *types,
                                 NvmReferenceMode *modes,uint16_t capacity,uint16_t *count) {
    if (!s || !types || !count || s->facts->params>NVM_AFFINE_MAX_PARAMETERS ||
        s->facts->params>capacity || s->facts->params>s->facts->count) return false;
    for (uint16_t p=0;p<s->facts->params;p++) {
        Slot parameter=s->facts->locals[p];
        if (parameter.mode) {
            if (!modes || !nvm_affine_parameter_at(s,p,&types[p],&modes[p])) return false;
            continue;
        }
        if (modes) modes[p]=0;
        if (parameter.tag==TAG_STRUCT) {
            if (parameter.layout>=s->facts->layouts.count ||
                s->facts->layouts.items[parameter.layout].kind!=NVM_V2_LAYOUT_STRUCT ||
                !(s->facts->flags[parameter.layout]&NVM_LAYOUT_COMPLETE)) return false;
        } else if (parameter.tag==TAG_STRING) {
            if (parameter.layout!=NVM_V2_NO_INDEX) return false;
        } else if (parameter.tag==TAG_UNION) {
            if (!union_value(s->facts,parameter)) return false;
        } else if (parameter.tag==TAG_ARRAY) {
            if (!supported(s->facts,parameter)) return false;
        } else if (parameter.tag!=TAG_INT && parameter.tag!=TAG_BOOL && parameter.tag!=TAG_U8)
            return false;
    }
    for (uint16_t p=0;p<s->facts->params;p++)
        types[p]=(NvmAffineType){s->facts->locals[p].tag,s->facts->locals[p].layout};
    *count=s->facts->params;
    return true;
}
bool nvm_affine_value_parameters(const NvmAffineState *s,NvmAffineType *types,
                                  uint16_t capacity,uint16_t *count) {
    return nvm_affine_call_parameters(s,types,NULL,capacity,count);
}
bool nvm_affine_consuming_parameters(const NvmAffineState *s,NvmAffineType *types,
                                      uint16_t capacity,uint16_t *count) {
    NvmAffineType checked[NVM_AFFINE_MAX_PARAMETERS];uint16_t length=0;
    if (!types || !count || !nvm_affine_value_parameters(s,checked,NVM_AFFINE_MAX_PARAMETERS,&length) ||
        length>capacity) return false;
    bool owned=false;
    for (uint16_t p=0;p<length;p++) if (nvm_affine_type_is_owned(s,checked[p])) owned=true;
    if (!owned) return false;
    memcpy(types,checked,length*sizeof(*types));*count=length;return true;
}
bool nvm_affine_owned_parameter_type(const NvmAffineState *s,NvmAffineType *type) {
    if (!s || !type || s->facts->params!=1 || !s->facts->count ||
        s->facts->locals[0].tag!=TAG_STRUCT || s->facts->locals[0].mode || !resource(s->facts,s->facts->locals[0]) ||
        !(s->facts->flags[s->facts->locals[0].layout]&NVM_LAYOUT_COMPLETE)) return false;
    *type=(NvmAffineType){s->facts->locals[0].tag,s->facts->locals[0].layout};
    return type->tag==TAG_STRUCT;
}
bool nvm_affine_parameter_type(const NvmAffineState *s,NvmAffineType *type,
                                 NvmReferenceMode *mode) {
    return s && s->facts->params==1 && nvm_affine_parameter_at(s,0,type,mode);
}

/* I keep mixed checked facts construction private; this query grants no execution. */
#include "mixed_samples.inc"

/* I compose private owner ARRAY lifetimes without changing shared admission. */
#include "owned_array_authority.inc"
