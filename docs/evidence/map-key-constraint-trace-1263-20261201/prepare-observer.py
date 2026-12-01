from pathlib import Path
import hashlib,json,difflib
w=Path('/home/jkh/.worktrees/nanolang/carrier-field-stores-1213-20261201');q=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/map-key-constraint-trace-1263-20261201');r=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/current-symbol-prefix-refusal-1263-20261201')
helper=r'''
/* PREFIX_DIAGNOSTIC_START: I observe only private metadata, never graph state. */
typedef struct {
    const NvmShapeGraph *graph;
    uint32_t function, opcode;
    size_t offset;
    const char *name;
    NvmShapeId operand, checked, map_key;
    unsigned kind;
} PrefixDiagnosticUse;
static PrefixDiagnosticUse prefix_uses[8192];
static size_t prefix_use_count;
static int prefix_use_overflow;
void prefix_diagnostic_track(const NvmShapeGraph *graph, uint32_t function,
        const char *name, size_t offset, uint32_t opcode, unsigned kind,
        NvmShapeId operand, NvmShapeId checked, NvmShapeId map_key) {
    if (prefix_use_count == sizeof prefix_uses / sizeof prefix_uses[0]) {
        prefix_use_overflow = 1;
        return;
    }
    prefix_uses[prefix_use_count++] = (PrefixDiagnosticUse){graph, function, opcode,
        offset, name, operand, checked, map_key, kind};
}
static NvmShapeId prefix_diagnostic_root(const NvmShapeGraph *g, NvmShapeId id) {
    for (size_t steps = 0; id && id <= g->count && steps <= g->count; ++steps) {
        NvmShapeId parent = g->nodes[id - 1].parent;
        if (parent == id) return id;
        id = parent;
    }
    return 0;
}
static void prefix_diagnostic_failure(const NvmShapeGraph *g,
        NvmShapeConversion conversion, FlowPair pair,
        NvmShapeId source, NvmShapeId target, int final) {
    fprintf(stderr, "I trace conversion source=%u target=%u pair_source=%u pair_target=%u exact=%d alias=%d optional_payload=%d final=%d uses=%zu overflow=%d\n",
        conversion.source, conversion.target, source, target, pair.exact,
        pair.alias_view, pair.optional_payload, final, prefix_use_count, prefix_use_overflow);
    for (size_t i = 0; i < prefix_use_count; ++i) {
        const PrefixDiagnosticUse *use = &prefix_uses[i];
        if (use->graph != g) continue;
        NvmShapeId key = prefix_diagnostic_root(g, use->map_key);
        NvmShapeId operand = prefix_diagnostic_root(g, use->operand);
        NvmShapeId checked = prefix_diagnostic_root(g, use->checked);
        if (key != source && key != target && operand != source && operand != target &&
                checked != source && checked != target) continue;
        fprintf(stderr, "I trace key-use function=%u name=%s offset=%zu opcode=%u kind=%u operand=%u operand_root=%u checked=%u checked_root=%u map_key=%u map_key_root=%u\n",
            use->function, use->name ? use->name : "?", use->offset, use->opcode,
            use->kind, use->operand, operand, use->checked, checked, use->map_key, key);
    }
}
/* PREFIX_DIAGNOSTIC_END */
'''
files={n:(w/n).read_text() for n in ['src/nanoisa/nvm2c.c','src/nanoisa/nvm2c_shape.c']};changed=dict(files)
marker='typedef struct { NvmShapeId source, target; int exact, alias_view, optional_payload; } FlowPair;'
assert changed['src/nanoisa/nvm2c_shape.c'].count(marker)==1
changed['src/nanoisa/nvm2c_shape.c']=changed['src/nanoisa/nvm2c_shape.c'].replace(marker,marker+'\n'+helper,1)
old='''        if (from != to) {
            snprintf(g->error_detail, sizeof g->error_detail,'''
new='''        if (from != to) {
            prefix_diagnostic_failure(g, conversion, pair, source, target, final);
            snprintf(g->error_detail, sizeof g->error_detail,'''
assert changed['src/nanoisa/nvm2c_shape.c'].count(old)==1
changed['src/nanoisa/nvm2c_shape.c']=changed['src/nanoisa/nvm2c_shape.c'].replace(old,new,1)
prototype='\n/* PREFIX_DIAGNOSTIC_DECL */\nvoid prefix_diagnostic_track(const NvmShapeGraph *, uint32_t, const char *, size_t, uint32_t, unsigned, NvmShapeId, NvmShapeId, NvmShapeId);\n'
changed['src/nanoisa/nvm2c.c']=changed['src/nanoisa/nvm2c.c'].replace('#include "nvm2c_shape.h"','#include "nvm2c_shape.h"'+prototype,1)
old_call='''                if (!shape_equal(b, shape_child(b, map.shape, 0), key_shape)) return 0;'''
new_call='''                /* PREFIX_DIAGNOSTIC_CALL_START */
                NvmShapeId prefix_key = shape_child(b, map.shape, 0);
                if (b->track_shapes)
                    prefix_diagnostic_track(&b->shapes, idx,
                        nvm_get_string(mod, mod->functions[idx].name_idx), start,
                        ins.opcode, key.kind, key.shape, key_shape, prefix_key);
                if (!shape_equal(b, prefix_key, key_shape)) return 0;
                /* PREFIX_DIAGNOSTIC_CALL_END */'''
assert changed['src/nanoisa/nvm2c.c'].count(old_call)==1
changed['src/nanoisa/nvm2c.c']=changed['src/nanoisa/nvm2c.c'].replace(old_call,new_call,1)
reverse=changed['src/nanoisa/nvm2c.c'].replace(prototype,'',1).replace(new_call,old_call,1);assert reverse==files['src/nanoisa/nvm2c.c']
reverse=changed['src/nanoisa/nvm2c_shape.c'].replace(marker+'\n'+helper,marker,1).replace(new,old,1);assert reverse==files['src/nanoisa/nvm2c_shape.c']
proof={}
for name,text in changed.items():
 dst=q/Path(name).name;dst.write_text(text);proof[name]={'original_sha256':hashlib.sha256(files[name].encode()).hexdigest(),'observed_sha256':hashlib.sha256(text.encode()).hexdigest(),'inverse_equal':True};(q/(Path(name).name+'.patch')).write_text(''.join(difflib.unified_diff(files[name].splitlines(True),text.splitlines(True),fromfile='a/'+name,tofile='b/'+name)))
(q/'source-proof.json').write_text(json.dumps(proof,indent=2)+'\n')
