/* I keep exact and unknown producers distinct from constructed variant storage. */
#include "nvm2c_shape.h"
#include <assert.h>
#include <unistd.h>

static NvmShapeId typed(NvmShapeGraph *g, NvmShapeId parent, unsigned index, NvmShapeKind kind) {
    NvmShapeId child = nvm_shape_child(g, parent, index);
    assert(child && nvm_shape_unify(g, child, nvm_shape_new(g, kind)));
    return child;
}

int main(void) {
    alarm(10);
    NvmShapeGraph g = {0};
    NvmShapeId record = nvm_shape_new(&g, NVM_SHAPE_RECORD);
    typed(&g, record, 0, NVM_SHAPE_INT);
    typed(&g, record, 1, NVM_SHAPE_STRING);
    NvmShapeId scalar = nvm_shape_new(&g, NVM_SHAPE_STRING);
    NvmShapeId storage = nvm_shape_new(&g, NVM_SHAPE_OPTIONAL);
    NvmShapeId payload = typed(&g, storage, 0, NVM_SHAPE_VARIANT_RECORD);
    NvmShapeId view = nvm_shape_new(&g, NVM_SHAPE_RECORD);
    assert(nvm_shape_convert(&g, record, storage));
    assert(nvm_shape_convert(&g, scalar, storage));
    assert(nvm_shape_checked_payload(&g, storage, view));
    assert(nvm_shape_solve_conversions(&g));
    assert(nvm_shape_kind(&g, record) == NVM_SHAPE_RECORD);
    assert(nvm_shape_kind(&g, scalar) == NVM_SHAPE_STRING);
    assert(nvm_shape_kind(&g, payload) == NVM_SHAPE_VARIANT_RECORD);
    assert(nvm_shape_kind(&g, nvm_shape_lookup(&g, view, 0)) == NVM_SHAPE_INT);
    assert(nvm_shape_kind(&g, nvm_shape_lookup(&g, view, 1)) == NVM_SHAPE_STRING);
    nvm_shape_destroy(&g);

    /* Bottom remains unresolved; an explicitly boxed unknown is not proof. */
    for (int optional = 0; optional < 2; ++optional) {
        NvmShapeId source = nvm_shape_new(&g, optional ? NVM_SHAPE_OPTIONAL : NVM_SHAPE_UNKNOWN);
        if (optional) (void)nvm_shape_child(&g, source, 0);
        NvmShapeId target = nvm_shape_new(&g, NVM_SHAPE_OPTIONAL);
        typed(&g, target, 0, NVM_SHAPE_VARIANT_RECORD);
        assert(nvm_shape_convert(&g, source, target));
        assert(nvm_shape_solve_conversions(&g) == !optional);
        if (!optional) assert(nvm_shape_kind(&g, source) == NVM_SHAPE_UNKNOWN);
        nvm_shape_destroy(&g);
    }
    /* Only the existing exact integer-array member joins this finite family. */
    for (int valid = 0; valid < 2; ++valid) {
        NvmShapeId source = nvm_shape_new(&g, NVM_SHAPE_ARRAY);
        typed(&g, source, 0, valid ? NVM_SHAPE_INT : NVM_SHAPE_BOOL);
        NvmShapeId target = nvm_shape_new(&g, NVM_SHAPE_OPTIONAL);
        typed(&g, target, 0, NVM_SHAPE_VARIANT_RECORD);
        assert(nvm_shape_convert(&g, source, target));
        assert(nvm_shape_solve_conversions(&g) == valid);
        nvm_shape_destroy(&g);
    }
    for (int kind = 0; kind < 2; ++kind) {
        NvmShapeId exact = nvm_shape_new(&g, NVM_SHAPE_INT);
        NvmShapeId other = nvm_shape_new(&g, kind ? NVM_SHAPE_RECORD : NVM_SHAPE_STRING);
        assert(!nvm_shape_unify(&g, exact, other));
        nvm_shape_destroy(&g);
    }
    /* Provenance has separate container paths and only copied literal targets. */
    NvmShapeId provenance = nvm_shape_new(&g, NVM_SHAPE_VARIANT_PROVENANCE);
    NvmShapeId r = nvm_shape_new(&g, NVM_SHAPE_RECORD);
    NvmShapeId a = nvm_shape_new(&g, NVM_SHAPE_ARRAY);
    NvmShapeId map = nvm_shape_new(&g, NVM_SHAPE_MAP);
    NvmShapeId rf = typed(&g, r, 0, NVM_SHAPE_FUNCTION);
    NvmShapeId af = typed(&g, a, 0, NVM_SHAPE_FUNCTION);
    NvmShapeId mf = typed(&g, map, 1, NVM_SHAPE_FUNCTION);
    assert(nvm_shape_function_add(&g, rf, 37));
    assert(nvm_shape_function_add(&g, af, 41));
    assert(nvm_shape_function_add(&g, mf, 43));
    assert(nvm_shape_convert(&g, r, provenance));
    assert(nvm_shape_convert(&g, a, provenance));
    assert(nvm_shape_convert(&g, map, provenance));
    NvmShapeId rv = nvm_shape_new(&g, NVM_SHAPE_RECORD);
    NvmShapeId av = nvm_shape_new(&g, NVM_SHAPE_ARRAY);
    NvmShapeId mv = nvm_shape_new(&g, NVM_SHAPE_MAP);
    assert(nvm_shape_checked_payload(&g, provenance, rv));
    assert(nvm_shape_checked_payload(&g, provenance, av));
    assert(nvm_shape_checked_payload(&g, provenance, mv));
    assert(nvm_shape_solve_conversions(&g));
    assert(nvm_shape_function_count(&g, provenance) == 0);
    uint32_t target;
    assert(nvm_shape_function_count(&g, nvm_shape_lookup(&g, rv, 0)) == 1);
    assert(nvm_shape_function_target(&g, nvm_shape_lookup(&g, rv, 0), 0, &target) && target == 37);
    assert(nvm_shape_function_count(&g, nvm_shape_lookup(&g, av, 0)) == 1);
    assert(nvm_shape_function_target(&g, nvm_shape_lookup(&g, av, 0), 0, &target) && target == 41);
    assert(nvm_shape_function_count(&g, nvm_shape_lookup(&g, mv, 1)) == 1);
    assert(nvm_shape_function_target(&g, nvm_shape_lookup(&g, mv, 1), 0, &target) && target == 43);
    nvm_shape_destroy(&g);
    provenance = nvm_shape_new(&g, NVM_SHAPE_VARIANT_PROVENANCE);
    NvmShapeId integer = nvm_shape_new(&g, NVM_SHAPE_INT);
    assert(nvm_shape_tags_add(&g, integer, 2));
    assert(nvm_shape_convert(&g, integer, provenance));
    assert(nvm_shape_solve_conversions(&g));
    assert(nvm_shape_function_count(&g, provenance) == 0);
    nvm_shape_destroy(&g);
    /* Directed copies retain the same finite recursive container graph. */
    provenance = nvm_shape_new(&g, NVM_SHAPE_VARIANT_PROVENANCE);
    r = nvm_shape_new(&g, NVM_SHAPE_RECORD);
    assert(nvm_shape_unify(&g, nvm_shape_child(&g, r, 0), provenance));
    assert(nvm_shape_convert(&g, r, provenance));
    NvmShapeId copy = nvm_shape_new(&g, NVM_SHAPE_VARIANT_PROVENANCE);
    assert(nvm_shape_convert(&g, provenance, copy));
    assert(nvm_shape_solve_conversions(&g));
    assert(g.count < 100);
    nvm_shape_destroy(&g);
    assert(!nvm_shape_new(&g, (NvmShapeKind)15));
    nvm_shape_destroy(&g);
    alarm(0);
    return 0;
}
