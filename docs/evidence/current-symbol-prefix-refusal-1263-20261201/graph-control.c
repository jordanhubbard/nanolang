#include "nvm2c_shape.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

static int run(int checked, int bad_kind, int nested) {
    NvmShapeGraph g = {0};
    NvmShapeId map_source = nvm_shape_new(&g, NVM_SHAPE_MAP);
    NvmShapeId map_use = nvm_shape_new(&g, NVM_SHAPE_MAP);
    NvmShapeId field = nvm_shape_new(&g, NVM_SHAPE_UNKNOWN);
    NvmShapeId string = nvm_shape_new(&g, NVM_SHAPE_STRING);
    NvmShapeId integer = nvm_shape_new(&g, NVM_SHAPE_INT);
    NvmShapeId optional = nvm_shape_new(&g, NVM_SHAPE_OPTIONAL);
    assert(nvm_shape_unify(&g, nvm_shape_child(&g, map_source, 0), string));
    assert(nvm_shape_unify(&g, nvm_shape_child(&g, map_source, 1), integer));
    assert(nvm_shape_unify(&g, nvm_shape_child(&g, optional, 0), string));
    NvmShapeId use = field;
    if (checked) {
        use = nvm_shape_new(&g, NVM_SHAPE_UNKNOWN);
        assert(nvm_shape_checked_payload(&g, field, use));
    }
    assert(nvm_shape_unify(&g, nvm_shape_child(&g, map_use, 0), use));
    assert(nvm_shape_convert(&g, map_source, map_use));
    if (bad_kind) assert(nvm_shape_convert(&g, integer, field));
    else if (nested) {
        NvmShapeId outer = nvm_shape_new(&g, NVM_SHAPE_OPTIONAL);
        assert(nvm_shape_unify(&g, nvm_shape_child(&g, outer, 0), optional));
        assert(nvm_shape_convert(&g, outer, field));
    } else {
        assert(nvm_shape_convert(&g, string, field));
        assert(nvm_shape_convert(&g, optional, field));
    }
    int ok = nvm_shape_solve_conversions(&g);
    printf("checked=%d bad_kind=%d nested=%d ok=%d error=%s\n", checked, bad_kind, nested, ok, g.error ? g.error : "none");
    if (ok) {
        assert(nvm_shape_kind(&g, nvm_shape_child(&g, map_use, 0)) == NVM_SHAPE_STRING);
        assert(nvm_shape_kind(&g, field) == NVM_SHAPE_OPTIONAL);
    }
    if (!ok) assert(g.error != NULL);
    nvm_shape_destroy(&g);
    return ok;
}
int main(void) {
    assert(!run(0, 0, 0));
    assert(run(1, 0, 0));
    assert(!run(1, 1, 0));
    assert(!run(1, 0, 1));
    puts("I preserve map key invariants and unwrap only one checked payload in four shape controls.");
    return 0;
}
