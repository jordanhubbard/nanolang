#include "nvm2c_shape.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

typedef struct { uint32_t index; NvmShapeId child; } ShapeEdge;
struct NvmShapeNode {
    NvmShapeId parent;
    uint32_t rank;
    NvmShapeKind kind;
    int conversion_kind;
    uint16_t value_tags;
    ShapeEdge *edges;
    size_t count, capacity;
    uint32_t *functions;
    size_t function_count, function_capacity;
};
typedef struct { NvmShapeId a, b; } ShapePair;

static const char *kind_name(NvmShapeKind kind) {
    static const char *names[] = {"unknown", "int", "string", "array", "record", "map", "optional", "bool", "float", "numeric", "variant-scalar", "variant-int-array", "function", "u8", "bstring", "reserved", "variant-record", "variant-provenance"};
    return names[kind];
}

static int fail(NvmShapeGraph *g, const char *message) {
    if (!g->error) g->error = message;
    return 0;
}

static void *grow(NvmShapeGraph *g, void *data, size_t *capacity,
                size_t needed, size_t width) {
    if (g->error) return NULL;
    if (needed <= *capacity) return data;
    if (needed > SIZE_MAX / width) {
        fail(g, "I cannot represent shape storage");
        return NULL;
    }
    size_t capacity_new = *capacity ? *capacity : 8;
    while (capacity_new < needed) {
        if (capacity_new > SIZE_MAX / 2 / width) {
            capacity_new = needed;
            break;
        }
        capacity_new *= 2;
    }
    void *next = realloc(data, capacity_new * width);
    if (!next) {
        fail(g, "I cannot allocate shape storage");
        return NULL;
    }
    *capacity = capacity_new;
    return next;
}

void nvm_shape_destroy(NvmShapeGraph *g) {
    for (size_t i = 0; i < g->count; ++i) {
        free(g->nodes[i].edges);
        free(g->nodes[i].functions);
    }
    free(g->nodes);
    free(g->conversions);
    free(g->array_aliases);
    free(g->array_writes);
    free(g->alias_pairs.keys);
    free(g->write_pairs.keys);
    free(g->array_reads);
    memset(g, 0, sizeof *g);
}

NvmShapeId nvm_shape_new(NvmShapeGraph *g, NvmShapeKind kind) {
    if (g->error) return 0;
    if (kind < NVM_SHAPE_UNKNOWN || (kind > NVM_SHAPE_BSTRING && kind != NVM_SHAPE_VARIANT_RECORD && kind != NVM_SHAPE_VARIANT_PROVENANCE))
        return fail(g, "I cannot create an invalid shape kind");
    if (g->count >= UINT32_MAX)
        return fail(g, "I cannot represent another shape ID");
    NvmShapeNode *nodes = grow(g, g->nodes, &g->capacity, g->count + 1, sizeof *g->nodes);
    if (!nodes) return 0;
    g->nodes = nodes;
    NvmShapeId id = (NvmShapeId)++g->count;
    g->nodes[id - 1] = (NvmShapeNode){.parent = id, .kind = kind};
    return id;
}

NvmShapeId nvm_shape_root(NvmShapeGraph *g, NvmShapeId id) {
    if (g->error) return 0;
    if (!id || id > g->count) return fail(g, "I cannot resolve an invalid shape ID");
    NvmShapeId root = id;
    while (g->nodes[root - 1].parent != root) root = g->nodes[root - 1].parent;
    while (id != root) {
        NvmShapeId next = g->nodes[id - 1].parent;
        g->nodes[id - 1].parent = root;
        id = next;
    }
    return root;
}

NvmShapeKind nvm_shape_kind(NvmShapeGraph *g, NvmShapeId id) {
    NvmShapeId root = nvm_shape_root(g, id);
    return root ? g->nodes[root - 1].kind : NVM_SHAPE_UNKNOWN;
}

static int function_add(NvmShapeGraph *g, NvmShapeNode *node, uint32_t target,
                        int *changed) {
    size_t at = 0;
    while (at < node->function_count && node->functions[at] < target) ++at;
    if (at < node->function_count && node->functions[at] == target) return 1;
    uint32_t *next = grow(g, node->functions, &node->function_capacity,
                          node->function_count + 1, sizeof *next);
    if (!next) return 0;
    node->functions = next;
    memmove(next + at + 1, next + at, (node->function_count - at) * sizeof *next);
    next[at] = target;
    ++node->function_count;
    *changed = 1;
    return 1;
}

int nvm_shape_function_add(NvmShapeGraph *g, NvmShapeId id, uint32_t target) {
    NvmShapeId root = nvm_shape_root(g, id);
    if (!root) return 0;
    NvmShapeNode *node = &g->nodes[root - 1];
    if ((node->kind != NVM_SHAPE_UNKNOWN && node->kind != NVM_SHAPE_FUNCTION) || node->count)
        return fail(g, "I require an exact function shape for a callable target");
    node->kind = NVM_SHAPE_FUNCTION;
    int changed = 0;
    return function_add(g, node, target, &changed);
}

size_t nvm_shape_function_count(NvmShapeGraph *g, NvmShapeId id) {
    NvmShapeId root = nvm_shape_root(g, id);
    if (!root) return 0;
    if (g->nodes[root - 1].kind != NVM_SHAPE_FUNCTION &&
        g->nodes[root - 1].kind != NVM_SHAPE_VARIANT_PROVENANCE) {
        fail(g, "I require a function shape before inspecting callable targets");
        return 0;
    }
    return g->nodes[root - 1].function_count;
}

int nvm_shape_function_target(NvmShapeGraph *g, NvmShapeId id,
                             size_t index, uint32_t *target) {
    size_t count = nvm_shape_function_count(g, id);
    if (g->error) return 0;
    if (!target || index >= count)
        return fail(g, "I require an existing callable target and an output slot");
    *target = g->nodes[nvm_shape_root(g, id) - 1].functions[index];
    return 1;
}

static int allows_edge(NvmShapeKind kind, uint32_t index) {
    return kind == NVM_SHAPE_UNKNOWN || kind == NVM_SHAPE_RECORD ||
           (kind == NVM_SHAPE_MAP && index < 2) ||
           (kind == NVM_SHAPE_OPTIONAL && index == 0) ||
           (kind == NVM_SHAPE_ARRAY && index == 0) ||
           (kind == NVM_SHAPE_VARIANT_RECORD && index == 0) ||
           (kind == NVM_SHAPE_VARIANT_PROVENANCE && index < 3);
}

NvmShapeId nvm_shape_lookup(NvmShapeGraph *g, NvmShapeId id, uint32_t index) {
    NvmShapeId root = nvm_shape_root(g, id);
    if (!root) return 0;
    NvmShapeNode *node = &g->nodes[root - 1];
    if (!allows_edge(node->kind, index)) return fail(g, "I found an invalid shape projection");
    for (size_t i = 0; i < node->count; ++i)
        if (node->edges[i].index == index) return nvm_shape_root(g, node->edges[i].child);
    return 0;
}

NvmShapeId nvm_shape_child(NvmShapeGraph *g, NvmShapeId id, uint32_t index) {
    NvmShapeId found = nvm_shape_lookup(g, id, index);
    if (found || g->error) return found;
    NvmShapeId root = nvm_shape_root(g, id);
    NvmShapeId child = nvm_shape_new(g, NVM_SHAPE_UNKNOWN);
    if (!child) return 0;
    NvmShapeNode *node = &g->nodes[root - 1]; /* Adding a node can relocate the node array. */
    ShapeEdge *edges = grow(g, node->edges, &node->capacity, node->count + 1, sizeof *node->edges);
    if (!edges) return 0;
    node->edges = edges;
    node->edges[node->count++] = (ShapeEdge){index, child};
    return child;
}

int nvm_shape_unify(NvmShapeGraph *g, NvmShapeId a, NvmShapeId b) {
    size_t count = 0, capacity = 0;
    ShapePair *pending = grow(g, NULL, &capacity, 1, sizeof *pending);
    if (!pending) return 0;
    pending[count++] = (ShapePair){a, b};
    while (count && !g->error) {
        ShapePair pair = pending[--count];
        NvmShapeId left = nvm_shape_root(g, pair.a), right = nvm_shape_root(g, pair.b);
        if (!left || !right) break;
        if (left == right) continue;
        NvmShapeNode *x = &g->nodes[left - 1], *y = &g->nodes[right - 1];
        /* I widen only two explicitly constructed finite payload sets.
         * Exact scalar and record nodes retain their original constraints. */
        int record_variant = (x->kind == NVM_SHAPE_VARIANT_RECORD && (y->kind == NVM_SHAPE_VARIANT_SCALAR || y->kind == NVM_SHAPE_VARIANT_INT_ARRAY)) ||
                             (y->kind == NVM_SHAPE_VARIANT_RECORD && (x->kind == NVM_SHAPE_VARIANT_SCALAR || x->kind == NVM_SHAPE_VARIANT_INT_ARRAY));
        if (record_variant) x->kind = y->kind = NVM_SHAPE_VARIANT_RECORD;
        if (x->kind != NVM_SHAPE_UNKNOWN && y->kind != NVM_SHAPE_UNKNOWN && x->kind != y->kind) {
            snprintf(g->error_detail, sizeof g->error_detail,
                     "I found conflicting aggregate shape kinds %s/%s at nodes %u/%u",
                     kind_name(x->kind), kind_name(y->kind), left, right);
            fail(g, g->error_detail);
            break;
        }
        if (x->rank < y->rank) {
            NvmShapeId swap = left; left = right; right = swap;
            x = &g->nodes[left - 1]; y = &g->nodes[right - 1];
        }
        NvmShapeKind kind = x->kind == NVM_SHAPE_UNKNOWN ? y->kind : x->kind;
        /* I retain exact constraints when roots merge, regardless of rank.
         * Unifying an unknown alias does not make inferred storage exact. */
        int conversion_kind = kind != NVM_SHAPE_UNKNOWN &&
            (x->kind == NVM_SHAPE_UNKNOWN || x->conversion_kind) &&
            (y->kind == NVM_SHAPE_UNKNOWN || y->conversion_kind);
        for (size_t i = 0; i < x->count; ++i)
            if (!allows_edge(kind, x->edges[i].index)) fail(g, "I found conflicting shape projections");
        for (size_t i = 0; i < y->count; ++i)
            if (!allows_edge(kind, y->edges[i].index)) fail(g, "I found conflicting shape projections");
        if (g->error) break;
        /* Join roots before visiting children: cycles then converge rather
         * than recurse. A later conflict poisons this whole graph. */
        y->parent = left;
        x->kind = kind;
        x->conversion_kind = conversion_kind;
        x->value_tags |= y->value_tags;
        if (x->rank == y->rank) ++x->rank;
        int changed = 0;
        for (size_t i = 0; i < y->function_count && !g->error; ++i)
            function_add(g, x, y->functions[i], &changed);
        free(y->functions);
        y->functions = NULL;
        y->function_count = y->function_capacity = 0;
        for (size_t i = 0; i < y->count && !g->error; ++i) {
            ShapeEdge edge = y->edges[i];
            size_t at = 0;
            while (at < x->count && x->edges[at].index != edge.index) ++at;
            if (at < x->count) {
                ShapePair *next = grow(g, pending, &capacity, count + 1, sizeof *pending);
                if (!next) break;
                pending = next;
                pending[count++] = (ShapePair){x->edges[at].child, edge.child};
            } else {
                ShapeEdge *edges = grow(g, x->edges, &x->capacity, x->count + 1, sizeof *x->edges);
                if (!edges) break;
                x->edges = edges;
                x->edges[x->count++] = edge;
            }
        }
        free(y->edges);
        y->edges = NULL;
        y->count = y->capacity = 0;
    }
    free(pending);
    return !g->error;
}

int nvm_shape_tags_add(NvmShapeGraph *g, NvmShapeId id, uint16_t tags) {
    id = nvm_shape_root(g, id);
    if (!id) return 0;
    g->nodes[id - 1].value_tags |= tags;
    return !g->error;
}

uint16_t nvm_shape_tags(NvmShapeGraph *g, NvmShapeId id) {
    id = nvm_shape_root(g, id);
    return id ? g->nodes[id - 1].value_tags : 0;
}

int nvm_shape_convert(NvmShapeGraph *g, NvmShapeId source, NvmShapeId target) {
    if (!nvm_shape_root(g, source) || !nvm_shape_root(g, target)) return 0;
    NvmShapeConversion *next = grow(g, g->conversions, &g->conversion_capacity,
                                    g->conversion_count + 1, sizeof *next);
    if (!next) return 0;
    g->conversions = next;
    g->conversions[g->conversion_count++] = (NvmShapeConversion){source, target, 0, 0};
    return 1;
}

int nvm_shape_checked_payload(NvmShapeGraph *g, NvmShapeId source, NvmShapeId target) {
    if (!nvm_shape_convert(g, source, target)) return 0;
    g->conversions[g->conversion_count - 1].checked_payload = 1;
    return 1;
}

int nvm_shape_alias_view(NvmShapeGraph *g, NvmShapeId source, NvmShapeId target) {
    if (!nvm_shape_convert(g, source, target)) return 0;
    g->conversions[g->conversion_count - 1].alias_view = 1;
    return 1;
}

static size_t shape_pair_slot(uint64_t key, size_t capacity) {
    key ^= key >> 30;
    key *= UINT64_C(0xbf58476d1ce4e5b9);
    key ^= key >> 27;
    key *= UINT64_C(0x94d049bb133111eb);
    key ^= key >> 31;
    return (size_t)key & (capacity - 1);
}

/* I index immutable insertion IDs. Later exact joins may leave equivalent
 * entries, but traversal resolves roots and never loses an alias or write. */
static int shape_pair_insert(NvmShapeGraph *g, NvmShapePairSet *set,
                             NvmShapeId source, NvmShapeId target) {
    uint64_t key = ((uint64_t)source << 32) | target;
    if (!set->capacity || set->count >= set->capacity / 2) {
        size_t capacity = set->capacity ? set->capacity * 2 : 64;
        if (capacity < set->capacity || capacity > SIZE_MAX / sizeof *set->keys) {
            fail(g, "I cannot grow shared-array shape facts"); return -1;
        }
        uint64_t *keys = calloc(capacity, sizeof *keys);
        if (!keys) { fail(g, "I cannot allocate shared-array shape facts"); return -1; }
        for (size_t i = 0; i < set->capacity; ++i) if (set->keys[i]) {
            size_t at = shape_pair_slot(set->keys[i], capacity);
            while (keys[at]) at = (at + 1) & (capacity - 1);
            keys[at] = set->keys[i];
        }
        free(set->keys); set->keys = keys; set->capacity = capacity;
    }
    size_t at = shape_pair_slot(key, set->capacity);
    while (set->keys[at] && set->keys[at] != key) at = (at + 1) & (set->capacity - 1);
    if (set->keys[at]) return 0;
    set->keys[at] = key; ++set->count;
    return 1;
}

int nvm_shape_array_alias(NvmShapeGraph *g, NvmShapeId caller, NvmShapeId callee) {
    caller = nvm_shape_root(g, caller); callee = nvm_shape_root(g, callee);
    if (!caller || !callee) return 0;
    if (caller == callee) return 1;
    int inserted = shape_pair_insert(g, &g->alias_pairs, caller, callee);
    if (inserted <= 0) return inserted == 0;
    NvmShapeConversion *next = grow(g, g->array_aliases, &g->array_alias_capacity,
                                    g->array_alias_count + 1, sizeof *next);
    if (!next) return 0;
    g->array_aliases = next;
    g->array_aliases[g->array_alias_count++] = (NvmShapeConversion){caller, callee, 0, 0};
    return 1;
}

int nvm_shape_array_write(NvmShapeGraph *g, NvmShapeId array, NvmShapeId value) {
    array = nvm_shape_root(g, array); value = nvm_shape_root(g, value);
    if (!array || !value) return 0;
    int inserted = shape_pair_insert(g, &g->write_pairs, array, value);
    if (inserted <= 0) return inserted == 0;
    NvmShapeConversion *next = grow(g, g->array_writes, &g->array_write_capacity,
                                    g->array_write_count + 1, sizeof *next);
    if (!next) return 0;
    g->array_writes = next;
    g->array_writes[g->array_write_count++] = (NvmShapeConversion){array, value, 0, 0};
    return nvm_shape_alias_view(g, value, nvm_shape_child(g, array, 0));
}

static int propagate_array_writes(NvmShapeGraph *g) {
    if (!g->array_write_count || !g->array_alias_count) return !g->error;
    /* I rebuild adjacency after exact joins. Propagation visits only aliases
     * of the written handle, including writes discovered during this pass. */
    size_t *heads = calloc(g->count, sizeof *heads);
    size_t *next = calloc(g->array_alias_count, sizeof *next);
    if (!heads || !next) {
        free(heads); free(next); return fail(g, "I cannot allocate shared-array write traversal");
    }
    for (size_t a = 0; a < g->array_alias_count && !g->error; ++a) {
        NvmShapeId target = nvm_shape_root(g, g->array_aliases[a].target);
        if (!target) break;
        next[a] = heads[target - 1]; heads[target - 1] = a + 1;
    }
    for (size_t i = 0; i < g->array_write_count && !g->error; ++i) {
        NvmShapeId array = nvm_shape_root(g, g->array_writes[i].source);
        NvmShapeId value = g->array_writes[i].target;
        if (!array) break;
        for (size_t a = heads[array - 1]; a && !g->error; a = next[a - 1])
            if (!nvm_shape_array_write(g, g->array_aliases[a - 1].source, value)) break;
    }
    free(heads); free(next);
    return !g->error;
}

typedef struct { NvmShapeId source, target; int exact, alias_view, optional_payload; } FlowPair;

int nvm_shape_array_read(NvmShapeGraph *g, NvmShapeId element, NvmShapeId result) {
    if (!nvm_shape_root(g, element) || !nvm_shape_root(g, result)) return 0;
    NvmShapeArrayRead *next = grow(g, g->array_reads, &g->array_read_capacity,
                                  g->array_read_count + 1, sizeof *next);
    if (!next) return 0;
    g->array_reads = next;
    g->array_reads[g->array_read_count++] = (NvmShapeArrayRead){element, result, 0};
    return 1;
}

static int solve_array_reads(NvmShapeGraph *g, int *changed) {
    for (size_t i = 0; i < g->array_read_count && !g->error; ++i) {
        NvmShapeArrayRead *read = &g->array_reads[i];
        if (read->resolved) continue;
        NvmShapeKind kind = nvm_shape_kind(g, read->element);
        if (kind == NVM_SHAPE_UNKNOWN &&
            nvm_shape_kind(g, read->result) == NVM_SHAPE_RECORD) {
            /* I retain a record consumer's container requirement without
             * equating its inferred fields with the stored record fields. */
            if (!nvm_shape_unify(g, read->element, nvm_shape_new(g, NVM_SHAPE_RECORD))) return 0;
            kind = NVM_SHAPE_RECORD;
        }
        if (kind == NVM_SHAPE_UNKNOWN) continue;
        if (kind == NVM_SHAPE_INT || kind == NVM_SHAPE_BOOL ||
            kind == NVM_SHAPE_FLOAT || kind == NVM_SHAPE_STRING || kind == NVM_SHAPE_FUNCTION || kind == NVM_SHAPE_U8 || kind == NVM_SHAPE_BSTRING) {
            NvmShapeId optional = nvm_shape_new(g, NVM_SHAPE_OPTIONAL);
            if (!optional ||
                !nvm_shape_unify(g, nvm_shape_child(g, optional, 0), read->element) ||
                !nvm_shape_convert(g, optional, read->result)) return 0;
        } else if (!nvm_shape_convert(g, read->element, read->result)) return 0;
        read->resolved = 1;
        *changed = 1;
    }
    return !g->error;
}

static int flow_kind(NvmShapeGraph *g, NvmShapeId target, NvmShapeKind kind, int *changed) {
    NvmShapeNode *node = &g->nodes[target - 1];
    for (size_t i = 0; i < node->count; ++i)
        if (!allows_edge(kind, node->edges[i].index))
            return fail(g, "I found incompatible projections during storage conversion");
    if (node->kind != kind) { node->kind = kind; node->conversion_kind = 1; *changed = 1; }
    return 1;
}

/* I index canonical flow pairs only during one traversal. No operation in
 * flow_one joins roots; the next conversion starts with a fresh index. */
typedef struct {
    FlowPair *entries;
    size_t count, capacity;
    int disabled;
    FlowPair local[16];
} FlowSeen;

static size_t flow_seen_slot(FlowPair pair, size_t capacity) {
    uint64_t key = ((uint64_t)pair.source << 32) | pair.target;
    key ^= (uint64_t)(uint32_t)pair.exact * UINT64_C(0x9e3779b97f4a7c15);
    key ^= (uint64_t)(uint32_t)pair.alias_view * UINT64_C(0xd6e8feb86659fd93);
    key ^= (uint64_t)(uint32_t)pair.optional_payload * UINT64_C(0xa0761d6478bd642f);
    return shape_pair_slot(key, capacity);
}

static int flow_pair_equal(FlowPair a, FlowPair b) {
    return a.source == b.source && a.target == b.target && a.exact == b.exact &&
           a.alias_view == b.alias_view && a.optional_payload == b.optional_payload;
}

/* I return one for a prior pair, zero for a new pair and minus one to use
 * the original scan. Optional index failure never poisons the shape graph. */
static int flow_seen_insert(FlowSeen *seen, FlowPair pair) {
    if (seen->disabled) return -1;
    if (!seen->capacity) {
        seen->entries = seen->local;
        seen->capacity = sizeof seen->local / sizeof seen->local[0];
    }
    size_t at = flow_seen_slot(pair, seen->capacity);
    while (seen->entries[at].source && !flow_pair_equal(seen->entries[at], pair))
        at = (at + 1) & (seen->capacity - 1);
    if (seen->entries[at].source) return 1;
    if (seen->count >= seen->capacity / 2) {
        size_t capacity = seen->capacity <= SIZE_MAX / 2 ? seen->capacity * 2 : 0;
        FlowPair *entries = capacity && capacity <= SIZE_MAX / sizeof *entries
            ? calloc(capacity, sizeof *entries) : NULL;
        if (!entries) {
            if (seen->entries != seen->local) free(seen->entries);
            seen->entries = NULL;
            seen->disabled = 1;
            return -1;
        }
        for (size_t i = 0; i < seen->capacity; ++i) if (seen->entries[i].source) {
            size_t slot = flow_seen_slot(seen->entries[i], capacity);
            while (entries[slot].source) slot = (slot + 1) & (capacity - 1);
            entries[slot] = seen->entries[i];
        }
        if (seen->entries != seen->local) free(seen->entries);
        seen->entries = entries;
        seen->capacity = capacity;
        at = flow_seen_slot(pair, capacity);
        while (entries[at].source) at = (at + 1) & (capacity - 1);
    }
    seen->entries[at] = pair;
    ++seen->count;
    return 0;
}

static int flow_one(NvmShapeGraph *g, NvmShapeConversion conversion, int *changed, int final) {
    size_t count = 0, capacity = 0, cursor = 0;
    FlowPair *queue = grow(g, NULL, &capacity, 1, sizeof *queue);
    if (!queue) return 0;
    NvmShapeId producer = conversion.source;
    if (conversion.checked_payload) {
        NvmShapeKind kind = nvm_shape_kind(g, producer);
        if (kind == NVM_SHAPE_UNKNOWN) { free(queue); return !g->error; }
        if (kind == NVM_SHAPE_OPTIONAL) producer = nvm_shape_child(g, producer, 0);
        if (nvm_shape_kind(g, producer) == NVM_SHAPE_VARIANT_RECORD &&
            nvm_shape_kind(g, conversion.target) == NVM_SHAPE_RECORD)
            producer = nvm_shape_child(g, producer, 0);
        if (nvm_shape_kind(g, producer) == NVM_SHAPE_VARIANT_PROVENANCE) {
            NvmShapeKind view = nvm_shape_kind(g, conversion.target);
            if (view == NVM_SHAPE_RECORD || view == NVM_SHAPE_ARRAY || view == NVM_SHAPE_MAP)
                producer = nvm_shape_child(g, producer, view == NVM_SHAPE_RECORD ? 0 : view == NVM_SHAPE_ARRAY ? 1 : 2);
        }
    }
    queue[count++] = (FlowPair){producer, conversion.target,
        conversion.checked_payload, conversion.alias_view, 0};
    FlowSeen visited = {0};
    while (cursor < count && !g->error) {
        FlowPair pair = queue[cursor++];
        NvmShapeId source = nvm_shape_root(g, pair.source), target = nvm_shape_root(g, pair.target);
        if (!source || !target) break;
        if (source == target) continue;
        int seen = flow_seen_insert(&visited, (FlowPair){source, target,
            pair.exact, pair.alias_view, pair.optional_payload});
        if (seen < 0) {
            seen = 0;
            for (size_t i = 0; i + 1 < cursor; ++i)
                if (nvm_shape_root(g, queue[i].source) == source &&
                    nvm_shape_root(g, queue[i].target) == target && queue[i].exact == pair.exact && queue[i].alias_view == pair.alias_view &&
                    queue[i].optional_payload == pair.optional_payload) seen = 1;
        }
        if (seen) continue;
        uint16_t tags = g->nodes[source - 1].value_tags;
        if (tags & ~g->nodes[target - 1].value_tags) {
            g->nodes[target - 1].value_tags |= tags;
            *changed = 1;
        }
        NvmShapeKind from = g->nodes[source - 1].kind, to = g->nodes[target - 1].kind;
        if (from == NVM_SHAPE_UNKNOWN) {
            if (final && (to == NVM_SHAPE_VARIANT_SCALAR || to == NVM_SHAPE_VARIANT_INT_ARRAY || to == NVM_SHAPE_VARIANT_RECORD)) {
                fail(g, to == NVM_SHAPE_VARIANT_RECORD ?
                    "I require proved producers for finite record variant storage" :
                    "I require proved scalar producers for variant scalar storage"); break;
            }
            continue;
        }
        if (to == NVM_SHAPE_UNKNOWN) {
            if (!flow_kind(g, target, from, changed)) break;
            to = from;
        }
        /* Shared record-array handles retain caller and callee views. A
         * tagged field can flow back into an exact scalar view because native
         * projection checks its tag before use; I retain the payload constraint
         * rather than rewriting the caller's constructor as optional storage. */
        if (pair.alias_view && from == NVM_SHAPE_OPTIONAL &&
            (to == NVM_SHAPE_STRING || to == NVM_SHAPE_INT || to == NVM_SHAPE_BOOL ||
             to == NVM_SHAPE_FLOAT || to == NVM_SHAPE_ARRAY || to == NVM_SHAPE_MAP ||
             to == NVM_SHAPE_FUNCTION || to == NVM_SHAPE_U8 || to == NVM_SHAPE_BSTRING)) {
            NvmShapeId payload = nvm_shape_child(g, source, 0);
            FlowPair *next = grow(g, queue, &capacity, count + 1, sizeof *queue);
            if (!next || !payload) break;
            queue = next; queue[count++] = (FlowPair){payload, target, 1, pair.alias_view, 0};
            continue;
        }
        if (!pair.exact && from == NVM_SHAPE_OPTIONAL &&
            (to == NVM_SHAPE_STRING || to == NVM_SHAPE_INT || to == NVM_SHAPE_BOOL ||
             to == NVM_SHAPE_FLOAT)) {
            if (!g->nodes[target - 1].conversion_kind) {
                snprintf(g->error_detail, sizeof g->error_detail,
                         "I cannot widen an exactly constrained %s destination at nodes %u/%u (conversion %u/%u)",
                         kind_name(to), source, target, conversion.source, conversion.target);
                fail(g, g->error_detail); break;
            }
            /* I widen only inferred destination storage. Its old scalar kind
             * belongs to a fresh payload, never to the wrapper itself. */
            if (!flow_kind(g, target, NVM_SHAPE_OPTIONAL, changed)) break;
            NvmShapeId payload = nvm_shape_child(g, target, 0);
            if (!payload || !flow_kind(g, payload, to, changed)) break;
            to = NVM_SHAPE_OPTIONAL;
        }
        /* A constructor-proved record member uses its existing tagged native
         * snapshot. I do not box records into other optional destinations. */
        if (!pair.exact && from == NVM_SHAPE_RECORD && to == NVM_SHAPE_OPTIONAL) {
            NvmShapeId payload = nvm_shape_lookup(g, target, 0);
            if (payload && nvm_shape_kind(g, payload) == NVM_SHAPE_VARIANT_RECORD) {
                FlowPair *next = grow(g, queue, &capacity, count + 1, sizeof *queue);
                if (!next) break;
                queue = next; queue[count++] = (FlowPair){source, payload, 1, pair.alias_view, 0};
                continue;
            }
        }
        /* I retain a present field's payload when a checked shared-record
         * view boxes it, including below an optional ancestor. Exact storage
         * outside that alias view still forbids this injection. */
        if ((!pair.exact || pair.alias_view) && (from == NVM_SHAPE_STRING || from == NVM_SHAPE_INT ||
                            from == NVM_SHAPE_BOOL || from == NVM_SHAPE_FLOAT || from == NVM_SHAPE_ARRAY ||
                            from == NVM_SHAPE_MAP || from == NVM_SHAPE_FUNCTION || from == NVM_SHAPE_U8 || from == NVM_SHAPE_BSTRING) && to == NVM_SHAPE_OPTIONAL) {
            NvmShapeId payload = nvm_shape_child(g, target, 0);
            FlowPair *next = grow(g, queue, &capacity, count + 1, sizeof *queue);
            if (!next || !payload) break;
            queue = next; queue[count++] = (FlowPair){source, payload, 1, pair.alias_view, 0};
            continue;
        }
        /* I widen an inferred boxed payload to its producer's finite set.
         * A nested projection can first acquire INT from a sibling arm;
         * that is destination storage, not an exact scalar constraint.
         * Bare scalars, array elements and exact payloads remain exact. */
        if (pair.optional_payload && g->nodes[target - 1].conversion_kind &&
            from == NVM_SHAPE_VARIANT_SCALAR &&
            (to == NVM_SHAPE_INT || to == NVM_SHAPE_BOOL || to == NVM_SHAPE_FLOAT ||
             to == NVM_SHAPE_STRING || to == NVM_SHAPE_U8)) {
            if (!flow_kind(g, target, from, changed)) break;
            to = from;
        }
        /* A finite record/scalar producer can widen finite scalar storage;
         * neither side is an exact scalar or an unconstrained boxed value. */
        if (from == NVM_SHAPE_VARIANT_RECORD && (to == NVM_SHAPE_VARIANT_SCALAR || to == NVM_SHAPE_VARIANT_INT_ARRAY)) {
            if (!flow_kind(g, target, NVM_SHAPE_VARIANT_RECORD, changed)) break;
            to = NVM_SHAPE_VARIANT_RECORD;
        }
        /* An explicitly declared union destination accepts either exact
         * numeric member without changing the producer or OPTIONAL itself. */
        if (to == NVM_SHAPE_NUMERIC &&
            (from == NVM_SHAPE_INT || from == NVM_SHAPE_FLOAT)) continue;
        /* Only an explicitly seeded variant payload set accepts these
         * exact scalar producers. I do not change their source constraints. */
        if (to == NVM_SHAPE_VARIANT_SCALAR &&
            (from == NVM_SHAPE_INT || from == NVM_SHAPE_BOOL ||
             from == NVM_SHAPE_FLOAT || from == NVM_SHAPE_STRING || from == NVM_SHAPE_U8)) continue;
        /* I admit only a proved integer-array member, not any heap handle.
         * I wait for late element resolution without binding the producer. */
        if (to == NVM_SHAPE_VARIANT_INT_ARRAY) {
            if (from == NVM_SHAPE_INT || from == NVM_SHAPE_BOOL ||
                from == NVM_SHAPE_FLOAT || from == NVM_SHAPE_STRING || from == NVM_SHAPE_U8 ||
                from == NVM_SHAPE_VARIANT_SCALAR) continue;
            if (from == NVM_SHAPE_ARRAY) {
                NvmShapeId element = nvm_shape_lookup(g, source, 0);
                NvmShapeKind member = element ? nvm_shape_kind(g, element) : NVM_SHAPE_UNKNOWN;
                if (member == NVM_SHAPE_INT) continue;
                if (member == NVM_SHAPE_UNKNOWN && !final) continue;
                fail(g, "I require an exact integer element for variant array storage"); break;
            }
        }
        /* I keep callable provenance distinct from physical payload layout.
         * Only copied literal targets populate its callable set. Containers
         * retain separate record and array graphs; scalar tags were copied
         * above and do not become executable identities. */
        if (to == NVM_SHAPE_VARIANT_PROVENANCE && from != NVM_SHAPE_VARIANT_PROVENANCE) {
            if (from == NVM_SHAPE_FUNCTION) {
                NvmShapeNode *producer_node = &g->nodes[source - 1];
                for (size_t i = 0; i < producer_node->function_count && !g->error; ++i)
                    function_add(g, &g->nodes[target - 1], producer_node->functions[i], changed);
                continue;
            }
            if (from == NVM_SHAPE_RECORD || from == NVM_SHAPE_ARRAY || from == NVM_SHAPE_MAP) {
                NvmShapeId member = nvm_shape_child(g, target, from == NVM_SHAPE_RECORD ? 0 : from == NVM_SHAPE_ARRAY ? 1 : 2);
                FlowPair *next = grow(g, queue, &capacity, count + 1, sizeof *queue);
                if (!next || !member) break;
                queue = next; queue[count++] = (FlowPair){source, member, pair.exact, pair.alias_view, 0};
                continue;
            }
            continue;
        }
        if (to == NVM_SHAPE_VARIANT_RECORD) {
            if (from == NVM_SHAPE_ARRAY) {
                NvmShapeId element = nvm_shape_lookup(g, source, 0);
                NvmShapeKind member = element ? nvm_shape_kind(g, element) : NVM_SHAPE_UNKNOWN;
                if (member == NVM_SHAPE_INT) continue;
                if (member == NVM_SHAPE_UNKNOWN && !final) continue;
                fail(g, "I require an exact integer element for finite record/array storage"); break;
            }
            if (from == NVM_SHAPE_VARIANT_INT_ARRAY || from == NVM_SHAPE_VARIANT_SCALAR || from == NVM_SHAPE_INT ||
                from == NVM_SHAPE_BOOL || from == NVM_SHAPE_FLOAT ||
                from == NVM_SHAPE_STRING || from == NVM_SHAPE_U8) continue;
            if (from == NVM_SHAPE_RECORD) {
                NvmShapeId member = nvm_shape_child(g, target, 0);
                FlowPair *next = grow(g, queue, &capacity, count + 1, sizeof *queue);
                if (!next || !member) break;
                queue = next; queue[count++] = (FlowPair){source, member, pair.exact, pair.alias_view, 0};
                continue;
            }
        }
        if (from != to) {
            snprintf(g->error_detail, sizeof g->error_detail,
                     "I cannot convert aggregate storage %s to %s at nodes %u/%u",
                     kind_name(from), kind_name(to), source, target);
            fail(g, g->error_detail); break;
        }
        if (from == NVM_SHAPE_ARRAY && !nvm_shape_array_alias(g, source, target)) break;
        if (from == NVM_SHAPE_FUNCTION || from == NVM_SHAPE_VARIANT_PROVENANCE) {
            NvmShapeNode *producer = &g->nodes[source - 1], *storage = &g->nodes[target - 1];
            for (size_t i = 0; i < producer->function_count && !g->error; ++i)
                function_add(g, storage, producer->functions[i], changed);
        }
        size_t edges = g->nodes[source - 1].count;
        for (size_t i = 0; i < edges && !g->error; ++i) {
            ShapeEdge edge = g->nodes[source - 1].edges[i];
            NvmShapeId child_source = nvm_shape_root(g, edge.child);
            NvmShapeId child_target = nvm_shape_lookup(g, target, edge.index);
            if (!child_target && !g->error) {
                /* I preserve cycles and sharing when creating missing target
                 * edges, without equating an existing destination view. */
                NvmShapeKind child_kind = nvm_shape_kind(g, child_source);
                /* A producer may already refer to the receiving storage.
                 * I preserve that explicit back edge instead of recursively
                 * cloning the destination as it acquires this very field. */
                if (child_source == nvm_shape_root(g, conversion.target) &&
                    (child_kind == NVM_SHAPE_RECORD || child_kind == NVM_SHAPE_ARRAY ||
                     child_kind == NVM_SHAPE_MAP || child_kind == NVM_SHAPE_OPTIONAL ||
                     child_kind == NVM_SHAPE_VARIANT_RECORD || child_kind == NVM_SHAPE_VARIANT_PROVENANCE))
                    child_target = child_source;
                for (size_t j = 0; !child_target && j < cursor; ++j)
                    if ((child_kind == NVM_SHAPE_RECORD || child_kind == NVM_SHAPE_ARRAY ||
                         child_kind == NVM_SHAPE_MAP || child_kind == NVM_SHAPE_OPTIONAL ||
                         child_kind == NVM_SHAPE_VARIANT_RECORD || child_kind == NVM_SHAPE_VARIANT_PROVENANCE) &&
                        nvm_shape_root(g, queue[j].source) == child_source &&
                        nvm_shape_kind(g, queue[j].target) == child_kind) {
                        child_target = nvm_shape_root(g, queue[j].target); break;
                    }
                if (!child_target) child_target = nvm_shape_new(g, NVM_SHAPE_UNKNOWN);
                if (!child_target) break;
                NvmShapeNode *node = &g->nodes[target - 1];
                ShapeEdge *next = grow(g, node->edges, &node->capacity, node->count + 1, sizeof *next);
                if (!next) break;
                node->edges = next; node->edges[node->count++] = (ShapeEdge){edge.index, child_target};
                *changed = 1;
            }
            FlowPair *next = grow(g, queue, &capacity, count + 1, sizeof *queue);
            if (!next) break;
            queue = next;
            /* Record arrays nested inside copied records still share their
             * element handles. Their projections retain checked field views. */
            queue[count++] = (FlowPair){child_source, child_target,
                pair.exact || from == NVM_SHAPE_OPTIONAL || from == NVM_SHAPE_MAP,
                pair.alias_view || (from == NVM_SHAPE_ARRAY &&
                    nvm_shape_kind(g, child_source) == NVM_SHAPE_RECORD),
                from == NVM_SHAPE_OPTIONAL};
        }
    }
    if (visited.entries != visited.local) free(visited.entries);
    free(queue);
    return !g->error;
}

int nvm_shape_solve_conversions(NvmShapeGraph *g) {
    int changed;
    do {
        changed = 0;
        size_t prior_writes = g->array_write_count, prior_aliases = g->array_alias_count;
        if (!solve_array_reads(g, &changed)) return 0;
        for (size_t i = 0; i < g->conversion_count && !g->error; ++i)
            if (!flow_one(g, g->conversions[i], &changed, 0)) return 0;
        if (!propagate_array_writes(g)) return 0;
        if (prior_writes != g->array_write_count || prior_aliases != g->array_alias_count) changed = 1;
    } while (changed && !g->error);
    /* Unknown sources may resolve on a later conversion pass. Only after
     * convergence do I require evidence for explicit scalar-set injection.
     * Missing record edges never enter this worklist and remain unconstrained. */
    for (size_t i = 0; i < g->conversion_count && !g->error; ++i)
        if (!flow_one(g, g->conversions[i], &changed, 1)) return 0;
    return !g->error;
}
