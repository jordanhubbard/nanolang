#ifndef NANOISA_AFFINE_STATE_H
#define NANOISA_AFFINE_STATE_H
#include "ownership_contracts.h"
#include "reference_places.h"

/* I check local-normalized transitions, not bytecode/stack/CFG execution.
 * My opaque state owns its facts; failed transitions leave it unchanged.
 * Reference slots are verifier identities, not runtime pointers. Entry
 * reference parameters occupy their corresponding local-numbered slots.
 * I retain scalar, complete-record, exact union and typed-array declarations. Joins compare clones
 * of one analysis; symbolic invocation 1 does not prove caller alias facts. */
typedef struct NvmAffineState NvmAffineState;
NvmAffineState *nvm_affine_state_create(const NvmModule *module,
                                       uint32_t function, uint32_t references);
NvmAffineState *nvm_affine_state_clone(const NvmAffineState *state);
/* I derive an arm activation from its lexical state and retained signature.
 * Parameters occupy fresh activation slots; earlier resource places cannot be
 * read or reinitialized through captures. Failure preserves the lexical state.
 * These local transitions do not establish bytecode or runtime admission. */
NvmAffineState *nvm_affine_handler_enter(const NvmAffineState *state,
                                         uint32_t key_idx,uint16_t first);
bool nvm_affine_can_suspend(const NvmAffineState *state);
void nvm_affine_state_free(NvmAffineState *state);
/* I expose the declaration boundary for consumers lacking union transfers. */
bool nvm_affine_has_complete_unions(const NvmAffineState *state);
/* I retain exact element facts for local transitions; bytecode admission is separate. */
bool nvm_affine_has_array_types(const NvmAffineState *state);
bool nvm_affine_state_equal(const NvmAffineState *a, const NvmAffineState *b);
/* I intersect copyable initialization and merge selected variants. Live
 * resource obligations remain exact; refusal leaves destination unchanged. */
bool nvm_affine_state_meet_initialization(NvmAffineState *destination,
                                          const NvmAffineState *incoming,bool *changed);
bool nvm_affine_scalar_define(NvmAffineState *state, uint16_t local);
/* I keep retainable STRING operations separate from numeric scalar APIs. */
bool nvm_affine_string_define(NvmAffineState *state, uint16_t local);
bool nvm_affine_string_field(const NvmAffineState *state, uint16_t local,
                              uint16_t field, uint8_t *tag);
bool nvm_affine_move(NvmAffineState *state, uint16_t source, uint16_t destination);
bool nvm_affine_pack(NvmAffineState *state, uint16_t destination,
                      const uint16_t *fields, uint16_t count);
bool nvm_affine_unpack(NvmAffineState *state, uint16_t source,
                        const uint16_t *fields, uint16_t count);
bool nvm_affine_owner_access(const NvmAffineState *state, uint16_t root,
                              const uint16_t *path, uint16_t count, bool write);
bool nvm_affine_region_begin(NvmAffineState *state);
bool nvm_affine_region_end(NvmAffineState *state);
bool nvm_affine_borrow(NvmAffineState *state, uint32_t reference,
                        uint16_t root, const uint16_t *path, uint16_t count,
                        NvmReferenceMode mode);
bool nvm_affine_reborrow(NvmAffineState *state, uint32_t reference,
                          uint32_t parent, NvmReferenceMode mode);
bool nvm_affine_reference_access(const NvmAffineState *state, uint32_t reference,
                                  uint16_t field, bool write);
bool nvm_affine_reference_field(const NvmAffineState *state, uint32_t reference,
                                  uint16_t field, bool write, uint8_t *tag);
/* I inspect obligations without changing them. An owned result must have the
 * exact declared type; UINT16_MAX means no returned local. All other live
 * resource locals and all nested call regions prevent exit. */
bool nvm_affine_can_exit(const NvmAffineState *state, uint16_t result);
/* I expose only checked live-local declarations and permitted scalar field
 * observations to the bytecode analysis; callers cannot mutate my facts. */
bool nvm_affine_local_info(const NvmAffineState *state, uint16_t local,
                            uint8_t *tag, uint8_t *mode);
bool nvm_affine_scalar_field(const NvmAffineState *state, uint16_t local,
                              uint16_t field, uint8_t *tag);
bool nvm_affine_can_exit_scalar(const NvmAffineState *state, uint8_t tag);
typedef struct { uint8_t tag; uint32_t layout; } NvmAffineType;
bool nvm_affine_types_equal(const NvmAffineState *,NvmAffineType,NvmAffineType);
bool nvm_affine_array_define(NvmAffineState *,uint16_t local,uint32_t element);
/* I resolve exact array facts without changing outputs on failure. A bare tag
 * resolves only when every matching element row describes the same type. */
bool nvm_affine_array_element(const NvmAffineState *,NvmAffineType,NvmAffineType *);
bool nvm_affine_array_type(const NvmAffineState *,NvmAffineType,NvmAffineType *);
bool nvm_affine_array_tag_type(const NvmAffineState *,uint8_t,NvmAffineType *);
bool nvm_affine_can_resume(const NvmAffineState *state,NvmAffineType result);
#define NVM_AFFINE_UNKNOWN_VARIANT UINT16_MAX
/* These transfer APIs exchange an exact owned-value token with the bytecode stack.
 * The stack analysis must prohibit duplication, loss and incompatible joins. */
/* I require explicit transfer tokens for resource records and resource unions.
 * Complete ordinary records retain exact layout identity while copying. */
bool nvm_affine_type_is_owned(const NvmAffineState *state,NvmAffineType type);
bool nvm_affine_record_is_copyable(const NvmAffineState *state,uint32_t layout);
bool nvm_affine_record_define(NvmAffineState *state,uint16_t local,uint32_t layout);
bool nvm_affine_owned_local_fields(const NvmAffineState *state,uint16_t local,
    NvmAffineType *fields,uint16_t capacity,uint16_t *count);
bool nvm_affine_take_local(NvmAffineState *state, uint16_t local, NvmAffineType *type);
bool nvm_affine_put_local(NvmAffineState *state, uint16_t local, NvmAffineType type);
bool nvm_affine_local_type(const NvmAffineState *state, uint16_t local, NvmAffineType *type);
bool nvm_affine_record_fields(const NvmAffineState *state, uint32_t layout,
                               NvmAffineType *fields, uint16_t capacity, uint16_t *count);
/* I keep concrete union identity separate from its path-local selected arm.
 * Define is copyable-only; resource construction uses union_pack. */
bool nvm_affine_union_define(NvmAffineState *state,uint16_t local,
                              uint32_t layout,uint16_t variant);
/* I transfer a complete selected payload atomically. Unpack requires a
 * proven variant; owned children move, scalar children copy. The general
 * record pack/unpack APIs never flatten a union's concatenated variants. */
bool nvm_affine_union_pack(NvmAffineState *state,uint16_t destination,uint16_t variant,
                            const uint16_t *fields,uint16_t count);
bool nvm_affine_union_unpack(NvmAffineState *state,uint16_t source,uint16_t variant,
                              const uint16_t *fields,uint16_t count);
bool nvm_affine_union_refine(NvmAffineState *state,uint16_t local,uint16_t variant);
bool nvm_affine_union_variant(const NvmAffineState *state,uint16_t local,
                               uint16_t *variant);
bool nvm_affine_union_fields(const NvmAffineState *state,uint32_t layout,
                              uint16_t variant,NvmAffineType *fields,
                              uint16_t capacity,uint16_t *count);
bool nvm_affine_can_exit_type(const NvmAffineState *state, NvmAffineType type);
#define NVM_AFFINE_MAX_PARAMETERS 8u
/* I substitute checked caller places into a fresh bounded helper.
 * I copy its path, preserve caller facts and refuse conflicting live children.
 * Bound parameter value locals are non-authoritative; only reference access
 * can use them. This API alone does not admit runtime calls. */
bool nvm_affine_bind_caller(NvmAffineState *callee,const NvmAffineState *caller,
                             uint32_t reference);
bool nvm_affine_parameter_at(const NvmAffineState *state,uint16_t parameter,
                               NvmAffineType *type,NvmReferenceMode *mode);
#define NVM_AFFINE_MAX_RESULT_DEPTH 32u
#define NVM_AFFINE_MAX_RESULT_FIELDS 256u
/* I inspect an exact mode-zero scalar, void, record/union or typed-array result.
 * Nested record results contain bounded complete trees with consistent resource
 * authority and INT/BOOL/U8/STRING leaves; FLOAT fields stay refused;
 * scalar/VOID and existing scalar-leaf queries add no allocations.
 * I require matching function count/tag and leave both outputs unchanged on refusal.
 * This declaration query alone grants no executable return authority. */
bool nvm_affine_value_result(const NvmAffineState *state,NvmAffineType *type,
                              uint16_t *field_count);
/* I inspect zero through eight mode-zero scalar/record/resource parameters.
 * Executable graph and result eligibility are separate checks. */
bool nvm_affine_check_references(const NvmAffineState *callee,const NvmAffineState *caller,
                                 uint32_t reference);
bool nvm_affine_call_parameters(const NvmAffineState *s,NvmAffineType *types,
                                 NvmReferenceMode *modes,uint16_t capacity,uint16_t *count);
bool nvm_affine_value_parameters(const NvmAffineState *state,
                                  NvmAffineType *types,uint16_t capacity,uint16_t *count);
/* I inspect a bounded mode-zero value signature with at least one owner.
 * Refusal leaves the output array/count unchanged. */
bool nvm_affine_consuming_parameters(const NvmAffineState *state,
                                      NvmAffineType *types,uint16_t capacity,uint16_t *count);
/* I retain the exact single-owner query for callers needing that shape. */
bool nvm_affine_owned_parameter_type(const NvmAffineState *state,NvmAffineType *type);
bool nvm_affine_parameter_type(const NvmAffineState *state,NvmAffineType *type,
                                 NvmReferenceMode *mode);
#endif
