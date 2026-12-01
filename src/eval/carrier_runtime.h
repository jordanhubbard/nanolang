#ifndef NANO_EVAL_CARRIER_RUNTIME_H
#define NANO_EVAL_CARRIER_RUNTIME_H
#include "carrier_values.h"

/* I keep qualification explicit until every runtime/host/GC root is adapted. */
bool env_carrier_enable(Environment *env);
/* I can qualify STRING references without owning aggregate storage. */
bool env_carrier_enable_strings(Environment *env);
bool env_carrier_enabled(const Environment *env);
static inline bool env_carrier_scopes_enabled(const Environment *env) {
    return env && env->carrier_session;
}
void env_carrier_enter(Environment *env);
void env_carrier_leave(Environment *env);
void env_carrier_leave_value(Environment *env, Value result, bool record_list);
/* My private collector requires complete valid external roots supplied by its
 * qualification caller. I do not enable collection through ordinary creation. */
bool env_carrier_enable_collection(Environment *env, const NlCarrierRef *host_roots, size_t count);
/* My caller explicitly owns these valid physical roots. I keep their reachable
 * children live during collection and hand off new owned descendants at the
 * external C-call return. Replacement failure preserves the old declaration.
 * Every payload in the declared graph must be caller-owned at declaration;
 * checked interpreter writes may add owned descendants during the call.
 * I reject declaration during calls or graph walks. I require the caller to
 * withdraw roots before freeing or replacing their physical storage.
 * Borrow-only collection roots grant no such transfer. */
bool env_carrier_set_call_roots(Environment *env, const NlCarrierRef *roots, size_t count);
bool env_carrier_collect(Environment *env);
/* My nested automatic headroom is the last retained live heap, clamped16..64.
 * Explicit walks, first/shallow/host roots and failed-walk recovery stay full. */
bool env_carrier_auto_collect(Environment *env);
void env_carrier_hold(Environment *env, NlCarrierRef value);
void env_carrier_edges(Environment *env, Value owner, const NlCarrierRef *edges, size_t count);
typedef struct { size_t roots, strings; } NlCarrierScopeMark;
typedef struct { size_t registered, released, exported, live; } NlCarrierStringStats;
NlCarrierScopeMark env_carrier_root_mark(Environment *env);
void env_carrier_root_reset(Environment *env, NlCarrierScopeMark mark);
/* I accept only a fresh evaluator-owned STRING reference, never a borrowed read. */
void env_carrier_track_string(Environment *env, Value value);
void env_carrier_borrow_string(Environment *env, Value value);
/* A binding gains its own reference; the temporary remains scoped. */
bool env_carrier_retain_string(Environment *env, Value value);
/* I replace only a carrier-owned record's STRING field, acquiring its own
 * reference before retiring the previous field. Other stores stay unchanged. */
bool env_carrier_store_string_field(Environment *env, Value owner, int field, Value value);
NlCarrierStringStats env_carrier_string_stats(const Environment *env);
NlCarrierStringStats env_carrier_last_string_stats(void);
void env_carrier_track(Environment *env, Value value, bool fresh_record_copies);
void env_carrier_track_binding(Environment *env, Value value);
void env_carrier_track_list(Environment *env, DynArray *list);
void env_carrier_track_legacy_list(Environment *env, List_int *list);
void env_carrier_track_scalar_list(Environment *env, List_int *list);
void env_carrier_consume_legacy_list(Environment *env, List_int *list);
bool env_carrier_begin_list_borrow(Environment *env, NlCarrierRef list);
size_t env_carrier_consumed_count(const Environment *env);
size_t env_carrier_consumed_capacity(const Environment *env);
bool env_carrier_owns(Environment *env, Value value);
void env_carrier_export(Environment *env, Value value, bool record_list);
void env_carrier_export_call(Environment *env, Value value, bool record_list, bool result_owned);
void env_carrier_close(Environment *env);
NlCarrierHeapStats env_carrier_stats(const Environment *env);
NlCarrierHeapStats env_carrier_last_retired_stats(void);
size_t env_carrier_retired_sessions(void);
#endif
