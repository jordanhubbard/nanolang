#ifndef NL_SERVICE_SHADOWS_H
#define NL_SERVICE_SHADOWS_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "../nanoisa/websocket_host_grant.h"

/* I accept independently emitted bytes, never frontend facts. Callers retain
 * immutable storage until return and select the complete required suite.
 * This supervisor is serialized and is not a security sandbox. */
typedef struct {
    const uint8_t *bytes;
    size_t size;
    const char *origin, *name;
} NlServiceShadow;
typedef enum {
    NL_SERVICE_SHADOW_OK, NL_SERVICE_SHADOW_INVALID, NL_SERVICE_SHADOW_DENIED,
    NL_SERVICE_SHADOW_FAILED, NL_SERVICE_SHADOW_TIMEOUT, NL_SERVICE_SHADOW_SYSTEM
} NlServiceShadowStatus;
typedef struct {
    NlServiceShadowStatus status;
    size_t completed;
} NlServiceShadowReport;
#ifdef _WIN32
/* I return -1 in the ordinary driver and a process exit code in my worker. */
int nl_service_shadow_worker(void);
#endif
/* I create log_path exclusively, mode 0600, within the caller's private staging
 * directory. Existing paths are never replaced. The caller owns log cleanup.
 * Names and origins are hex encoded in durable selection/start/done records.
 * One 10-second default deadline covers the entire suite; the shared bounded
 * NANO_SHADOW_TIMEOUT_SECONDS override applies. A grant is never persisted. */
NlServiceShadowReport nl_service_run_shadows(const NlServiceShadow *, size_t,
    bool allow_temporary_files, const char *log_path);
/* Catalog 1 selects File; catalog 2 selects TCP. The selected public consumer
 * independently checks every module; the boolean grants only this catalog. */
NlServiceShadowReport nl_service_run_catalog_shadows(const NlServiceShadow *, size_t,
    unsigned catalog, bool allowed, const char *log_path);
/* I authorize each declared mixed instance independently, then create a fresh
 * grant in the supervised child for each selected shadow. */
NlServiceShadowReport nl_service_run_mixed_shadows(const NlServiceShadow *,size_t,
    bool allow_temporary_files,bool allow_tcp_connections,const char *log_path);
NlServiceShadowReport nl_service_run_mixed_config_shadows(const NlServiceShadow *,size_t,
    bool allow_temporary_files,bool allow_tcp_connections,const NvmWebSocketHostPolicy *,const char *log_path);
/* I create a fresh copied WebSocket policy in each supervised child execution.
 * NULL policy refuses a nonempty suite; an explicit denied policy can test
 * rights errors without granting network or DNS authority. */
NlServiceShadowReport nl_service_run_websocket_shadows(const NlServiceShadow *,size_t,
    const NvmWebSocketHostPolicy *,const char *log_path);
#endif
