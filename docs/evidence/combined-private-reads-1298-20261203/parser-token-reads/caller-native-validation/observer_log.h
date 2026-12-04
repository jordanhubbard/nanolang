#ifndef NQ_OBSERVER_LOG_H
#define NQ_OBSERVER_LOG_H
#include "nanolang.h"
void nq_identifier(const ASTNode *node, Environment *env, const Symbol *symbol);
void nq_field(const ASTNode *node, Environment *env, const char *name,
              const StructDef *record, int index);
void nq_complete(void);
#endif
