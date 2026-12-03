#include "list_AuditPoint.h"
#include <assert.h>
int main(void) {
    List_AuditPoint *items = nl_list_AuditPoint_with_capacity(8);
    assert(nl_list_AuditPoint_is_empty(items));
    assert(nl_list_AuditPoint_capacity(items) >= 8);
    nl_list_AuditPoint_push(items, (AuditPoint){42});
    assert(!nl_list_AuditPoint_is_empty(items));
    assert(nl_list_AuditPoint_get(items, 0).value == 42);
    nl_list_AuditPoint_free(items);
    return 0;
}
