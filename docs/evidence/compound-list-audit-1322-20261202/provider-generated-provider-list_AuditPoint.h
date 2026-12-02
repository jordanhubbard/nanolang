#ifndef LIST_AUDITPOINT_H
#define LIST_AUDITPOINT_H

#include <stdint.h>
#include <stdbool.h>

/* Dynamic list of AuditPoint */
/* Guard typedef to prevent redefinition warnings */
#ifndef DEFINED_List_AuditPoint
#define DEFINED_List_AuditPoint
typedef struct List_AuditPoint {
    AuditPoint *data;      /* Array of elements */
    int length;                       /* Current number of elements */
    int capacity;                     /* Allocated capacity */
} List_AuditPoint;
#endif

/* Create a new empty list */
List_AuditPoint* nl_list_AuditPoint_new(void);

/* Create a new list with specified initial capacity */
List_AuditPoint* nl_list_AuditPoint_with_capacity(int capacity);

/* Append an element to the end of the list */
void nl_list_AuditPoint_push(List_AuditPoint *list, AuditPoint value);

/* Remove and return the last element */
AuditPoint nl_list_AuditPoint_pop(List_AuditPoint *list);

/* Insert an element at the specified index */
void nl_list_AuditPoint_insert(List_AuditPoint *list, int index, AuditPoint value);

/* Remove and return the element at the specified index */
AuditPoint nl_list_AuditPoint_remove(List_AuditPoint *list, int index);

/* Set the value at the specified index */
void nl_list_AuditPoint_set(List_AuditPoint *list, int index, AuditPoint value);

/* Get the value at the specified index */
AuditPoint nl_list_AuditPoint_get(List_AuditPoint *list, int index);

/* Clear all elements from the list */
void nl_list_AuditPoint_clear(List_AuditPoint *list);

/* Get the current length of the list */
int nl_list_AuditPoint_length(List_AuditPoint *list);

/* Get the current capacity of the list */
int nl_list_AuditPoint_capacity(List_AuditPoint *list);

/* Check if the list is empty */
bool nl_list_AuditPoint_is_empty(List_AuditPoint *list);

/* Free the list and all its resources */
void nl_list_AuditPoint_free(List_AuditPoint *list);

#endif /* LIST_AUDITPOINT_H */
