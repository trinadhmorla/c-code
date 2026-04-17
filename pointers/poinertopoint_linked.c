#include <stdio.h>
#include <stdlib.h>

typedef struct Node {
    int          val;
    struct Node *next;
} Node;

Node *new_node(int v) {
    Node *n = malloc(sizeof(Node));
    n->val  = v;
    n->next = NULL;
    return n;
}

// Insert at head — must modify caller's head pointer
void insert_head(Node **head, int v) {
    Node *n  = new_node(v);
    n->next  = *head;   // new node points at old head
    *head    = n;       // caller's head now points at new node
}

// Delete by value — ** lets us re-link without a "prev" pointer
void delete_val(Node **head, int v) {
    Node **cur = head;
    while (*cur) {
        if ((*cur)->val == v) {
            Node *tmp = *cur;
            *cur = (*cur)->next;  // re-link through the pointer
            free(tmp);
            return;
        }
        cur = &(*cur)->next;  // advance: cur now holds address of next field
    }
}

// Reverse in-place — pure pointer manipulation
void reverse(Node **head) {
    Node *prev = NULL;
    Node *cur  = *head;
    while (cur) {
        Node *nxt  = cur->next;
        cur->next  = prev;
        prev       = cur;
        cur        = nxt;
    }
    *head = prev;
}

void print_list(Node *head) {
    while (head) { printf("%d → ", head->val); head = head->next; }
    printf("NULL\n");
}

void free_list(Node **head) {
    while (*head) {
        Node *tmp = *head;
        *head = (*head)->next;
        free(tmp);
    }
}

int main(void) {
    Node *head = NULL;

    insert_head(&head, 3);
    insert_head(&head, 2);
    insert_head(&head, 1);
    print_list(head);         // 1 → 2 → 3 → NULL

    delete_val(&head, 2);
    print_list(head);         // 1 → 3 → NULL

    reverse(&head);
    print_list(head);         // 3 → 1 → NULL

    free_list(&head);
    printf("head after free: %p\n", (void *)head); // (nil)

    return 0;
}
