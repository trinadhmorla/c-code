#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Generic swap — works for ANY type
void swap(void *a, void *b, size_t size) {
    // Cannot dereference void* — must use byte copies
    char tmp[256];  // enough for any scalar
    memcpy(tmp, a,   size);
    memcpy(a,   b,   size);
    memcpy(b,   tmp, size);
}

// Generic stack using void*
#define STACK_MAX 64
typedef struct {
    void  *data[STACK_MAX];  // stores pointers (to anything)
    int    top;
} Stack;

void  stack_push(Stack *s, void *item) { s->data[s->top++] = item; }
void *stack_pop (Stack *s)             { return s->data[--s->top]; }

int main(void) {
    // void* arithmetic is ILLEGAL in standard C
    // (GCC allows it as extension, treating void as size 1)
    // Always cast first:

    void *p = malloc(10 * sizeof(int));
    int  *ip = (int *)p;
    ip[3] = 42;
    printf("ip[3] = %d\n", ip[3]);  // 42

    // Swap integers
    int a = 10, b = 20;
    swap(&a, &b, sizeof(int));
    printf("a=%d b=%d\n", a, b);   // a=20 b=10

    // Swap doubles
    double x = 3.14, y = 2.71;
    swap(&x, &y, sizeof(double));
    printf("x=%.2f y=%.2f\n", x, y);  // x=2.71 y=3.14

    // Swap structs
    typedef struct { int x, y; } Point;
    Point p1 = {1, 2}, p2 = {9, 8};
    swap(&p1, &p2, sizeof(Point));
    printf("p1=(%d,%d) p2=(%d,%d)\n", p1.x,p1.y, p2.x,p2.y);
    // p1=(9,8) p2=(1,2)

    // Generic stack
    Stack s = {.top = 0};
    int   vals[] = {10, 20, 30};
    for (int i = 0; i < 3; i++) stack_push(&s, &vals[i]);

    int *v;
    while (s.top > 0) {
        v = stack_pop(&s);
        printf("popped: %d\n", *v);   // 30, 20, 10
    }

    free(p);
    return 0;
}
