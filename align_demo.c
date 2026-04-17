#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

/* =========================
   ALIGNMENT MACROS
   ========================= */

#define ALIGN_UP(x, a)    (((x) + ((a) - 1)) & ~((a) - 1))
#define IS_ALIGNED(p, a)  (((uintptr_t)(p) & ((a) - 1)) == 0)

/* =========================
   ALIGNED MEMORY ALLOCATION
   ========================= */

void* aligned_malloc(size_t size, size_t alignment)
{
    if (alignment < sizeof(void*))
        alignment = sizeof(void*);

    void *raw = malloc(size + alignment + sizeof(void*));
    if (!raw)
        return NULL;

    uintptr_t addr = (uintptr_t)raw + sizeof(void*);
    uintptr_t aligned = ALIGN_UP(addr, alignment);

    /* Store original pointer just before aligned address */
    ((void**)aligned)[-1] = raw;

    return (void*)aligned;
}

void aligned_free(void *ptr)
{
    if (ptr)
    {
        void *raw = ((void**)ptr)[-1];
        free(raw);
    }
}

/* =========================
   DEMO: MISALIGNED ACCESS (DO NOT RUN ON ARM)
   ========================= */

void misaligned_demo()
{
    printf("\n[Misaligned Access Demo]\n");

    char buffer[8];

    /* Intentionally misaligned */
    int *p = (int*)(buffer + 1);

    printf("Pointer: %p\n", (void*)p);
    printf("Aligned to 4 bytes? %s\n",
           IS_ALIGNED(p, 4) ? "YES" : "NO");

    /* Dangerous: may crash on ARM */
    // *p = 1234;
}

/* =========================
   DEMO: SAFE ALIGNED ACCESS
   ========================= */

void aligned_demo()
{
    printf("\n[Aligned Access Demo]\n");

    char buffer[16];

    uintptr_t raw = (uintptr_t)buffer;
    uintptr_t aligned_addr = ALIGN_UP(raw, 4);

    int *p = (int*)aligned_addr;

    printf("Original: %p\n", (void*)buffer);
    printf("Aligned : %p\n", (void*)p);
    printf("Aligned to 4 bytes? %s\n",
           IS_ALIGNED(p, 4) ? "YES" : "NO");

    *p = 5678;
    printf("Value written: %d\n", *p);
}

/* =========================
   DEMO: ALIGNED MALLOC
   ========================= */

void aligned_malloc_demo()
{
    printf("\n[Aligned malloc Demo]\n");

    size_t alignment = 64;
    size_t size = 128;

    void *ptr = aligned_malloc(size, alignment);

    if (!ptr)
    {
        printf("Allocation failed\n");
        return;
    }

    printf("Allocated pointer: %p\n", ptr);
    printf("Aligned to %zu bytes? %s\n",
           alignment,
           IS_ALIGNED(ptr, alignment) ? "YES" : "NO");

    /* Use memory */
    uint8_t *data = (uint8_t*)ptr;
    for (int i = 0; i < 16; i++)
        data[i] = i;

    printf("Data: ");
    for (int i = 0; i < 16; i++)
        printf("%d ", data[i]);
    printf("\n");

    aligned_free(ptr);
}

/* =========================
   STRUCT ALIGNMENT TEST
   ========================= */

struct bad {
    char a;
    int b;
};

struct good {
    int b;
    char a;
};

void struct_demo()
{
    printf("\n[Struct Alignment Demo]\n");

    printf("sizeof(struct bad)  = %zu\n", sizeof(struct bad));
    printf("sizeof(struct good) = %zu\n", sizeof(struct good));
}

/* =========================
   MAIN
   ========================= */

int main()
{
    printf("Pointer size: %zu bytes\n", sizeof(void*));

    misaligned_demo();
    aligned_demo();
    aligned_malloc_demo();
    struct_demo();

    return 0;
}
