#include <stdio.h>
#include <stdint.h>

int main(void) {
    int arr[] = {10, 20, 30, 40, 50};

    int *p = arr;   // points at arr[0]

    // p+1 does NOT add 1 byte — it adds sizeof(int) bytes
    printf("p   = %p  → %d\n", (void *)p,   *p);       // arr[0] = 10
    printf("p+1 = %p  → %d\n", (void *)(p+1), *(p+1)); // arr[1] = 20
    printf("p+4 = %p  → %d\n", (void *)(p+4), *(p+4)); // arr[4] = 50

    // byte difference between p+1 and p:
    printf("diff in bytes : %td\n",
           (char *)(p+1) - (char *)p);    // sizeof(int) = 4

    // pointer difference → element count, not byte count
    int *end = arr + 5;
    int count = end - p;            // 5, not 20
    printf("element count : %d\n", count);

    // PROOF the type controls the stride
    uint8_t  *b = (uint8_t  *)arr;
    uint16_t *s = (uint16_t *)arr;
    uint32_t *w = (uint32_t *)arr;

    printf("uint8  +1 → %td bytes\n", (char *)(b+1) - (char *)b);  // 1
    printf("uint16 +1 → %td bytes\n", (char *)(s+1) - (char *)s);  // 2
    printf("uint32 +1 → %td bytes\n", (char *)(w+1) - (char *)w);  // 4

    return 0;
}
