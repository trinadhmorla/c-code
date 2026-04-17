#include <stdio.h>
#include <stddef.h>   // offsetof

typedef struct {
    char   a;   // offset 0
    // 3 bytes padding
    int    b;   // offset 4
    char   c;   // offset 8
    // 7 bytes padding
    double d;   // offset 16
} Padded;

typedef struct {
    double d;   // offset 0  (8)
    int    b;   // offset 8  (4)
    char   a;   // offset 12 (1)
    char   c;   // offset 13 (1)
    // 2 bytes padding
} Packed;       // offset 16

int main(void) {
    printf("sizeof(Padded) = %zu\n", sizeof(Padded));  // 24
    printf("sizeof(Packed) = %zu\n", sizeof(Packed));  // 16

    printf("offsets Padded: a=%zu b=%zu c=%zu d=%zu\n",
        offsetof(Padded, a),  // 0
        offsetof(Padded, b),  // 4
        offsetof(Padded, c),  // 8
        offsetof(Padded, d)); // 16

    Padded obj = {'X', 42, 'Y', 3.14};

    // Walk the struct byte-by-byte using char*
    unsigned char *raw = (unsigned char *)&obj;
    printf("raw bytes: ");
    for (size_t i = 0; i < sizeof(obj); i++)
        printf("%02x ", raw[i]);
    printf("\n");
    // You'll see padding bytes (00 00 00) between fields

    // container_of: recover struct from a member pointer
    // If you have a pointer to field b, recover the struct
    int  *pb = &obj.b;
    // Subtract the offset of b from pb to get the struct address
    Padded *recovered = (Padded *)((char *)pb - offsetof(Padded, b));
    printf("recovered .a = %c .d = %.2f\n",
           recovered->a, recovered->d);  // X  3.14

    // Array of structs — stride is sizeof(struct), not sizeof(first field)
    Padded arr[3];
    Padded *p = arr;
    printf("arr[0]=%p  arr[1]=%p  diff=%td bytes\n",
        (void *)&arr[0], (void *)&arr[1],
        (char *)&arr[1] - (char *)&arr[0]);  // 24

    return 0;
}
