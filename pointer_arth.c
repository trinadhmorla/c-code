/* pointer_arithmetic.c — compile and run to see AArch64 address scaling */
/* gcc -O1 -o ptr_arith pointer_arithmetic.c && ./ptr_arith               */
 
#include <stdint.h>
#include <stdio.h>
 
int main(void)
{
    /* Simulate an MMIO register block at a known address */
    /* In a real driver: base = ioremap(phys_addr, size)  */
    uint8_t   raw[32];          /* backing storage for demonstration */
    uint8_t  *p8  = raw;        /* byte pointer   — step = 1 byte    */
    uint16_t *p16 = (uint16_t *)raw; /* halfword   — step = 2 bytes  */
    uint32_t *p32 = (uint32_t *)raw; /* word       — step = 4 bytes  */
    uint64_t *p64 = (uint64_t *)raw; /* doubleword — step = 8 bytes  */
 
    printf("Base address:    %p\n", (void *)raw);
    printf("\n── Pointer+1 (each type) ──\n");
    printf("p8  + 1 = %p  (delta: +%td bytes)\n", p8+1,  (p8+1)  - p8);
    printf("p16 + 1 = %p  (delta: +%td bytes)\n",
           (void*)(p16+1), (uint8_t*)(p16+1) - (uint8_t*)p16);
    printf("p32 + 1 = %p  (delta: +%td bytes)\n",
           (void*)(p32+1), (uint8_t*)(p32+1) - (uint8_t*)p32);
    printf("p64 + 1 = %p  (delta: +%td bytes)\n",
           (void*)(p64+1), (uint8_t*)(p64+1) - (uint8_t*)p64);
 
    printf("\n── Register map simulation ──\n");
    printf("Register 0 (offset 0x00): p32 + 0 = %p\n", (void*)(p32+0));
    printf("Register 1 (offset 0x04): p32 + 1 = %p\n", (void*)(p32+1));
    printf("Register 2 (offset 0x08): p32 + 2 = %p\n", (void*)(p32+2));
    printf("Register 3 (offset 0x0C): p32 + 3 = %p\n", (void*)(p32+3));
 
    return 0;
}

