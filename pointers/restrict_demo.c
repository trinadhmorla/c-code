#include <stdio.h>
#include <string.h>
#include <time.h>

#define N 100000000

// WITHOUT restrict — compiler assumes dst and src might overlap
// Must reload src[i] after every dst[i] store (might be same location)
void copy_slow(float *dst, const float *src, int n) {
    for (int i = 0; i < n; i++)
        dst[i] = src[i];
}

// WITH restrict — compiler KNOWS no overlap → generates SIMD loop
void copy_fast(float * restrict dst, const float * restrict src, int n) {
    for (int i = 0; i < n; i++)
        dst[i] = src[i];
}

// Demonstrating WHY aliasing matters — this shows the observable difference
void no_alias_demo(void) {
    int arr[] = {1, 2, 3, 4, 5};

    // Overlapping — dst and src+1 share memory
    // memmove handles this correctly; memcpy may not
    int *dst = arr + 0;
    int *src = arr + 1;

    // What the compiler MUST assume without restrict:
    // after writing dst[0] = src[0], src[0] might have changed
    // (because dst[0] and src[0] might be the same address when aliased)

    // With restrict: this function promises no overlap → safe to vectorize
    printf("before: ");
    for (int i = 0; i < 5; i++) printf("%d ", arr[i]);
    printf("\n");

    memmove(arr, arr+1, 4 * sizeof(int)); // safe overlap move
    printf("after shift: ");
    for (int i = 0; i < 4; i++) printf("%d ", arr[i]);
    printf("\n");
}

int main(void) {
    no_alias_demo();

    // To see the performance difference, compile with:
    // gcc -O2 -o restrict_demo restrict_demo.c
    // and time the two functions — copy_fast will be 2-4x faster
    // because the compiler vectorizes it with SIMD

    printf("restrict tells the compiler: these pointers\n");
    printf("are the ONLY way to access their memory.\n");
    printf("No other pointer in scope aliases them.\n");
    printf("This is a PROMISE from you — breaking it is UB.\n");

    return 0;
}
