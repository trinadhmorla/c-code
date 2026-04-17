#include "tensor.h"
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <float.h>

/* ─── dtype helpers ──────────────────────────────────────────────── */

static size_t dtype_size(DType d)
{
    switch (d) {
        case DTYPE_F32: return 4;
        case DTYPE_I8:  return 1;
        case DTYPE_I32: return 4;
    }
    return 4;
}

/* ─── Factories ──────────────────────────────────────────────────── */

Tensor *tensor_create(Arena *a, Slab *s,
                      DType dtype, int ndim, const size_t *shape)
{
    /* Header from slab — zero fragmentation, O(1) */
    Tensor *t = (Tensor *)slab_alloc(s);
    if (!t) { fprintf(stderr, "[tensor] slab full\n"); return NULL; }

    t->dtype = dtype;
    t->ndim  = ndim;

    size_t numel = 1;
    for (int i = 0; i < ndim; i++) {
        t->shape[i] = shape[i];
        numel      *= shape[i];
    }

    /*
     * Compute row-major strides
     *
     * For shape [M][N]:
     *   strides[1] = 1        (last dim always 1)
     *   strides[0] = N        (skip N elements per row)
     *
     * For shape [A][B][C]:
     *   strides[2] = 1
     *   strides[1] = C
     *   strides[0] = B * C
     *
     * This lets element [i][j][k] = data + i*strides[0]
     *                                     + j*strides[1]
     *                                     + k*strides[2]
     */
    t->strides[ndim - 1] = 1;
    for (int i = ndim - 2; i >= 0; i--)
        t->strides[i] = t->strides[i + 1] * shape[i + 1];

    /*
     * Data from arena — 64-byte aligned (cache line boundary).
     * arena_alloc zeroes the block, so no memset needed here.
     * Alignment matters: misaligned float arrays prevent SIMD.
     */
    t->data = arena_alloc(a, numel * dtype_size(dtype), 64);
    return t;
}

Tensor *tensor_zeros_f32(Arena *a, Slab *s, int rows, int cols)
{
    size_t shape[2] = {(size_t)rows, (size_t)cols};
    return tensor_create(a, s, DTYPE_F32, 2, shape);
}

Tensor *tensor_from_f32(Arena *a, Slab *s,
                        const float *data, int rows, int cols)
{
    Tensor *t = tensor_zeros_f32(a, s, rows, cols);
    memcpy(t->data, data, (size_t)rows * (size_t)cols * sizeof(float));
    return t;
}

/* ─── Matrix multiply ────────────────────────────────────────────── */

/*
 * tensor_matmul_f32: C = A @ B
 *
 * A is [M × K], B is [K × N], C is [M × N].
 *
 * Loop order: i-k-j (NOT the naive i-j-k)
 *
 * WHY i-k-j is faster:
 *   In the inner j-loop, both c_row[j] and b_row[j] are sequential
 *   — cache prefetcher loves this. a_ik is a scalar broadcast.
 *
 *   Naive i-j-k: inner loop walks B column-wise (stride K) —
 *   every access is a cache miss for large K.
 *
 * Pointer pattern:
 *   a_row = a + i*K   (pointer to row i of A, fixed for inner loops)
 *   c_row = c + i*N   (pointer to row i of C, fixed for inner loops)
 *   b_row = b + k*N   (pointer to row k of B, changes per k)
 *   a_ik  = a_row[k]  (scalar, hoisted out of j-loop by compiler)
 *
 * restrict tells the compiler A, B, C don't overlap — enables
 * the compiler to generate SIMD (AVX/SSE) on x86 or NEON on ARM.
 */
void tensor_matmul_f32(Tensor * restrict C,
                       const Tensor * restrict A,
                       const Tensor * restrict B)
{
    int M = (int)A->shape[0];
    int K = (int)A->shape[1];
    int N = (int)B->shape[1];

    float       * restrict c = (float *)C->data;
    const float * restrict a = (const float *)A->data;
    const float * restrict b = (const float *)B->data;

    memset(c, 0, (size_t)M * (size_t)N * sizeof(float));

    for (int i = 0; i < M; i++) {
        const float *a_row = a + i * K;
        float       *c_row = c + i * N;
        for (int k = 0; k < K; k++) {
            float        a_ik  = a_row[k];
            const float *b_row = b + k * N;
            for (int j = 0; j < N; j++)
                c_row[j] += a_ik * b_row[j];
        }
    }
}

/* ─── Softmax ────────────────────────────────────────────────────── */

/*
 * Numerically stable softmax on the last dimension.
 *
 * Three pointer walks per row:
 *   1. find max  (subtract before exp — prevents overflow)
 *   2. exp + sum
 *   3. normalize
 *
 * row pointer: data + r * cols  (row-stride pointer advance)
 */
void tensor_softmax_f32(Tensor *t)
{
    size_t rows = (t->ndim >= 2) ? t->shape[t->ndim - 2] : 1;
    size_t cols = t->shape[t->ndim - 1];
    float *data = (float *)t->data;

    for (size_t r = 0; r < rows; r++) {
        float *row = data + r * cols;

        /* pass 1: max */
        float mx = -FLT_MAX;
        for (size_t c = 0; c < cols; c++)
            if (row[c] > mx) mx = row[c];

        /* pass 2: exp and sum */
        float sum = 0.0f;
        for (size_t c = 0; c < cols; c++) {
            row[c]  = expf(row[c] - mx);
            sum    += row[c];
        }

        /* pass 3: normalize */
        float inv = 1.0f / sum;
        for (size_t c = 0; c < cols; c++)
            row[c] *= inv;
    }
}

/* ─── ReLU ───────────────────────────────────────────────────────── */

void tensor_relu_f32(Tensor *t)
{
    float *data = (float *)t->data;
    size_t n    = tensor_numel(t);
    for (size_t i = 0; i < n; i++)
        data[i] = data[i] > 0.0f ? data[i] : 0.0f;
}

/* ─── Add in-place ───────────────────────────────────────────────── */

/*
 * A += B
 * restrict: compiler knows A and B don't alias → auto-vectorize
 */
void tensor_add_f32(Tensor * restrict A, const Tensor * restrict B)
{
    float       * restrict a = (float *)A->data;
    const float * restrict b = (const float *)B->data;
    size_t n = tensor_numel(A);
    for (size_t i = 0; i < n; i++)
        a[i] += b[i];
}

/* ─── Copy ───────────────────────────────────────────────────────── */

void tensor_copy_f32(Tensor * restrict dst, const Tensor * restrict src)
{
    memcpy(dst->data, src->data, tensor_nbytes(src));
}

/* ─── Print ──────────────────────────────────────────────────────── */

void tensor_print(const Tensor *t, const char *name)
{
    if (name && name[0])
        printf("Tensor '%s' ", name);
    else
        printf("Tensor ");

    printf("[");
    for (int i = 0; i < t->ndim; i++)
        printf("%zu%s", t->shape[i], i < t->ndim - 1 ? "x" : "");
    printf("] %s : ",
           t->dtype == DTYPE_F32 ? "f32" :
           t->dtype == DTYPE_I8  ? "i8"  : "i32");

    size_t show = tensor_numel(t);
    if (show > 8) show = 8;

    switch (t->dtype) {
        case DTYPE_F32: {
            float *d = (float *)t->data;
            for (size_t i = 0; i < show; i++) printf("%7.4f ", d[i]);
            break;
        }
        case DTYPE_I8: {
            int8_t *d = (int8_t *)t->data;
            for (size_t i = 0; i < show; i++) printf("%5d ", (int)d[i]);
            break;
        }
        case DTYPE_I32: {
            int32_t *d = (int32_t *)t->data;
            for (size_t i = 0; i < show; i++) printf("%7d ", d[i]);
            break;
        }
    }
    if (tensor_numel(t) > 8) printf("...");
    printf("\n");
}
