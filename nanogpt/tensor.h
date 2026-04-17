#ifndef TENSOR_H
#define TENSOR_H

/*
 * tensor.h — typed pointer + shape metadata
 *
 * A Tensor is:
 *   data     — a void* into arena memory (the actual numbers)
 *   shape    — dimensions [d0, d1, d2, d3]
 *   strides  — how many ELEMENTS to skip per dimension
 *   dtype    — what each element IS (float32, int8, int32)
 *
 * All data lives in an Arena.
 * All Tensor headers live in a Slab.
 * This mirrors PyTorch's TensorImpl / storage separation.
 *
 * Element access:
 *   2D row-major: element [r][c] = data_ptr + r*strides[0] + c
 *
 *   strides are in ELEMENTS, not bytes. To get byte offset:
 *   byte_offset = element_offset * sizeof(element_type)
 *
 *   Example shape [4][3]:
 *     strides[0] = 3   (skip 3 elements to go to next row)
 *     strides[1] = 1   (skip 1 element to go to next column)
 *
 *   element [2][1] = data + 2*3 + 1 = data + 7
 */

#include "allocator.h"
#include <stddef.h>
#include <stdint.h>

#define MAX_DIMS 4

typedef enum { DTYPE_F32, DTYPE_I8, DTYPE_I32 } DType;

typedef struct {
    void    *data;
    size_t   shape  [MAX_DIMS];
    size_t   strides[MAX_DIMS];
    int      ndim;
    DType    dtype;
} Tensor;

/* ─── Factories ──────────────────────────────────────────────────── */

Tensor *tensor_create    (Arena *a, Slab *s,
                          DType dtype, int ndim, const size_t *shape);
Tensor *tensor_zeros_f32 (Arena *a, Slab *s, int rows, int cols);
Tensor *tensor_from_f32  (Arena *a, Slab *s,
                          const float *data, int rows, int cols);

/* ─── Typed element access — inline pointer arithmetic ───────────── */

static inline float *f32_at(const Tensor *t, int r, int c)
{
    return (float *)t->data + (size_t)r * t->strides[0] + (size_t)c;
}

static inline int8_t *i8_at(const Tensor *t, int r, int c)
{
    return (int8_t *)t->data + (size_t)r * t->strides[0] + (size_t)c;
}

static inline int32_t *i32_at(const Tensor *t, int r, int c)
{
    return (int32_t *)t->data + (size_t)r * t->strides[0] + (size_t)c;
}

/* ─── Operations ─────────────────────────────────────────────────── */

/* C = A @ B  (float32, row-major, cache-friendly i-k-j order) */
void tensor_matmul_f32  (Tensor * restrict C,
                         const Tensor * restrict A,
                         const Tensor * restrict B);

/* softmax in-place on last dimension */
void tensor_softmax_f32 (Tensor *t);

/* ReLU in-place: x = max(0, x) */
void tensor_relu_f32    (Tensor *t);

/* A += B  element-wise in-place */
void tensor_add_f32     (Tensor * restrict A,
                         const Tensor * restrict B);

/* copy: dst = src  (same shape, float32) */
void tensor_copy_f32    (Tensor * restrict dst,
                         const Tensor * restrict src);

/* print first few elements */
void tensor_print       (const Tensor *t, const char *name);

/* ─── Size helpers ───────────────────────────────────────────────── */

static inline size_t tensor_numel(const Tensor *t)
{
    size_t n = 1;
    for (int i = 0; i < t->ndim; i++) n *= t->shape[i];
    return n;
}

static inline size_t tensor_nbytes(const Tensor *t)
{
    size_t esz = (t->dtype == DTYPE_I8) ? 1 : 4;
    return tensor_numel(t) * esz;
}

#endif /* TENSOR_H */
