#include "quantize.h"
#include <math.h>
#include <float.h>
#include <string.h>
#include <stdio.h>

/* ─── Compute scale ──────────────────────────────────────────────── */

QuantParams quant_params(const Tensor *t)
{
    const float *data = (const float *)t->data;
    size_t n = tensor_numel(t);

    /*
     * One pointer walk to find max absolute value.
     * float *data advances 4 bytes per step.
     * We read every element exactly once — O(n), cache-sequential.
     */
    float max_abs = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float v = fabsf(data[i]);
        if (v > max_abs) max_abs = v;
    }

    QuantParams p;
    p.scale     = (max_abs > 1e-9f) ? (max_abs / 127.0f) : 1.0f;
    p.inv_scale = 1.0f / p.scale;
    return p;
}

/* ─── Quantize float32 → INT8 ────────────────────────────────────── */

/*
 * Two separate pointer types walk the same amount of data:
 *   fin  : float*  — 4 bytes per read
 *   iout : int8_t* — 1 byte per write
 *
 * Output buffer is 4× smaller than input.
 * This is not a cast — it is a genuine type conversion.
 */
Tensor *quantize_f32_to_i8(Arena *a, Slab *s,
                            const Tensor *src,
                            QuantParams *p_out)
{
    Tensor *dst = tensor_create(a, s, DTYPE_I8, src->ndim, src->shape);

    QuantParams p = quant_params(src);
    if (p_out) *p_out = p;

    const float *fin  = (const float *)src->data;
    int8_t      *iout = (int8_t *)dst->data;
    size_t n = tensor_numel(src);

    for (size_t i = 0; i < n; i++) {
        /*
         * Scale → round → clamp → downcast to int8
         *
         * roundf: nearest integer (not truncation)
         * clamp to [-127, 127] not [-128, 127] — symmetric range
         * makes dequantization and matmul simpler (no zero-point)
         */
        float scaled = fin[i] * p.inv_scale;
        int   q      = (int)roundf(scaled);
        if (q >  127) q =  127;
        if (q < -127) q = -127;
        iout[i] = (int8_t)q;         /* 1-byte write                  */
    }

    return dst;
}

/* ─── Dequantize INT8 → float32 ──────────────────────────────────── */

Tensor *dequantize_i8_to_f32(Arena *a, Slab *s,
                              const Tensor *src,
                              const QuantParams *p)
{
    Tensor *dst = tensor_create(a, s, DTYPE_F32, src->ndim, src->shape);

    const int8_t *iin  = (const int8_t *)src->data;
    float        *fout = (float *)dst->data;
    size_t n = tensor_numel(src);

    for (size_t i = 0; i < n; i++)
        fout[i] = (float)iin[i] * p->scale;   /* widen int8 → float  */

    return dst;
}

/* ─── INT8 matrix multiply ───────────────────────────────────────── */

/*
 * C[M×N] int32 = A[M×K] int8 @ B[K×N] int8
 *
 * Same i-k-j cache-friendly loop order as float matmul.
 *
 * Widening arithmetic:
 *   (int32_t)a_ik * (int32_t)b_row[j]
 *
 *   int8 × int8 = up to 127*127 = 16,129  → fits in int16
 *   But we sum K of them. For K=512: 16129*512 = 8,258,048
 *   For K=4096: 16129*4096 = 66,060,288
 *   Both fit in int32 (max 2,147,483,647). Safe.
 *
 * Pointer types:
 *   a_row : int8_t*  advances 1 byte per element
 *   b_row : int8_t*  advances 1 byte per element
 *   c_row : int32_t* advances 4 bytes per element
 *
 * The HARDWARE does 1-byte loads (lb instruction on x86/ARM).
 * On modern CPUs with VNNI (Vector Neural Network Instructions),
 * this maps to vpdpbusd — 4 int8 dot products per cycle.
 */
void tensor_matmul_i8(Tensor * restrict C,
                      const Tensor * restrict A,
                      const Tensor * restrict B)
{
    int M = (int)A->shape[0];
    int K = (int)A->shape[1];
    int N = (int)B->shape[1];

    const int8_t * restrict a = (const int8_t *)A->data;
    const int8_t * restrict b = (const int8_t *)B->data;
    int32_t      * restrict c = (int32_t *)C->data;

    memset(c, 0, (size_t)M * (size_t)N * sizeof(int32_t));

    for (int i = 0; i < M; i++) {
        const int8_t *a_row = a + i * K;
        int32_t      *c_row = c + i * N;
        for (int k = 0; k < K; k++) {
            int32_t       a_ik  = (int32_t)a_row[k];   /* widen */
            const int8_t *b_row = b + k * N;
            for (int j = 0; j < N; j++)
                c_row[j] += a_ik * (int32_t)b_row[j];  /* no overflow */
        }
    }
}

/* ─── Error measurement ──────────────────────────────────────────── */

void quant_error_report(const Tensor *orig, const Tensor *deq)
{
    const float *o = (const float *)orig->data;
    const float *d = (const float *)deq->data;
    size_t n = tensor_numel(orig);

    float max_err = 0.0f, sum_err = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float err = fabsf(o[i] - d[i]);
        if (err > max_err) max_err = err;
        sum_err += err;
    }
    printf("  quant error: max=%.6f  mean=%.6f  (over %zu elements)\n",
           max_err, sum_err / (float)n, n);
}
