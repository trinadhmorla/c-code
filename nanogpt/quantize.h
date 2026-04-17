#ifndef QUANTIZE_H
#define QUANTIZE_H

/*
 * quantize.h — float32 ↔ INT8 symmetric quantization
 *
 * The idea: float32 takes 4 bytes. INT8 takes 1 byte.
 * A 4B model becomes a 1B model. Inference is 4× faster on CPU
 * because you move 4× less data through cache.
 *
 * Symmetric quantization around zero:
 *
 *   scale = max(|x|) / 127
 *
 *   quantize:   q = clamp(round(x / scale), -127, 127)
 *   dequantize: x̂ = q * scale
 *
 * Error is bounded: |x - x̂| ≤ 0.5 * scale
 *
 * Pointer mechanics:
 *   float *fin  → read 4 bytes per element
 *   int8_t *out → write 1 byte per element
 *   The memory layout is completely different — this is a
 *   genuine type change, not a cast. Use memcpy for safety.
 *
 * INT8 matmul:
 *   int8 × int8 → result fits in int16 (max 127*127 = 16129)
 *   We accumulate into int32 to handle K additions safely:
 *   max accumulation = 127 * 127 * K
 *   For K=4096: 127*127*4096 = 66,060,288 — fits in int32 (max ~2B)
 */

#include "tensor.h"

typedef struct {
    float scale;       /* max_abs / 127.0                    */
    float inv_scale;   /* 1.0 / scale (precomputed)          */
} QuantParams;

/* Compute quantization scale from a float tensor */
QuantParams quant_params(const Tensor *t);

/* float32 → INT8, writes params if non-NULL */
Tensor *quantize_f32_to_i8  (Arena *a, Slab *s,
                              const Tensor *src,
                              QuantParams *p_out);

/* INT8 → float32 (for verification and error measurement) */
Tensor *dequantize_i8_to_f32 (Arena *a, Slab *s,
                               const Tensor *src,
                               const QuantParams *p);

/*
 * INT8 matrix multiply with INT32 accumulator
 *   C[M×N] int32 = A[M×K] int8 @ B[K×N] int8
 *
 * Widening: int8 operands are widened to int32 before multiply.
 * This prevents overflow in the accumulator.
 *
 * After the multiply, scale the result:
 *   C_f32 = C_i32 * scale_A * scale_B
 * to recover approximate float values.
 */
void tensor_matmul_i8 (Tensor * restrict C,
                       const Tensor * restrict A,
                       const Tensor * restrict B);

/* Measure quantization error between original and dequantized */
void quant_error_report(const Tensor *orig, const Tensor *deq);

#endif /* QUANTIZE_H */
