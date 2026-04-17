#include "attention.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

/* ─── Helpers ────────────────────────────────────────────────────── */

static float randf_small(void)
{
    return ((float)rand() / (float)RAND_MAX) * 0.02f - 0.01f;
}

static void fill_random(Tensor *t)
{
    float *d = (float *)t->data;
    size_t n = tensor_numel(t);
    for (size_t i = 0; i < n; i++)
        d[i] = randf_small();
}

/* ─── KV-Cache ───────────────────────────────────────────────────── */

KVCache kvcache_create(Arena *a, Slab *s, int max_seq, int head_dim)
{
    KVCache c;
    c.seq_len    = 0;
    c.max_seq_len = max_seq;
    c.head_dim   = head_dim;

    /*
     * Pre-allocate the ENTIRE cache upfront.
     * Shape [max_seq_len × head_dim] — flat, row-major.
     * The arena hands back a pointer to a zeroed block.
     * No realloc ever happens during inference.
     *
     * Memory cost: max_seq * head_dim * 4 bytes per cache
     * For max_seq=512, head_dim=128: 512*128*4 = 256 KB per cache
     */
    size_t shape[2] = {(size_t)max_seq, (size_t)head_dim};
    c.k_cache = tensor_create(a, s, DTYPE_F32, 2, shape);
    c.v_cache = tensor_create(a, s, DTYPE_F32, 2, shape);
    return c;
}

/*
 * kvcache_append_k — write one key vector into the cache
 *
 * dst pointer arithmetic:
 *   base_ptr + seq_len * head_dim
 *
 * This advances by exactly one row (head_dim floats = head_dim*4 bytes)
 * per token. After seq_len tokens, seq_len rows are filled.
 *
 * When full: slide the window — memmove shifts everything left
 * by one row, making room at the end. O(seq_len) but rare.
 */
void kvcache_append_k(KVCache *c, const float *k_vec)
{
    if (c->seq_len >= c->max_seq_len) {
        /* Slide window: shift rows [1..max-1] to [0..max-2] */
        float *base = (float *)c->k_cache->data;
        memmove(base,
                base + c->head_dim,
                (size_t)(c->max_seq_len - 1) * (size_t)c->head_dim
                    * sizeof(float));
        c->seq_len = c->max_seq_len - 1;
    }

    float *dst = (float *)c->k_cache->data
                 + (size_t)c->seq_len * (size_t)c->head_dim;
    memcpy(dst, k_vec, (size_t)c->head_dim * sizeof(float));
}

void kvcache_append_v(KVCache *c, const float *v_vec)
{
    if (c->seq_len >= c->max_seq_len) {
        float *base = (float *)c->v_cache->data;
        memmove(base,
                base + c->head_dim,
                (size_t)(c->max_seq_len - 1) * (size_t)c->head_dim
                    * sizeof(float));
    }

    float *dst = (float *)c->v_cache->data
                 + (size_t)c->seq_len * (size_t)c->head_dim;
    memcpy(dst, v_vec, (size_t)c->head_dim * sizeof(float));
    c->seq_len++;   /* increment once after both k and v are written */
}

void kvcache_reset(KVCache *c)
{
    c->seq_len = 0;
    memset(c->k_cache->data, 0,
           tensor_nbytes(c->k_cache));
    memset(c->v_cache->data, 0,
           tensor_nbytes(c->v_cache));
}

/* ─── Attention Block ────────────────────────────────────────────── */

AttnBlock *attn_create(Arena *a, Slab *s, int embed_dim)
{
    AttnBlock *blk  = (AttnBlock *)slab_alloc(s);
    blk->embed_dim  = embed_dim;
    blk->head_dim   = embed_dim;   /* single-head for clarity */

    blk->W_q = tensor_zeros_f32(a, s, embed_dim, embed_dim);
    blk->W_k = tensor_zeros_f32(a, s, embed_dim, embed_dim);
    blk->W_v = tensor_zeros_f32(a, s, embed_dim, embed_dim);
    blk->W_o = tensor_zeros_f32(a, s, embed_dim, embed_dim);

    fill_random(blk->W_q);
    fill_random(blk->W_k);
    fill_random(blk->W_v);
    fill_random(blk->W_o);

    blk->kv = kvcache_create(a, s, MAX_SEQ_LEN, embed_dim);
    return blk;
}

/*
 * attn_forward — single token autoregressive inference
 *
 * Key pointer patterns:
 *
 * [1] Q/K/V projection: tensor_matmul_f32 uses restrict pointers
 *     so the compiler can vectorize. x is [1 × E], W is [E × E].
 *
 * [2] Score loop: walks the K cache row by row
 *       k_t = (float*)k_cache->data + t * E
 *     This is a strided pointer advance — every t increments
 *     the pointer by E floats = E*4 bytes.
 *
 * [3] Aggregate loop: walks the V cache the same way
 *       v_t = (float*)v_cache->data + t * E
 *     Inner loop accumulates: out[d] += attn[t] * v_t[d]
 *     Both out and v_t are sequential — cache-friendly.
 *
 * [4] Output projection: same matmul pattern as [1].
 *
 * All temporaries (q, k, v, scores, tmp) come from the scratch
 * arena and are freed in O(1) by arena_reset after each token.
 */
void attn_forward(AttnBlock *blk,
                  Arena *scratch, Slab *slab,
                  const Tensor *x,
                  Tensor *out)
{
    int E = blk->embed_dim;
    int T = blk->kv.seq_len;

    /* ── 1. Project: Q, K, V = x @ W_q/k/v ────────────────────── */
    Tensor *q = tensor_zeros_f32(scratch, slab, 1, E);
    Tensor *k = tensor_zeros_f32(scratch, slab, 1, E);
    Tensor *v = tensor_zeros_f32(scratch, slab, 1, E);

    tensor_matmul_f32(q, x, blk->W_q);
    tensor_matmul_f32(k, x, blk->W_k);
    tensor_matmul_f32(v, x, blk->W_v);

    /* ── 2. Append K and V to cache ────────────────────────────── */
    kvcache_append_k(&blk->kv, (float *)k->data);
    kvcache_append_v(&blk->kv, (float *)v->data);
    T = blk->kv.seq_len;

    /* ── 3. Attention scores: scores[t] = Q · K_t / sqrt(E) ────── */
    size_t score_shape[2] = {1, (size_t)T};
    Tensor *scores = tensor_create(scratch, slab, DTYPE_F32, 2, score_shape);

    float  *sq     = (float *)scores->data;
    float  *qdata  = (float *)q->data;
    float   inv_sq = 1.0f / sqrtf((float)E);

    for (int t = 0; t < T; t++) {
        /*
         * K_cache row t: advance base pointer by t*E elements
         * This is the core KV-cache pointer walk.
         */
        const float *k_t = (const float *)blk->kv.k_cache->data
                           + (size_t)t * (size_t)E;
        float dot = 0.0f;
        for (int d = 0; d < E; d++)
            dot += qdata[d] * k_t[d];
        sq[t] = dot * inv_sq;
    }

    /* ── 4. Softmax over T scores ───────────────────────────────── */
    tensor_softmax_f32(scores);

    /* ── 5. Weighted sum over V cache ───────────────────────────── */
    float *out_data = (float *)out->data;
    memset(out_data, 0, (size_t)E * sizeof(float));

    for (int t = 0; t < T; t++) {
        const float *v_t = (const float *)blk->kv.v_cache->data
                           + (size_t)t * (size_t)E;
        float s_t = sq[t];
        for (int d = 0; d < E; d++)
            out_data[d] += s_t * v_t[d];
    }

    /* ── 6. Output projection: out = out @ W_o ──────────────────── */
    Tensor *tmp = tensor_zeros_f32(scratch, slab, 1, E);
    tensor_copy_f32(tmp, out);
    tensor_matmul_f32(out, tmp, blk->W_o);

    /* scratch temporaries (q,k,v,scores,tmp) are freed by the
     * caller via arena_reset — O(1) bulk free                       */
}
