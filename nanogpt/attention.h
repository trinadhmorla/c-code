#ifndef ATTENTION_H
#define ATTENTION_H

/*
 * attention.h — Scaled dot-product attention with KV-cache
 *
 * KV-CACHE: the core memory optimization in every LLM runtime
 * ─────────────────────────────────────────────────────────────
 * Naive attention: for each new token, recompute K and V
 * projections for ALL past tokens. Cost: O(T²) per new token.
 *
 * With KV-cache: store K and V for every past token in a
 * pre-allocated ring buffer. Append one new row per token.
 * Cost: O(T) per new token.
 *
 * Memory layout (seq_len=3, head_dim=4):
 *
 *   k_cache->data
 *   ┌──────────────────────────────────┐
 *   │ token0_k[0..3] │ token1_k[0..3] │ token2_k[0..3] │ ...
 *   └──────────────────────────────────┘
 *   base_ptr          base_ptr + D      base_ptr + 2D
 *
 * To access token t's key: (float*)k_cache->data + t * head_dim
 * This is pure pointer arithmetic — no indirection, no malloc.
 *
 * ATTENTION MECHANICS
 * ─────────────────────────────────────────────────────────────
 * For each new token embedding x:
 *
 *   1. Project:  Q = x @ W_q           [1 × D]
 *                K = x @ W_k           [1 × D]  → append to cache
 *                V = x @ W_v           [1 × D]  → append to cache
 *
 *   2. Scores:   scores[t] = Q · K_cache[t] / sqrt(D)
 *                            dot product via pointer walk over cache
 *
 *   3. Softmax:  attn = softmax(scores)    [T values sum to 1]
 *
 *   4. Aggregate: out = Σ_t attn[t] * V_cache[t]
 *                       weighted sum via pointer walk over cache
 *
 *   5. Project:  out = out @ W_o
 *
 * Scale factor 1/sqrt(D): prevents dot products from growing so
 * large that softmax saturates (gradients vanish in training).
 */

#include "tensor.h"
#include "allocator.h"

#define MAX_SEQ_LEN  512

/* ─── KV-Cache ───────────────────────────────────────────────────── */

typedef struct {
    Tensor *k_cache;      /* [max_seq_len × head_dim] float32       */
    Tensor *v_cache;      /* [max_seq_len × head_dim] float32       */
    int     seq_len;      /* tokens stored so far                   */
    int     max_seq_len;
    int     head_dim;
} KVCache;

KVCache kvcache_create  (Arena *a, Slab *s, int max_seq, int head_dim);
void    kvcache_append_k(KVCache *c, const float *k_vec);
void    kvcache_append_v(KVCache *c, const float *v_vec);
void    kvcache_reset   (KVCache *c);

/* ─── Attention Block ────────────────────────────────────────────── */

typedef struct {
    int     embed_dim;
    int     head_dim;

    Tensor *W_q;          /* [embed_dim × embed_dim]                */
    Tensor *W_k;
    Tensor *W_v;
    Tensor *W_o;

    KVCache kv;
} AttnBlock;

AttnBlock *attn_create  (Arena *a, Slab *s, int embed_dim);

/*
 * Forward pass: single-token autoregressive inference
 *   x   [1 × embed_dim] — current token embedding
 *   out [1 × embed_dim] — attention output
 *
 * scratch arena is reset by the caller after each token.
 * Temporaries (Q, K, V, scores) live there.
 */
void attn_forward(AttnBlock *blk,
                  Arena *scratch, Slab *slab,
                  const Tensor *x,
                  Tensor *out);

#endif /* ATTENTION_H */
