/*
 * main.c — nanoGPT-runtime
 *
 * A minimal transformer inference engine in pure C.
 * Every pointer pattern maps directly to llama.cpp / PyTorch internals.
 *
 * BUILD:
 *   gcc -O2 -Wall -Wextra -o nano \
 *       main.c tensor.c allocator.c quantize.c attention.c -lm
 *
 * RUN:
 *   ./nano
 *
 * ARCHITECTURE:
 *
 *   weight_arena (32 MB)
 *   ├── embedding table   [VOCAB × E]
 *   ├── layer[0] weights  (W_q, W_k, W_v, W_o, W1, W2, biases)
 *   ├── layer[1] weights
 *   ├── KV caches         [MAX_SEQ × E] × 2 × N_LAYERS
 *   └── LM head weights   [E × VOCAB]
 *
 *   scratch_arena (4 MB) — reset every token O(1)
 *   └── Q, K, V, scores, hidden, logits, temporaries
 *
 *   tensor_slab (Tensor headers)
 *   └── fixed pool of Tensor structs — no malloc during inference
 *
 * POINTER PATTERNS DEMONSTRATED:
 *   arena_alloc  : (cur + align-1) & ~(align-1)        alignment
 *   slab_alloc   : free_list pointer threading          O(1) pool
 *   f32_at       : data + r*stride + c                  2D indexing
 *   matmul i-k-j : a_row=a+i*K, b_row=b+k*N            cache walk
 *   kvcache      : base + t*E                           row advance
 *   quantize     : float* read → int8_t* write          type pun
 *   restrict     : all matmul args                      SIMD hint
 *   arena_reset  : ptr = base                           O(1) GC
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#include "allocator.h"
#include "tensor.h"
#include "quantize.h"
#include "attention.h"

/* ─── Model config ───────────────────────────────────────────────── */

#define EMBED_DIM    64     /* embedding dimension E                  */
#define N_LAYERS     2      /* transformer layers                     */
#define VOCAB_SIZE   256    /* token vocabulary size                  */
#define SEQ_LEN      20     /* tokens to generate                     */
#define FFN_MULT     4      /* FFN hidden = EMBED_DIM * FFN_MULT      */

/* ═══════════════════════════════════════════════════════════════════
 * FEED-FORWARD NETWORK
 * FFN(x) = ReLU(x @ W1 + b1) @ W2 + b2
 * Expands to 4× width then projects back.
 * Same structure as GPT-2 MLP block.
 * ═══════════════════════════════════════════════════════════════════ */

typedef struct {
    Tensor *W1;   /* [E × 4E] */
    Tensor *b1;   /* [1 × 4E] */
    Tensor *W2;   /* [4E × E] */
    Tensor *b2;   /* [1 × E]  */
} FFN;

static float randf_small(void)
{
    return ((float)rand() / (float)RAND_MAX) * 0.02f - 0.01f;
}

static FFN *ffn_create(Arena *a, Slab *s, int E)
{
    FFN *f = (FFN *)slab_alloc(s);
    int  H = E * FFN_MULT;

    f->W1 = tensor_zeros_f32(a, s, E, H);
    f->b1 = tensor_zeros_f32(a, s, 1, H);
    f->W2 = tensor_zeros_f32(a, s, H, E);
    f->b2 = tensor_zeros_f32(a, s, 1, E);

    /* Random init — walk all four weight tensors via float pointer */
    float *w1 = (float *)f->W1->data;
    float *w2 = (float *)f->W2->data;
    for (size_t i = 0; i < (size_t)(E * H); i++) {
        w1[i] = randf_small();
        w2[i] = randf_small();
    }
    return f;
}

static void ffn_forward(FFN *f, Arena *scratch, Slab *slab,
                        const Tensor *x, Tensor *out)
{
    int E = (int)x->shape[1];
    int H = E * FFN_MULT;

    /* hidden [1 × H] = x @ W1 + b1 then ReLU */
    Tensor *hidden = tensor_zeros_f32(scratch, slab, 1, H);
    tensor_matmul_f32(hidden, x, f->W1);
    tensor_add_f32(hidden, f->b1);
    tensor_relu_f32(hidden);

    /* out [1 × E] = hidden @ W2 + b2 */
    tensor_matmul_f32(out, hidden, f->W2);
    tensor_add_f32(out, f->b2);
}

/* ═══════════════════════════════════════════════════════════════════
 * LAYER NORM  (simplified: just scale by 1/std)
 * Stabilises activations so residuals don't explode.
 * ═══════════════════════════════════════════════════════════════════ */

static void layer_norm(Tensor *t)
{
    float *data = (float *)t->data;
    size_t cols = t->shape[t->ndim - 1];
    size_t rows = tensor_numel(t) / cols;

    for (size_t r = 0; r < rows; r++) {
        float *row = data + r * cols;

        /* mean */
        float mean = 0.0f;
        for (size_t c = 0; c < cols; c++) mean += row[c];
        mean /= (float)cols;

        /* variance */
        float var = 0.0f;
        for (size_t c = 0; c < cols; c++) {
            float d = row[c] - mean;
            var += d * d;
        }
        var /= (float)cols;

        /* normalize */
        float inv_std = 1.0f / sqrtf(var + 1e-5f);
        for (size_t c = 0; c < cols; c++)
            row[c] = (row[c] - mean) * inv_std;
    }
}

/* ═══════════════════════════════════════════════════════════════════
 * TRANSFORMER LAYER
 * x → LayerNorm → Attention → residual
 *   → LayerNorm → FFN → residual
 * ═══════════════════════════════════════════════════════════════════ */

typedef struct {
    AttnBlock *attn;
    FFN       *ffn;
} TransLayer;

static TransLayer *layer_create(Arena *a, Slab *s, int E)
{
    TransLayer *l = (TransLayer *)slab_alloc(s);
    l->attn = attn_create(a, s, E);
    l->ffn  = ffn_create(a, s, E);
    return l;
}

static void layer_forward(TransLayer *l, Arena *scratch, Slab *slab,
                          const Tensor *x, Tensor *out)
{
    int E = (int)x->shape[1];

    /* Norm + attention + residual */
    Tensor *normed   = tensor_zeros_f32(scratch, slab, 1, E);
    Tensor *attn_out = tensor_zeros_f32(scratch, slab, 1, E);

    tensor_copy_f32(normed, x);
    layer_norm(normed);
    attn_forward(l->attn, scratch, slab, normed, attn_out);
    tensor_add_f32(attn_out, x);           /* residual: x + attn(norm(x)) */

    /* Norm + FFN + residual */
    Tensor *normed2  = tensor_zeros_f32(scratch, slab, 1, E);
    Tensor *ffn_out  = tensor_zeros_f32(scratch, slab, 1, E);

    tensor_copy_f32(normed2, attn_out);
    layer_norm(normed2);
    ffn_forward(l->ffn, scratch, slab, normed2, ffn_out);
    tensor_add_f32(ffn_out, attn_out);     /* residual: x + ffn(norm(x)) */

    tensor_copy_f32(out, ffn_out);
}

/* ═══════════════════════════════════════════════════════════════════
 * EMBEDDING TABLE
 * Each token ID maps to a float vector of size E.
 * Lookup = one pointer arithmetic operation: base + id * E
 * ═══════════════════════════════════════════════════════════════════ */

typedef struct {
    Tensor *table;   /* [VOCAB_SIZE × EMBED_DIM] */
} Embedding;

static Embedding *embedding_create(Arena *a, Slab *s)
{
    Embedding *e = (Embedding *)slab_alloc(s);
    e->table = tensor_zeros_f32(a, s, VOCAB_SIZE, EMBED_DIM);
    float *d = (float *)e->table->data;
    for (size_t i = 0; i < (size_t)(VOCAB_SIZE * EMBED_DIM); i++)
        d[i] = randf_small();
    return e;
}

/*
 * embedding_lookup — O(1) pointer arithmetic
 *
 * Returns a pointer into the middle of the table tensor.
 * No copy — caller reads directly from the table.
 * Pointer: base + token_id * EMBED_DIM  (in floats)
 */
static const float *embedding_lookup(const Embedding *e, int token_id)
{
    return (const float *)e->table->data
           + (size_t)token_id * (size_t)EMBED_DIM;
}

/* ═══════════════════════════════════════════════════════════════════
 * LM HEAD
 * Projects [1 × E] → [1 × VOCAB] logits.
 * argmax → next token id (greedy decoding).
 * ═══════════════════════════════════════════════════════════════════ */

static int lm_head(Arena *scratch, Slab *slab,
                   const Tensor *hidden,
                   Tensor *lm_weights)
{
    Tensor *logits = tensor_zeros_f32(scratch, slab, 1, VOCAB_SIZE);
    tensor_matmul_f32(logits, hidden, lm_weights);

    float *l    = (float *)logits->data;
    int    best = 0;
    for (int i = 1; i < VOCAB_SIZE; i++)
        if (l[i] > l[best]) best = i;

    return best;
}

/* ═══════════════════════════════════════════════════════════════════
 * QUANTIZATION DEMO
 * Shows the full float32 → INT8 → float32 round-trip
 * with error measurement and INT8 matmul comparison.
 * ═══════════════════════════════════════════════════════════════════ */

static void run_quantization_demo(Arena *a, Slab *s)
{
    printf("\n");
    printf("══════════════════════════════════════════════\n");
    printf(" QUANTIZATION DEMO: float32 → INT8 round-trip\n");
    printf("══════════════════════════════════════════════\n\n");

    /* Create a small float tensor with a range of values */
    float data[16] = {
         0.52f, -0.31f,  1.20f, -0.87f,
         0.13f,  0.94f, -1.10f,  0.43f,
        -0.05f,  0.76f,  0.02f, -0.62f,
         1.18f, -0.90f,  0.34f, -0.07f
    };
    Tensor *ft = tensor_from_f32(a, s, data, 4, 4);
    tensor_print(ft, "original f32");

    /* Quantize */
    QuantParams qp;
    Tensor *qt = quantize_f32_to_i8(a, s, ft, &qp);
    printf("  scale=%.6f  (max_abs/127)\n", qp.scale);
    tensor_print(qt, "quantized i8");

    /* Dequantize */
    Tensor *dq = dequantize_i8_to_f32(a, s, qt, &qp);
    tensor_print(dq, "dequantized f32");

    /* Error */
    quant_error_report(ft, dq);

    /* INT8 matmul vs float32 matmul comparison */
    printf("\n── INT8 matmul vs float32 matmul ──\n");

    float af[4] = {0.3f, -0.5f, 0.8f, -0.2f};
    float bf[4] = {0.6f,  0.1f, -0.4f, 0.7f};

    Tensor *A_f32 = tensor_from_f32(a, s, af, 2, 2);
    Tensor *B_f32 = tensor_from_f32(a, s, bf, 2, 2);

    QuantParams qa, qb;
    Tensor *A_i8  = quantize_f32_to_i8(a, s, A_f32, &qa);
    Tensor *B_i8  = quantize_f32_to_i8(a, s, B_f32, &qb);

    /* Float matmul result */
    Tensor *C_f32 = tensor_zeros_f32(a, s, 2, 2);
    tensor_matmul_f32(C_f32, A_f32, B_f32);
    tensor_print(C_f32, "C = A@B (float32)");

    /* INT8 matmul result (int32 accumulator) */
    size_t cshape[2] = {2, 2};
    Tensor *C_i32 = tensor_create(a, s, DTYPE_I32, 2, cshape);
    tensor_matmul_i8(C_i32, A_i8, B_i8);
    tensor_print(C_i32, "C = A@B (int8→i32 acc)");

    /* Rescale int32 result to float for comparison */
    printf("  rescaled i32 (×%.6f×%.6f): ", qa.scale, qb.scale);
    int32_t *ci = (int32_t *)C_i32->data;
    float  combined_scale = qa.scale * qb.scale;
    for (int i = 0; i < 4; i++)
        printf("%.4f ", (float)ci[i] * combined_scale);
    printf("\n");
}

/* ═══════════════════════════════════════════════════════════════════
 * ALLOCATOR INTERNALS DEMO
 * Shows exactly what the bump pointer and slab free-list look like
 * in memory during operation.
 * ═══════════════════════════════════════════════════════════════════ */

static void run_allocator_demo(void)
{
    printf("\n");
    printf("══════════════════════════════════════════════\n");
    printf(" ALLOCATOR DEMO: arena bump + slab free list  \n");
    printf("══════════════════════════════════════════════\n\n");

    Arena *a = arena_create(4096);

    printf("Arena base: %p\n", (void *)a->base);

    /* Show alignment in action */
    void *p1 = arena_alloc(a, 1,  1);    /* 1-byte aligned  */
    void *p2 = arena_alloc(a, 4,  4);    /* 4-byte aligned  */
    void *p3 = arena_alloc(a, 1,  1);    /* 1-byte aligned  */
    void *p4 = arena_alloc(a, 8,  8);    /* 8-byte aligned  */
    void *p5 = arena_alloc(a, 3,  16);   /* 16-byte aligned */

    printf("alloc(1, align=1)  → %p  (offset=%tu)\n",
           p1, (uint8_t *)p1 - a->base);
    printf("alloc(4, align=4)  → %p  (offset=%tu)  [padded 3 bytes]\n",
           p2, (uint8_t *)p2 - a->base);
    printf("alloc(1, align=1)  → %p  (offset=%tu)\n",
           p3, (uint8_t *)p3 - a->base);
    printf("alloc(8, align=8)  → %p  (offset=%tu)  [padded 6 bytes]\n",
           p4, (uint8_t *)p4 - a->base);
    printf("alloc(3, align=16) → %p  (offset=%tu)  [padded many]\n",
           p5, (uint8_t *)p5 - a->base);

    printf("used: %zu B  peak: %zu B\n", arena_used(a), a->peak);

    arena_reset(a);
    printf("after reset: used=%zu B  (O(1) free)\n", arena_used(a));

    arena_destroy(a);

    /* Slab demo */
    printf("\nSlab (obj_size=32, capacity=4):\n");
    Slab *sl = slab_create(32, 4);

    void *o0 = slab_alloc(sl); printf("alloc → %p (in_use=%zu)\n", o0, sl->in_use);
    void *o1 = slab_alloc(sl); printf("alloc → %p (in_use=%zu)\n", o1, sl->in_use);
    void *o2 = slab_alloc(sl); printf("alloc → %p (in_use=%zu)\n", o2, sl->in_use);

    slab_free(sl, o1);
    printf("free o1  (in_use=%zu)\n", sl->in_use);

    void *o3 = slab_alloc(sl);
    printf("alloc → %p  (reused o1? %s)\n", o3, o3 == o1 ? "YES" : "NO");
    /* slab returns most-recently-freed slot (LIFO stack) */

    slab_destroy(sl);
}

/* ═══════════════════════════════════════════════════════════════════
 * POINTER PATTERNS DEMO
 * Concrete examples of each pattern used in the engine.
 * ═══════════════════════════════════════════════════════════════════ */

static void run_pointer_demo(Arena *a, Slab *s)
{
    printf("\n");
    printf("══════════════════════════════════════════════\n");
    printf(" POINTER PATTERNS inside the engine           \n");
    printf("══════════════════════════════════════════════\n\n");

    /* 1. Typed pointer arithmetic — 2D tensor indexing */
    printf("── 1. 2D tensor element access ──\n");
    Tensor *t = tensor_zeros_f32(a, s, 3, 4);
    float  *raw = (float *)t->data;
    /* Fill manually via raw pointer */
    for (int i = 0; i < 12; i++) raw[i] = (float)i;

    printf("shape [3x4], strides [%zu, %zu]\n",
           t->strides[0], t->strides[1]);
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 4; c++)
            printf("%5.1f ", *f32_at(t, r, c));
        printf("\n");
    }
    /* Prove f32_at and raw index agree */
    printf("f32_at(1,2) = %.1f  raw[1*4+2] = %.1f  match=%s\n",
           *f32_at(t, 1, 2), raw[1*4+2],
           *f32_at(t, 1, 2) == raw[1*4+2] ? "YES" : "NO");

    /* 2. Pointer difference = element count */
    printf("\n── 2. Pointer difference ──\n");
    float *start = (float *)t->data;
    float *end   = start + 12;
    printf("end - start = %td elements\n", end - start);
    printf("byte diff   = %td bytes = %td * sizeof(float)\n",
           (char *)end - (char *)start,
           ((char *)end - (char *)start) / (ptrdiff_t)sizeof(float));

    /* 3. void* generic — the embedding lookup pattern */
    printf("\n── 3. void* generic buffer write then typed read ──\n");
    Arena *tmp = arena_create(256);
    void  *buf = arena_alloc(tmp, 8 * sizeof(float), 16);
    float *fp  = (float *)buf;            /* type the void* */
    for (int i = 0; i < 8; i++) fp[i] = (float)i * 1.5f;
    printf("wrote as float*: ");
    for (int i = 0; i < 8; i++) printf("%.1f ", ((float *)buf)[i]);
    printf("\n");

    /* Read same bytes as uint32_t — IEEE 754 bit patterns */
    uint32_t *up = (uint32_t *)buf;
    printf("same bytes as u32 hex: ");
    for (int i = 0; i < 4; i++) printf("0x%08X ", up[i]);
    printf("\n");
    arena_destroy(tmp);

    /* 4. Restrict enables SIMD — show both functions exist */
    printf("\n── 4. restrict contract on tensor_add_f32 ──\n");
    Tensor *A = tensor_zeros_f32(a, s, 1, 8);
    Tensor *B = tensor_zeros_f32(a, s, 1, 8);
    float *fa = (float *)A->data;
    float *fb = (float *)B->data;
    for (int i = 0; i < 8; i++) { fa[i] = (float)i; fb[i] = (float)i * 2; }
    tensor_add_f32(A, B);   /* restrict: compiler may vectorize */
    printf("A += B: ");
    for (int i = 0; i < 8; i++) printf("%.0f ", fa[i]);
    printf("\n(compiler sees restrict on both args → safe to SIMD)\n");
}

/* ═══════════════════════════════════════════════════════════════════
 * MAIN — wire everything together
 * ═══════════════════════════════════════════════════════════════════ */

int main(void)
{
    srand(42);

    printf("╔═══════════════════════════════════════════════╗\n");
    printf("║         nanoGPT-runtime  —  pure C            ║\n");
    printf("║  embed=%d  layers=%d  vocab=%d  seq=%d       ║\n",
           EMBED_DIM, N_LAYERS, VOCAB_SIZE, SEQ_LEN);
    printf("╚═══════════════════════════════════════════════╝\n");

    /* ── Memory arenas ─────────────────────────────────────────── */
    Arena *weight_arena = arena_create(32 * 1024 * 1024);  /* 32 MB */
    Arena *scratch      = arena_create( 4 * 1024 * 1024);  /*  4 MB */
    Slab  *tensor_slab  = slab_create(sizeof(Tensor), 2048);
    Slab  *obj_slab     = slab_create(512, 256);

    printf("\nMemory:\n");
    printf("  weight_arena : 32 MB  (weights — never reset)\n");
    printf("  scratch      :  4 MB  (activations — reset every token)\n");
    printf("  tensor_slab  : %zu headers pre-allocated\n",
           tensor_slab->capacity);

    /* ── Build model ────────────────────────────────────────────── */
    printf("\nBuilding model...\n");

    Embedding    *emb    = embedding_create(weight_arena, tensor_slab);
    TransLayer   *layers[N_LAYERS];

    for (int l = 0; l < N_LAYERS; l++) {
        layers[l] = layer_create(weight_arena, obj_slab, EMBED_DIM);
        printf("  layer %d: attn + ffn created\n", l);
    }

    Tensor *lm_w = tensor_zeros_f32(weight_arena, tensor_slab,
                                    EMBED_DIM, VOCAB_SIZE);
    float  *lw = (float *)lm_w->data;
    for (size_t i = 0; i < (size_t)(EMBED_DIM * VOCAB_SIZE); i++)
        lw[i] = randf_small();

    printf("  LM head: [%d x %d]\n", EMBED_DIM, VOCAB_SIZE);
    printf("\nWeights used: %.2f KB / 32 MB\n",
           arena_used(weight_arena) / 1024.0f);

    /* ── Demos ──────────────────────────────────────────────────── */
    run_allocator_demo();
    run_quantization_demo(weight_arena, tensor_slab);
    run_pointer_demo(weight_arena, tensor_slab);

    /* ── Inference loop ─────────────────────────────────────────── */
    printf("\n");
    printf("══════════════════════════════════════════════\n");
    printf(" INFERENCE — generating %d tokens             \n", SEQ_LEN);
    printf("══════════════════════════════════════════════\n\n");

    int   token = 65;   /* ASCII 'A' as start token */
    int   generated[SEQ_LEN + 1];
    generated[0] = token;

    printf("Start token: %d ('%c')\n\n", token, (char)token);

    /* Measure time */
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    for (int step = 0; step < SEQ_LEN; step++) {

        /* ── 1. Token → embedding (pointer arithmetic lookup) ─── */
        const float *emb_vec = embedding_lookup(emb, token);

        /* ── 2. Copy into scratch tensor [1 × E] ────────────────── */
        Tensor *x = tensor_zeros_f32(scratch, tensor_slab, 1, EMBED_DIM);
        memcpy(x->data, emb_vec, (size_t)EMBED_DIM * sizeof(float));

        /* ── 3. Forward through each transformer layer ───────────── */
        Tensor *y = tensor_zeros_f32(scratch, tensor_slab, 1, EMBED_DIM);

        for (int l = 0; l < N_LAYERS; l++) {
            layer_forward(layers[l], scratch, tensor_slab, x, y);

            /*
             * Pointer swap — zero bytes copied, just swap two
             * 8-byte pointer values. x and y are Tensor*, not
             * Tensor. This is the key: we swap handles, not data.
             */
            Tensor *tmp = x;
            x = y;
            y = tmp;
        }

        /* ── 4. Layer norm on final hidden state ─────────────────── */
        layer_norm(x);

        /* ── 5. LM head → logits → argmax → next token ───────────── */
        int next = lm_head(scratch, tensor_slab, x, lm_w);
        generated[step + 1] = next;

        /* ── 6. Print progress ───────────────────────────────────── */
        printf("step %2d: token %3d → %3d  scratch used: %4zu KB\n",
               step, token, next, arena_used(scratch) / 1024);

        token = next;

        /*
         * ── 7. Reset scratch arena — O(1) "garbage collection" ──
         *
         * All tensors allocated in scratch (x, y, Q, K, V, scores,
         * hidden, logits, temporaries) are freed in ONE operation:
         *   ptr = base
         *
         * This is why we separate weight_arena from scratch.
         * KV caches live in weight_arena — they MUST survive resets.
         * Activations live in scratch — they MUST NOT survive.
         */
        arena_reset(scratch);
    }

    clock_gettime(CLOCK_MONOTONIC, &t1);
    double elapsed = (t1.tv_sec - t0.tv_sec)
                   + (t1.tv_nsec - t0.tv_nsec) * 1e-9;

    /* ── Results ─────────────────────────────────────────────────── */
    printf("\nGenerated sequence: ");
    for (int i = 0; i <= SEQ_LEN; i++)
        printf("%d%s", generated[i], i < SEQ_LEN ? " → " : "\n");

    printf("\n%.3f ms total  |  %.3f ms/token  |  %.1f tokens/sec\n",
           elapsed * 1000.0,
           elapsed * 1000.0 / SEQ_LEN,
           SEQ_LEN / elapsed);

    /* ── KV-cache report ──────────────────────────────────────────── */
    printf("\n── KV-Cache state ──\n");
    for (int l = 0; l < N_LAYERS; l++) {
        KVCache *kv = &layers[l]->attn->kv;
        printf("  layer %d: %d/%d tokens  (%.1f KB K + %.1f KB V)\n",
               l, kv->seq_len, kv->max_seq_len,
               tensor_nbytes(kv->k_cache) / 1024.0f,
               tensor_nbytes(kv->v_cache) / 1024.0f);
    }

    /* ── Memory report ────────────────────────────────────────────── */
    printf("\n── Memory report ──\n");
    printf("  weight_arena : %6zu KB used  /  %6zu KB peak\n",
           arena_used(weight_arena) / 1024,
           weight_arena->peak / 1024);
    printf("  scratch      : %6zu B  used  (just reset)\n",
           arena_used(scratch));
    printf("  tensor_slab  : %6zu / %zu headers in use\n",
           tensor_slab->in_use, tensor_slab->capacity);
    printf("  obj_slab     : %6zu / %zu objects in use\n",
           obj_slab->in_use, obj_slab->capacity);

    /* ── Cleanup ──────────────────────────────────────────────────── */
    arena_destroy(weight_arena);
    arena_destroy(scratch);
    slab_destroy(tensor_slab);
    slab_destroy(obj_slab);

    printf("\ndone.\n");
    return 0;
}
