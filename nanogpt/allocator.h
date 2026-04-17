#ifndef ALLOCATOR_H
#define ALLOCATOR_H

/*
 * allocator.h — Two allocators that power everything
 *
 * ARENA (bump allocator)
 *   One giant malloc. Allocate by bumping a pointer forward.
 *   Free = reset pointer to start. O(1) alloc, O(1) free-all.
 *   Used for: weight storage (never freed), scratch activations
 *             (reset between tokens). Same idea as PyTorch's
 *             CachingAllocator per CUDA stream.
 *
 *   Memory layout:
 *   base                           ptr          base+cap
 *   |----alloc1----|--alloc2--|pad|--alloc3--|...|
 *   ^                              ^
 *   fixed                          moves forward
 *
 * SLAB (fixed-size object pool)
 *   Pre-allocate N objects of the same size. Free list is
 *   threaded THROUGH the free slots themselves (no separate array).
 *   O(1) alloc and free. Zero syscalls after creation.
 *   Used for: Tensor header objects. Same structure as Linux
 *             kernel's slab allocator.
 *
 *   Free list threading — the first bytes of each free slot
 *   hold a pointer to the next free slot:
 *
 *   [slot0: next→slot2][slot1: IN USE][slot2: next→slot4][slot3: IN USE]...
 *    ^
 *    free_list head
 */

#include <stddef.h>
#include <stdint.h>

/* ─── Arena ──────────────────────────────────────────────────────── */

typedef struct {
    uint8_t *base;    /* start of the block                          */
    uint8_t *ptr;     /* bump pointer — current allocation top       */
    size_t   cap;     /* total bytes                                 */
    size_t   peak;    /* high-water mark for diagnostics             */
} Arena;

Arena  *arena_create (size_t capacity);
void   *arena_alloc  (Arena *a, size_t size, size_t align);
void    arena_reset  (Arena *a);       /* free all at once — O(1)   */
void    arena_destroy(Arena *a);
size_t  arena_used   (const Arena *a);

/*
 * ARENA_ALLOC(arena, type, count)
 * Convenience macro: allocates count objects of type, aligned to
 * the type's natural alignment. Compiles to a single function call.
 */
#define ARENA_ALLOC(arena, type, count) \
    ((type *)arena_alloc((arena), sizeof(type)*(count), _Alignof(type)))

/* ─── Slab ───────────────────────────────────────────────────────── */

typedef struct SlabFree {
    struct SlabFree *next;   /* lives INSIDE the free slot           */
} SlabFree;

typedef struct {
    void     *base;          /* raw memory block                     */
    SlabFree *free_list;     /* head of free list                    */
    size_t    obj_size;      /* bytes per object                     */
    size_t    capacity;      /* total number of objects              */
    size_t    in_use;        /* currently allocated                  */
} Slab;

Slab  *slab_create (size_t obj_size, size_t capacity);
void  *slab_alloc  (Slab *s);
void   slab_free   (Slab *s, void *ptr);
void   slab_destroy(Slab *s);

#endif /* ALLOCATOR_H */
