#include "allocator.h"
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <assert.h>

/* ═══════════════════════════════════════════════════════════════════
 * ARENA
 * ═══════════════════════════════════════════════════════════════════ */

Arena *arena_create(size_t capacity)
{
    Arena *a  = malloc(sizeof(Arena));
    if (!a) { perror("arena malloc header"); exit(1); }

    a->base   = malloc(capacity);
    if (!a->base) { perror("arena malloc body"); exit(1); }

    a->ptr    = a->base;
    a->cap    = capacity;
    a->peak   = 0;
    return a;
}

/*
 * arena_alloc — the core of the bump allocator
 *
 * align must be a power of two: 1, 2, 4, 8, 16, 64, 4096 ...
 *
 * The alignment trick in one line:
 *   aligned = (cur + align - 1) & ~(align - 1)
 *
 * Why it works:
 *   ~(align-1) is a bitmask that zeroes the low log2(align) bits.
 *   Adding (align-1) first ensures we round UP, not down.
 *
 * Example with align=8, cur=0x1005:
 *   align-1         = 0x0007
 *   cur + align-1   = 0x100C
 *   ~(align-1)      = 0xFFF8
 *   result          = 0x100C & 0xFFF8 = 0x1008  ✓ (next 8-byte boundary)
 *
 * No division, no modulo — one AND instruction on the critical path.
 */
void *arena_alloc(Arena *a, size_t size, size_t align)
{
    assert(align > 0 && (align & (align - 1)) == 0); /* power of two */

    uintptr_t cur     = (uintptr_t)a->ptr;
    uintptr_t aligned = (cur + (uintptr_t)(align - 1))
                        & ~(uintptr_t)(align - 1);
    uintptr_t end     = aligned + (uintptr_t)size;

    if (end > (uintptr_t)a->base + a->cap) {
        fprintf(stderr,
            "[arena] OOM — requested %zu B, available %zu B\n",
            size, a->cap - arena_used(a));
        exit(1);
    }

    a->ptr = (uint8_t *)end;

    size_t used = arena_used(a);
    if (used > a->peak) a->peak = used;

    /* Zero every allocation — safe default, no double-free surprises */
    memset((void *)aligned, 0, size);
    return (void *)aligned;
}

/*
 * arena_reset — "free" everything in O(1)
 * No individual object frees needed. The entire scratch arena is
 * reset between tokens. This is the key insight: grouping objects
 * by lifetime lets you avoid per-object free entirely.
 */
void arena_reset(Arena *a)
{
    a->ptr = a->base;
    /* Deliberately not zeroing — next alloc zeroes its own region */
}

void arena_destroy(Arena *a)
{
    free(a->base);
    free(a);
}

size_t arena_used(const Arena *a)
{
    return (size_t)(a->ptr - a->base);
}

/* ═══════════════════════════════════════════════════════════════════
 * SLAB
 * ═══════════════════════════════════════════════════════════════════ */

/*
 * slab_create — allocate N objects and thread a free list through them
 *
 * After creation the memory looks like this (obj_size=16, capacity=4):
 *
 * base
 * ┌──────────────────┬──────────────────┬──────────────────┬──────────┐
 * │ next→slot1  pad  │ next→slot2  pad  │ next→slot3  pad  │ next=NULL│
 * └──────────────────┴──────────────────┴──────────────────┴──────────┘
 *  slot0              slot1              slot2              slot3
 *  ^
 *  free_list
 *
 * The pointer stored in each slot takes the first sizeof(SlabFree*)
 * bytes of the slot. When the slot is allocated and returned to the
 * caller, those bytes are overwritten by actual object data.
 */
Slab *slab_create(size_t obj_size, size_t capacity)
{
    /* obj_size must fit at least one pointer */
    if (obj_size < sizeof(SlabFree))
        obj_size = sizeof(SlabFree);

    Slab *s     = malloc(sizeof(Slab));
    if (!s) { perror("slab malloc header"); exit(1); }

    s->base     = malloc(obj_size * capacity);
    if (!s->base) { perror("slab malloc body"); exit(1); }

    s->obj_size = obj_size;
    s->capacity = capacity;
    s->in_use   = 0;

    /*
     * Thread the free list through all slots.
     * Walk with a uint8_t* pointer, stride = obj_size.
     * At each slot, cast to SlabFree* and set .next = next slot.
     */
    uint8_t *p     = (uint8_t *)s->base;
    s->free_list   = (SlabFree *)p;

    for (size_t i = 0; i < capacity - 1; i++) {
        SlabFree *cur  = (SlabFree *)p;
        SlabFree *next = (SlabFree *)(p + obj_size);
        cur->next = next;
        p += obj_size;
    }
    /* Last slot: NULL sentinel marks end of free list */
    ((SlabFree *)p)->next = NULL;

    return s;
}

/*
 * slab_alloc — pop one slot off the free list head
 *
 * Before:  free_list → [slot0 | next→slot1] → [slot1 | next→slot2] → ...
 * After:   free_list → [slot1 | next→slot2] → ...
 *          returns slot0 (zeroed)
 */
void *slab_alloc(Slab *s)
{
    if (!s->free_list) {
        fprintf(stderr, "[slab] full — %zu objects all in use\n",
                s->capacity);
        return NULL;
    }

    SlabFree *slot = s->free_list;       /* take the head              */
    s->free_list   = slot->next;         /* advance head one step      */
    s->in_use++;

    memset(slot, 0, s->obj_size);        /* zero before returning      */
    return (void *)slot;
}

/*
 * slab_free — push one slot back onto the free list head
 *
 * Before:  free_list → [slot2 | ...]
 * After:   free_list → [slot0 | next→slot2] → [slot2 | ...]
 *
 * The first bytes of the returned slot are OVERWRITTEN with the
 * next-pointer. The caller must not use the object after this call.
 */
void slab_free(Slab *s, void *ptr)
{
    if (!ptr) return;

    SlabFree *slot = (SlabFree *)ptr;
    slot->next     = s->free_list;   /* point at old head              */
    s->free_list   = slot;           /* this slot is the new head      */
    s->in_use--;
}

void slab_destroy(Slab *s)
{
    free(s->base);
    free(s);
}
