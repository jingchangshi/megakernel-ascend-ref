/* ring.h from DPDK*/
#ifndef __DPDK_RING__
#define __DPDK_RING__
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define CACHELINE_SIZE 64
#define CACHELINE_MASK (CACHELINE_SIZE - 1)
#define MCAT_CACHE_ALIGNED __attribute__((aligned(CACHELINE_SIZE)))
#define MCAT_ALWAYS_INLINE inline __attribute__((always_inline))
#define POWEROF2(x) ((((x)-1) & (x)) == 0)
#define MCAT_ALIGNED(x) __attribute__((aligned(x)))
#define MCAT_PACKED __attribute__((__packed__))
#define RTE_TAILQ_RING_NAME "RTE_RING"

/** enqueue/dequeue behavior types */
enum rte_ring_queue_behavior
{
    /** Enq/Deq a fixed number of items from a ring */
    RTE_RING_QUEUE_FIXED = 0,
    /** Enq/Deq as many items as possible from ring */
    RTE_RING_QUEUE_VARIABLE
};

/** prod/cons sync types */
enum rte_ring_sync_type
{
    RTE_RING_SYNC_MT,     /**< multi-thread safe (default mode) */
    RTE_RING_SYNC_ST,     /**< single thread only */
    RTE_RING_SYNC_MT_RTS, /**< multi-thread relaxed tail sync */
    RTE_RING_SYNC_MT_HTS, /**< multi-thread head/tail sync */
};

/**
 * structures to hold a pair of head/tail values and other metadata.
 * Depending on sync_type format of that structure might be different,
 * but offset for *sync_type* and *tail* values should remain the same.
 */
struct rte_ring_headtail
{
    volatile uint32_t head; /**< prod/consumer head. */
    volatile uint32_t tail; /**< prod/consumer tail. */
    union
    {
        /** sync type of prod/cons */
        enum rte_ring_sync_type sync_type;
        /** deprecated -  True if single prod/cons */
        uint32_t single;
    };
};

union __rte_ring_rts_poscnt
{
    /** raw 8B value to read/write *cnt* and *pos* as one atomic op */
    uint64_t raw MCAT_ALIGNED(8);
    struct
    {
        uint32_t cnt; /**< head/tail reference counter */
        uint32_t pos; /**< head/tail position */
    } val;
};

struct rte_ring_rts_headtail
{
    volatile union __rte_ring_rts_poscnt tail;
    enum rte_ring_sync_type sync_type; /**< sync type of prod/cons */
    uint32_t htd_max;                  /**< max allowed distance between head/tail */
    volatile union __rte_ring_rts_poscnt head;
};

union __rte_ring_hts_pos
{
    /** raw 8B value to read/write *head* and *tail* as one atomic op */
    uint64_t raw MCAT_ALIGNED(8);
    struct
    {
        uint32_t head; /**< head position */
        uint32_t tail; /**< tail position */
    } pos;
};

struct rte_ring_hts_headtail
{
    volatile union __rte_ring_hts_pos ht;
    enum rte_ring_sync_type sync_type; /**< sync type of prod/cons */
};

/**
 * An RTE ring structure.
 *
 * The producer and the consumer have a head and a tail index. The particularity
 * of these index is that they are not between 0 and size(ring). These indexes
 * are between 0 and 2^32, and we mask their value when we access the ring[]
 * field. Thanks to this assumption, we can do subtractions between 2 index
 * values in a modulo-32bit base: that's why the overflow of the indexes is not
 * a problem.
 */
struct rte_ring
{
    char pad MCAT_CACHE_ALIGNED;
    /**< Name of the ring. */
    int flags; /**< Flags supplied at creation. */
    const struct rte_memzone *memzone;
    /**< Memzone, if any, containing the rte_ring */
    uint32_t size;     /**< Size of ring. */
    uint32_t mask;     /**< Mask (size-1) of ring. */
    uint32_t capacity; /**< Usable size of ring */

    char pad0 MCAT_CACHE_ALIGNED; /**< empty cache line */

    /** Ring producer status. */
    union
    {
        struct rte_ring_headtail prod;
        struct rte_ring_hts_headtail hts_prod;
        struct rte_ring_rts_headtail rts_prod;
    } MCAT_CACHE_ALIGNED;

    char pad1 MCAT_CACHE_ALIGNED; /**< empty cache line */

    /** Ring consumer status. */
    union
    {
        struct rte_ring_headtail cons;
        struct rte_ring_hts_headtail hts_cons;
        struct rte_ring_rts_headtail rts_cons;
    } MCAT_CACHE_ALIGNED;

    char pad2 MCAT_CACHE_ALIGNED; /**< empty cache line */
};

#define RING_F_SP_ENQ 0x0001 /**< The default enqueue is "single-producer". */
#define RING_F_SC_DEQ 0x0002 /**< The default dequeue is "single-consumer". */
/**
 * Ring is to hold exactly requested number of entries.
 * Without this flag set, the ring size requested must be a power of 2, and the
 * usable space will be that size - 1. With the flag, the requested size will
 * be rounded up to the next power of two, but the usable space will be exactly
 * that requested. Worst case, if a power-of-2 size is requested, half the
 * ring space will be wasted.
 */
#define RING_F_EXACT_SZ 0x0004
#define RTE_RING_SZ_MASK (0x7fffffffU) /**< Ring size mask */

#define RING_F_MP_RTS_ENQ 0x0008 /**< The default enqueue is "MP RTS". */
#define RING_F_MC_RTS_DEQ 0x0010 /**< The default dequeue is "MC RTS". */

#define RING_F_MP_HTS_ENQ 0x0020 /**< The default enqueue is "MP HTS". */
#define RING_F_MC_HTS_DEQ 0x0040 /**< The default dequeue is "MC HTS". */

#define RING_F_MASK (RING_F_SP_ENQ | RING_F_SC_DEQ | RING_F_EXACT_SZ | \
                     RING_F_MP_RTS_ENQ | RING_F_MC_RTS_DEQ |           \
                     RING_F_MP_HTS_ENQ | RING_F_MC_HTS_DEQ)

#define HTD_MAX_DEF 8

static inline uint32_t rte_combine32ms1b(uint32_t x)
{
    x |= x >> 1;
    x |= x >> 2;
    x |= x >> 4;
    x |= x >> 8;
    x |= x >> 16;

    return x;
}

static inline uint32_t rte_align32pow2(uint32_t x)
{
    x--;
    x = rte_combine32ms1b(x);

    return x + 1;
}

#if defined(__x86_64__)
static inline void rte_pause(void)
{
    _mm_pause();
}
#elif defined(__arm64__) || defined(__aarch64__)
static inline void rte_pause(void)
{
    asm volatile("yield" ::
                     : "memory");
}
#else
#error "unsupported arch"
#endif

/* return the size of memory occupied by a ring */
static inline int64_t rte_ring_get_memsize_elem(unsigned int count)
{
    int64_t sz;

    /* count must be a power of 2 */
    if ((!POWEROF2(count)) || (count > RTE_RING_SZ_MASK))
    {
        p_err("Requested number of elements is invalid, must be power of 2, and not exceed %u\n",
              RTE_RING_SZ_MASK);
        return -EINVAL;
    }

    sz = sizeof(struct rte_ring) + count * sizeof(void *);
    sz = ALIGN_UP(sz, CACHELINE_SIZE);
    return sz;
}

/*
 * helper function, calculates sync_type values for prod and cons
 * based on input flags. Returns zero at success or negative
 * errno value otherwise.
 */
static inline int get_sync_type(uint32_t flags, enum rte_ring_sync_type *prod_st,
                                enum rte_ring_sync_type *cons_st)
{
    static const uint32_t prod_st_flags =
            (RING_F_SP_ENQ | RING_F_MP_RTS_ENQ | RING_F_MP_HTS_ENQ);
    static const uint32_t cons_st_flags =
            (RING_F_SC_DEQ | RING_F_MC_RTS_DEQ | RING_F_MC_HTS_DEQ);

    switch (flags & prod_st_flags)
    {
        case 0:
            *prod_st = RTE_RING_SYNC_MT;
            break;
        case RING_F_SP_ENQ:
            *prod_st = RTE_RING_SYNC_ST;
            break;
        case RING_F_MP_RTS_ENQ:
            *prod_st = RTE_RING_SYNC_MT_RTS;
            break;
        case RING_F_MP_HTS_ENQ:
            *prod_st = RTE_RING_SYNC_MT_HTS;
            break;
        default:
            return -EINVAL;
    }

    switch (flags & cons_st_flags)
    {
        case 0:
            *cons_st = RTE_RING_SYNC_MT;
            break;
        case RING_F_SC_DEQ:
            *cons_st = RTE_RING_SYNC_ST;
            break;
        case RING_F_MC_RTS_DEQ:
            *cons_st = RTE_RING_SYNC_MT_RTS;
            break;
        case RING_F_MC_HTS_DEQ:
            *cons_st = RTE_RING_SYNC_MT_HTS;
            break;
        default:
            return -EINVAL;
    }

    return 0;
}

static inline int
rte_ring_set_prod_htd_max(struct rte_ring *r, uint32_t v)
{
    if (r->prod.sync_type != RTE_RING_SYNC_MT_RTS)
        return -ENOTSUP;

    r->rts_prod.htd_max = v;
    return 0;
}

static inline int
rte_ring_set_cons_htd_max(struct rte_ring *r, uint32_t v)
{
    if (r->cons.sync_type != RTE_RING_SYNC_MT_RTS)
        return -ENOTSUP;

    r->rts_cons.htd_max = v;
    return 0;
}

static inline int rte_ring_init(struct rte_ring *r, unsigned int count,
                                unsigned int flags)
{
    int ret;

    /* compilation-time checks */
    static_assert((sizeof(struct rte_ring) &
                   CACHELINE_MASK) == 0,
                  "");
    static_assert((offsetof(struct rte_ring, cons) &
            CACHELINE_MASK) == 0,
            "");
    static_assert((offsetof(struct rte_ring, prod) &
            CACHELINE_MASK) == 0,
            "");

    static_assert(offsetof(struct rte_ring_headtail, sync_type) ==
    offsetof(struct rte_ring_hts_headtail, sync_type),
    "");
    static_assert(offsetof(struct rte_ring_headtail, tail) ==
    offsetof(struct rte_ring_hts_headtail, ht.pos.tail),
    "");

    static_assert(offsetof(struct rte_ring_headtail, sync_type) ==
    offsetof(struct rte_ring_rts_headtail, sync_type),
    "");
    static_assert(offsetof(struct rte_ring_headtail, tail) ==
    offsetof(struct rte_ring_rts_headtail, tail.val.pos),
    "");

    /* future proof flags, only allow supported values */
    if (flags & ~RING_F_MASK)
    {
        p_err("Unsupported flags requested %#x\n", flags);
        return -EINVAL;
    }

    /* init the ring structure */
    memset((void *)r, 0, sizeof(*r));
    r->flags = flags;
    ret = get_sync_type(flags, &r->prod.sync_type, &r->cons.sync_type);
    if (ret != 0)
        return ret;

    if (flags & RING_F_EXACT_SZ)
    {
        r->size = rte_align32pow2(count + 1);
        r->mask = r->size - 1;
        r->capacity = count;
    }
    else
    {
        if ((!POWEROF2(count)) || (count > RTE_RING_SZ_MASK))
        {
            p_err("Requested size is invalid, must be power of 2, and not exceed the size limit %u\n",
                  RTE_RING_SZ_MASK);
            return -EINVAL;
        }
        r->size = count;
        r->mask = count - 1;
        r->capacity = r->mask;
    }

    /* set default values for head-tail distance */
    if (flags & RING_F_MP_RTS_ENQ)
        rte_ring_set_prod_htd_max(r, r->capacity / HTD_MAX_DEF);
    if (flags & RING_F_MC_RTS_DEQ)
        rte_ring_set_cons_htd_max(r, r->capacity / HTD_MAX_DEF);

    return 0;
}

/* create the ring */
static inline struct rte_ring *rte_ring_create(uint32_t count, uint32_t flags)
{
    int64_t ring_size;
    struct rte_ring *r;
    count = rte_align32pow2(count + 1);
    ring_size = rte_ring_get_memsize_elem(count);
    if (ring_size < 0)
        return NULL;
    //r = (struct rte_ring *)allocator.alloc(ring_size, numa_id);
    r = (struct rte_ring *)aligned_alloc(128, ring_size);
    if (r)
    {
        rte_ring_init(r, count, flags);
    }
    else
    {
        p_err("Cannot reserve memory\n");
    }
    return r;
}

static inline struct rte_ring *rte_ring_create(uint32_t count, uint32_t flags, int8_t* pool)
{
    int64_t ring_size;
    struct rte_ring *r;
    count = rte_align32pow2(count + 1);
    ring_size = rte_ring_get_memsize_elem(count);
    if (ring_size < 0)
        return NULL;
    //r = (struct rte_ring *)allocator.alloc(ring_size, numa_id);
    // r = (struct rte_ring *)aligned_alloc(128, ring_size);
    if (ring_size > MAX_BYTE_SIZE) {
        p_debug("ring_size %d MAX_BYTE_SIZE %d", ring_size, MAX_BYTE_SIZE);
        exit(-1);
    } 
    r = (struct rte_ring *)(pool);
    if (r)
    {
        rte_ring_init(r, count, flags);
    }
    else
    {
        p_err("Cannot reserve memory\n");
    }
    return r;
}

static MCAT_ALWAYS_INLINE void
rte_wait_until_equal_32(volatile uint32_t *addr, uint32_t expected,
                        int memorder)
{
    p_assert(memorder == __ATOMIC_ACQUIRE || memorder == __ATOMIC_RELAXED);

    while (__atomic_load_n(addr, memorder) != expected)
        rte_pause();
}

static MCAT_ALWAYS_INLINE void
__rte_ring_update_tail(struct rte_ring_headtail *ht, uint32_t old_val,
                       uint32_t new_val, uint32_t single, uint32_t enqueue)
{
    UNUSED(enqueue);

    /*
     * If there are other enqueues/dequeues in progress that preceded us,
     * we need to wait for them to complete
     */
    if (!single)
        rte_wait_until_equal_32(&ht->tail, old_val, __ATOMIC_RELAXED);

    __atomic_store_n(&ht->tail, new_val, __ATOMIC_RELEASE);
}

static MCAT_ALWAYS_INLINE unsigned int
__rte_ring_move_prod_head(struct rte_ring *r, unsigned int is_sp,
                          unsigned int n, enum rte_ring_queue_behavior behavior,
                          uint32_t *old_head, uint32_t *new_head,
                          uint32_t *free_entries)
{
    const uint32_t capacity = r->capacity;
    uint32_t cons_tail;
    unsigned int max = n;
    int success;

    *old_head = __atomic_load_n(&r->prod.head, __ATOMIC_RELAXED);
    do
    {
        /* Reset n to the initial burst count */
        n = max;

        /* Ensure the head is read before tail */
        __atomic_thread_fence(__ATOMIC_ACQUIRE);

        /* load-acquire synchronize with store-release of ht->tail
         * in update_tail.
         */
        cons_tail = __atomic_load_n(&r->cons.tail,
                                    __ATOMIC_ACQUIRE);

        /* The subtraction is done between two unsigned 32bits value
         * (the result is always modulo 32 bits even if we have
         * *old_head > cons_tail). So 'free_entries' is always between 0
         * and capacity (which is < size).
         */
        *free_entries = (capacity + cons_tail - *old_head);

        /* check that we have enough room in ring */
        if (unlikely(n > *free_entries))
            n = (behavior == RTE_RING_QUEUE_FIXED) ? 0 : *free_entries;

        if (n == 0)
            return 0;

        *new_head = *old_head + n;
        if (is_sp)
            r->prod.head = *new_head, success = 1;
        else
            /* on failure, *old_head is updated */
            success = __atomic_compare_exchange_n(&r->prod.head,
                                                  old_head, *new_head,
                                                  0, __ATOMIC_RELAXED,
                                                  __ATOMIC_RELAXED);
    } while (unlikely(success == 0));
    return n;
}

static MCAT_ALWAYS_INLINE unsigned int
__rte_ring_move_cons_head(struct rte_ring *r, int is_sc,
                          unsigned int n, enum rte_ring_queue_behavior behavior,
                          uint32_t *old_head, uint32_t *new_head,
                          uint32_t *entries)
{
    unsigned int max = n;
    uint32_t prod_tail;
    int success;

    /* move cons.head atomically */
    *old_head = __atomic_load_n(&r->cons.head, __ATOMIC_RELAXED);
    do
    {
        /* Restore n as it may change every loop */
        n = max;

        /* Ensure the head is read before tail */
        __atomic_thread_fence(__ATOMIC_ACQUIRE);

        /* this load-acquire synchronize with store-release of ht->tail
         * in update_tail.
         */
        prod_tail = __atomic_load_n(&r->prod.tail,
                                    __ATOMIC_ACQUIRE);

        /* The subtraction is done between two unsigned 32bits value
         * (the result is always modulo 32 bits even if we have
         * cons_head > prod_tail). So 'entries' is always between 0
         * and size(ring)-1.
         */
        *entries = (prod_tail - *old_head);

        /* Set the actual entries for dequeue */
        if (n > *entries)
            n = (behavior == RTE_RING_QUEUE_FIXED) ? 0 : *entries;

        if (unlikely(n == 0))
            return 0;

        *new_head = *old_head + n;
        if (is_sc)
            r->cons.head = *new_head, success = 1;
        else
            /* on failure, *old_head will be updated */
            success = __atomic_compare_exchange_n(&r->cons.head,
                                                  old_head, *new_head,
                                                  0, __ATOMIC_RELAXED,
                                                  __ATOMIC_RELAXED);
    } while (unlikely(success == 0));
    return n;
}

static MCAT_ALWAYS_INLINE void
__rte_ring_enqueue_elems_64(struct rte_ring *r, uint32_t prod_head,
                            const void *obj_table, uint32_t n)
{
    unsigned int i;
    const uint32_t size = r->size;
    uint32_t idx = prod_head & r->mask;
    uint64_t *ring = (uint64_t *)&r[1];
    const uint64_t *obj = (const uint64_t *)obj_table;
    if (likely(idx + n < size))
    {
        for (i = 0; i < (n & ~0x3); i += 4, idx += 4)
        {
            ring[idx] = obj[i];
            ring[idx + 1] = obj[i + 1];
            ring[idx + 2] = obj[i + 2];
            ring[idx + 3] = obj[i + 3];
        }
        switch (n & 0x3)
        {
            case 3:
                ring[idx++] = obj[i++]; /* fallthrough */
            case 2:
                ring[idx++] = obj[i++]; /* fallthrough */
            case 1:
                ring[idx++] = obj[i++];
        }
    }
    else
    {
        for (i = 0; idx < size; i++, idx++)
            ring[idx] = obj[i];
        /* Start at the beginning */
        for (idx = 0; i < n; i++, idx++)
            ring[idx] = obj[i];
    }
}

static MCAT_ALWAYS_INLINE void
__rte_ring_enqueue_elems(struct rte_ring *r, uint32_t prod_head,
                         const void *obj_table, uint32_t esize, uint32_t num)
{
    /* 8B and 16B copies implemented individually to retain
     * the current performance.
     */
    if (esize == 8)
        __rte_ring_enqueue_elems_64(r, prod_head, obj_table, num);
    else
        p_assert(0);
}

static MCAT_ALWAYS_INLINE unsigned int
__rte_ring_do_enqueue_elem(struct rte_ring *r, const void *obj_table,
                           unsigned int esize, unsigned int n,
                           enum rte_ring_queue_behavior behavior, unsigned int is_sp,
                           unsigned int *free_space)
{
    uint32_t prod_head, prod_next;
    uint32_t free_entries;

    n = __rte_ring_move_prod_head(r, is_sp, n, behavior,
                                  &prod_head, &prod_next, &free_entries);
    if (n == 0)
        goto end;

    __rte_ring_enqueue_elems(r, prod_head, obj_table, esize, n);

    __rte_ring_update_tail(&r->prod, prod_head, prod_next, is_sp, 1);
    end:
    if (free_space != NULL)
        *free_space = free_entries - n;
    return n;
}

static MCAT_ALWAYS_INLINE unsigned int
rte_ring_mp_enqueue_bulk_elem(struct rte_ring *r, const void *obj_table,
                              unsigned int esize, unsigned int n, unsigned int *free_space)
{
    return __rte_ring_do_enqueue_elem(r, obj_table, esize, n,
                                      RTE_RING_QUEUE_FIXED, RTE_RING_SYNC_MT, free_space);
}

static MCAT_ALWAYS_INLINE unsigned int
rte_ring_sp_enqueue_bulk_elem(struct rte_ring *r, const void *obj_table,
                              unsigned int esize, unsigned int n, unsigned int *free_space)
{
    return __rte_ring_do_enqueue_elem(r, obj_table, esize, n,
                                      RTE_RING_QUEUE_FIXED, RTE_RING_SYNC_ST, free_space);
}

static MCAT_ALWAYS_INLINE void
__rte_ring_hts_head_wait(const struct rte_ring_hts_headtail *ht,
                         union __rte_ring_hts_pos *p)
{
    while (p->pos.head != p->pos.tail)
    {
        rte_pause();
        p->raw = __atomic_load_n(&ht->ht.raw, __ATOMIC_ACQUIRE);
    }
}

static MCAT_ALWAYS_INLINE unsigned int
__rte_ring_hts_move_prod_head(struct rte_ring *r, unsigned int num,
                              enum rte_ring_queue_behavior behavior, uint32_t *old_head,
                              uint32_t *free_entries)
{
    uint32_t n;
    union __rte_ring_hts_pos np, op;

    const uint32_t capacity = r->capacity;

    op.raw = __atomic_load_n(&r->hts_prod.ht.raw, __ATOMIC_ACQUIRE);

    do
    {
        /* Reset n to the initial burst count */
        n = num;

        /*
         * wait for tail to be equal to head,
         * make sure that we read prod head/tail *before*
         * reading cons tail.
         */
        __rte_ring_hts_head_wait(&r->hts_prod, &op);

        /*
         *  The subtraction is done between two unsigned 32bits value
         * (the result is always modulo 32 bits even if we have
         * *old_head > cons_tail). So 'free_entries' is always between 0
         * and capacity (which is < size).
         */
        *free_entries = capacity + r->cons.tail - op.pos.head;

        /* check that we have enough room in ring */
        if (unlikely(n > *free_entries))
            n = (behavior == RTE_RING_QUEUE_FIXED) ? 0 : *free_entries;

        if (n == 0)
            break;

        np.pos.tail = op.pos.tail;
        np.pos.head = op.pos.head + n;

        /*
         * this CAS(ACQUIRE, ACQUIRE) serves as a hoist barrier to prevent:
         *  - OOO reads of cons tail value
         *  - OOO copy of elems from the ring
         */
    } while (__atomic_compare_exchange_n(&r->hts_prod.ht.raw,
                                         &op.raw, np.raw,
                                         0, __ATOMIC_ACQUIRE, __ATOMIC_ACQUIRE) == 0);

    *old_head = op.pos.head;
    return n;
}

static MCAT_ALWAYS_INLINE void
__rte_ring_hts_update_tail(struct rte_ring_hts_headtail *ht, uint32_t old_tail,
                           uint32_t num, uint32_t enqueue)
{
    uint32_t tail;

    UNUSED(enqueue);

    tail = old_tail + num;
    __atomic_store_n(&ht->ht.pos.tail, tail, __ATOMIC_RELEASE);
}

static MCAT_ALWAYS_INLINE unsigned int
__rte_ring_do_hts_enqueue_elem(struct rte_ring *r, const void *obj_table,
                               uint32_t esize, uint32_t n, enum rte_ring_queue_behavior behavior,
                               uint32_t *free_space)
{
    uint32_t free, head;

    n = __rte_ring_hts_move_prod_head(r, n, behavior, &head, &free);

    if (n != 0)
    {
        __rte_ring_enqueue_elems(r, head, obj_table, esize, n);
        __rte_ring_hts_update_tail(&r->hts_prod, head, n, 1);
    }

    if (free_space != NULL)
        *free_space = free - n;
    return n;
}

static MCAT_ALWAYS_INLINE unsigned int
rte_ring_mp_hts_enqueue_bulk_elem(struct rte_ring *r, const void *obj_table,
                                  unsigned int esize, unsigned int n, unsigned int *free_space)
{
    return __rte_ring_do_hts_enqueue_elem(r, obj_table, esize, n,
                                          RTE_RING_QUEUE_FIXED, free_space);
}

static MCAT_ALWAYS_INLINE unsigned int
rte_ring_enqueue_bulk_elem(struct rte_ring *r, const void *obj_table,
                           unsigned int esize, unsigned int n, unsigned int *free_space)
{
    switch (r->prod.sync_type)
    {
        case RTE_RING_SYNC_MT:
            return rte_ring_mp_enqueue_bulk_elem(r, obj_table, esize, n,
                                                 free_space);
        case RTE_RING_SYNC_ST:
            return rte_ring_sp_enqueue_bulk_elem(r, obj_table, esize, n,
                                                 free_space);
        case RTE_RING_SYNC_MT_HTS:
            return rte_ring_mp_hts_enqueue_bulk_elem(r, obj_table, esize, n,
                                                     free_space);
        case RTE_RING_SYNC_MT_RTS:
            p_assert(0);
    }

    /* valid ring should never reach this point */
    p_assert(0);
    if (free_space != NULL)
        *free_space = 0;
    return 0;
}

static MCAT_ALWAYS_INLINE int
rte_ring_enqueue_elem(struct rte_ring *r, void *obj, unsigned int esize)
{
    return rte_ring_enqueue_bulk_elem(r, obj, esize, 1, NULL) ? 0 : -ENOBUFS;
}

static MCAT_ALWAYS_INLINE int rte_ring_enqueue(struct rte_ring *r, void *obj)
{
    return rte_ring_enqueue_elem(r, &obj, sizeof(void *));
}

static MCAT_ALWAYS_INLINE unsigned int
rte_ring_mp_enqueue_burst_elem(struct rte_ring *r, const void *obj_table,
                               unsigned int esize, unsigned int n, unsigned int *free_space)
{
    return __rte_ring_do_enqueue_elem(r, obj_table, esize, n,
                                      RTE_RING_QUEUE_VARIABLE, RTE_RING_SYNC_MT, free_space);
}

static MCAT_ALWAYS_INLINE unsigned int
rte_ring_sp_enqueue_burst_elem(struct rte_ring *r, const void *obj_table,
                               unsigned int esize, unsigned int n, unsigned int *free_space)
{
    return __rte_ring_do_enqueue_elem(r, obj_table, esize, n,
                                      RTE_RING_QUEUE_VARIABLE, RTE_RING_SYNC_ST, free_space);
}

static MCAT_ALWAYS_INLINE unsigned int
rte_ring_mp_hts_enqueue_burst_elem(struct rte_ring *r, const void *obj_table,
                                   unsigned int esize, unsigned int n, unsigned int *free_space)
{
    return __rte_ring_do_hts_enqueue_elem(r, obj_table, esize, n,
                                          RTE_RING_QUEUE_VARIABLE, free_space);
}

static MCAT_ALWAYS_INLINE unsigned int
rte_ring_enqueue_burst_elem(struct rte_ring *r, const void *obj_table,
                            unsigned int esize, unsigned int n, unsigned int *free_space)
{
    switch (r->prod.sync_type)
    {
        case RTE_RING_SYNC_MT:
            return rte_ring_mp_enqueue_burst_elem(r, obj_table, esize, n,
                                                  free_space);
        case RTE_RING_SYNC_ST:
            return rte_ring_sp_enqueue_burst_elem(r, obj_table, esize, n,
                                                  free_space);
        case RTE_RING_SYNC_MT_HTS:
            return rte_ring_mp_hts_enqueue_burst_elem(r, obj_table, esize,
                                                      n, free_space);
        case RTE_RING_SYNC_MT_RTS:
            p_assert(0);
    }

    /* valid ring should never reach this point */
    p_assert(0);
    if (free_space != NULL)
        *free_space = 0;
    return 0;
}

static MCAT_ALWAYS_INLINE unsigned int
rte_ring_enqueue_burst(struct rte_ring *r, void *const *obj_table,
                       unsigned int n, unsigned int *free_space)
{
    return rte_ring_enqueue_burst_elem(r, obj_table, sizeof(void *),
                                       n, free_space);
}

static MCAT_ALWAYS_INLINE void
__rte_ring_dequeue_elems_64(struct rte_ring *r, uint32_t prod_head,
                            void *obj_table, uint32_t n)
{
    unsigned int i;
    const uint32_t size = r->size;
    uint32_t idx = prod_head & r->mask;
    uint64_t *ring = (uint64_t *)&r[1];
    uint64_t *obj = (uint64_t *)obj_table;
    if (likely(idx + n < size))
    {
        for (i = 0; i < (n & ~0x3); i += 4, idx += 4)
        {
            obj[i] = ring[idx];
            obj[i + 1] = ring[idx + 1];
            obj[i + 2] = ring[idx + 2];
            obj[i + 3] = ring[idx + 3];
        }
        switch (n & 0x3)
        {
            case 3:
                obj[i++] = ring[idx++]; /* fallthrough */
            case 2:
                obj[i++] = ring[idx++]; /* fallthrough */
            case 1:
                obj[i++] = ring[idx++]; /* fallthrough */
        }
    }
    else
    {
        for (i = 0; idx < size; i++, idx++)
            obj[i] = ring[idx];
        /* Start at the beginning */
        for (idx = 0; i < n; i++, idx++)
            obj[i] = ring[idx];
    }
}

static MCAT_ALWAYS_INLINE void
__rte_ring_dequeue_elems(struct rte_ring *r, uint32_t cons_head,
                         void *obj_table, uint32_t esize, uint32_t num)
{
    /* 8B and 16B copies implemented individually to retain
     * the current performance.
     */
    if (esize == 8)
        __rte_ring_dequeue_elems_64(r, cons_head, obj_table, num);
    else
        p_assert(0);
}

static MCAT_ALWAYS_INLINE unsigned int
__rte_ring_do_dequeue_elem(struct rte_ring *r, void *obj_table,
                           unsigned int esize, unsigned int n,
                           enum rte_ring_queue_behavior behavior, unsigned int is_sc,
                           unsigned int *available)
{
    uint32_t cons_head, cons_next;
    uint32_t entries;

    n = __rte_ring_move_cons_head(r, (int)is_sc, n, behavior,
                                  &cons_head, &cons_next, &entries);
    if (n == 0)
        goto end;

    __rte_ring_dequeue_elems(r, cons_head, obj_table, esize, n);

    __rte_ring_update_tail(&r->cons, cons_head, cons_next, is_sc, 0);

    end:
    if (available != NULL)
        *available = entries - n;
    return n;
}

static MCAT_ALWAYS_INLINE unsigned int
rte_ring_sc_dequeue_bulk_elem(struct rte_ring *r, void *obj_table,
                              unsigned int esize, unsigned int n, unsigned int *available)
{
    return __rte_ring_do_dequeue_elem(r, obj_table, esize, n,
                                      RTE_RING_QUEUE_FIXED, RTE_RING_SYNC_ST, available);
}

static MCAT_ALWAYS_INLINE unsigned int
rte_ring_mc_dequeue_bulk_elem(struct rte_ring *r, void *obj_table,
                              unsigned int esize, unsigned int n, unsigned int *available)
{
    return __rte_ring_do_dequeue_elem(r, obj_table, esize, n,
                                      RTE_RING_QUEUE_FIXED, RTE_RING_SYNC_MT, available);
}

static MCAT_ALWAYS_INLINE unsigned int
__rte_ring_hts_move_cons_head(struct rte_ring *r, unsigned int num,
                              enum rte_ring_queue_behavior behavior, uint32_t *old_head,
                              uint32_t *entries)
{
    uint32_t n;
    union __rte_ring_hts_pos np, op;

    op.raw = __atomic_load_n(&r->hts_cons.ht.raw, __ATOMIC_ACQUIRE);

    /* move cons.head atomically */
    do
    {
        /* Restore n as it may change every loop */
        n = num;

        /*
         * wait for tail to be equal to head,
         * make sure that we read cons head/tail *before*
         * reading prod tail.
         */
        __rte_ring_hts_head_wait(&r->hts_cons, &op);

        /* The subtraction is done between two unsigned 32bits value
         * (the result is always modulo 32 bits even if we have
         * cons_head > prod_tail). So 'entries' is always between 0
         * and size(ring)-1.
         */
        *entries = r->prod.tail - op.pos.head;

        /* Set the actual entries for dequeue */
        if (n > *entries)
            n = (behavior == RTE_RING_QUEUE_FIXED) ? 0 : *entries;

        if (unlikely(n == 0))
            break;

        np.pos.tail = op.pos.tail;
        np.pos.head = op.pos.head + n;

        /*
         * this CAS(ACQUIRE, ACQUIRE) serves as a hoist barrier to prevent:
         *  - OOO reads of prod tail value
         *  - OOO copy of elems from the ring
         */
    } while (__atomic_compare_exchange_n(&r->hts_cons.ht.raw,
                                         &op.raw, np.raw,
                                         0, __ATOMIC_ACQUIRE, __ATOMIC_ACQUIRE) == 0);

    *old_head = op.pos.head;
    return n;
}

static MCAT_ALWAYS_INLINE unsigned int
__rte_ring_do_hts_dequeue_elem(struct rte_ring *r, void *obj_table,
                               uint32_t esize, uint32_t n, enum rte_ring_queue_behavior behavior,
                               uint32_t *available)
{
    uint32_t entries, head;

    n = __rte_ring_hts_move_cons_head(r, n, behavior, &head, &entries);

    if (n != 0)
    {
        __rte_ring_dequeue_elems(r, head, obj_table, esize, n);
        __rte_ring_hts_update_tail(&r->hts_cons, head, n, 0);
    }

    if (available != NULL)
        *available = entries - n;
    return n;
}

static MCAT_ALWAYS_INLINE unsigned int
rte_ring_mc_hts_dequeue_bulk_elem(struct rte_ring *r, void *obj_table,
                                  unsigned int esize, unsigned int n, unsigned int *available)
{
    return __rte_ring_do_hts_dequeue_elem(r, obj_table, esize, n,
                                          RTE_RING_QUEUE_FIXED, available);
}

static MCAT_ALWAYS_INLINE unsigned int
rte_ring_dequeue_bulk_elem(struct rte_ring *r, void *obj_table,
                           unsigned int esize, unsigned int n, unsigned int *available)
{
    switch (r->cons.sync_type)
    {
        case RTE_RING_SYNC_MT:
            return rte_ring_mc_dequeue_bulk_elem(r, obj_table, esize, n,
                                                 available);
        case RTE_RING_SYNC_ST:
            return rte_ring_sc_dequeue_bulk_elem(r, obj_table, esize, n,
                                                 available);
        case RTE_RING_SYNC_MT_HTS:
            return rte_ring_mc_hts_dequeue_bulk_elem(r, obj_table, esize,
                                                     n, available);
        case RTE_RING_SYNC_MT_RTS:
            p_assert(0);
    }

    /* valid ring should never reach this point */
    p_assert(0);
    if (available != NULL)
        *available = 0;
    return 0;
}

static MCAT_ALWAYS_INLINE int
rte_ring_dequeue_elem(struct rte_ring *r, void *obj_p, unsigned int esize)
{
    return rte_ring_dequeue_bulk_elem(r, obj_p, esize, 1, NULL) ? 0 : -ENOENT;
}

static MCAT_ALWAYS_INLINE int
rte_ring_dequeue(struct rte_ring *r, void **obj_p)
{
    return rte_ring_dequeue_elem(r, obj_p, sizeof(void *));
}

static MCAT_ALWAYS_INLINE unsigned int
rte_ring_mc_dequeue_burst_elem(struct rte_ring *r, void *obj_table,
                               unsigned int esize, unsigned int n, unsigned int *available)
{
    return __rte_ring_do_dequeue_elem(r, obj_table, esize, n,
                                      RTE_RING_QUEUE_VARIABLE, RTE_RING_SYNC_MT, available);
}

static MCAT_ALWAYS_INLINE unsigned int
rte_ring_sc_dequeue_burst_elem(struct rte_ring *r, void *obj_table,
                               unsigned int esize, unsigned int n, unsigned int *available)
{
    return __rte_ring_do_dequeue_elem(r, obj_table, esize, n,
                                      RTE_RING_QUEUE_VARIABLE, RTE_RING_SYNC_ST, available);
}

static MCAT_ALWAYS_INLINE unsigned int
rte_ring_mc_hts_dequeue_burst_elem(struct rte_ring *r, void *obj_table,
                                   unsigned int esize, unsigned int n, unsigned int *available)
{
    return __rte_ring_do_hts_dequeue_elem(r, obj_table, esize, n,
                                          RTE_RING_QUEUE_VARIABLE, available);
}

static MCAT_ALWAYS_INLINE unsigned int
rte_ring_dequeue_burst_elem(struct rte_ring *r, void *obj_table,
                            unsigned int esize, unsigned int n, unsigned int *available)
{
    switch (r->cons.sync_type)
    {
        case RTE_RING_SYNC_MT:
            return rte_ring_mc_dequeue_burst_elem(r, obj_table, esize, n,
                                                  available);
        case RTE_RING_SYNC_ST:
            return rte_ring_sc_dequeue_burst_elem(r, obj_table, esize, n,
                                                  available);
        case RTE_RING_SYNC_MT_HTS:
            return rte_ring_mc_hts_dequeue_burst_elem(r, obj_table, esize,
                                                      n, available);
        case RTE_RING_SYNC_MT_RTS:
            p_assert(0);
    }

    /* valid ring should never reach this point */
    p_assert(0);
    if (available != NULL)
        *available = 0;
    return 0;
}

static MCAT_ALWAYS_INLINE unsigned int
rte_ring_dequeue_burst(struct rte_ring *r, void **obj_table,
                       unsigned int n, unsigned int *available)
{
    return rte_ring_dequeue_burst_elem(r, obj_table, sizeof(void *),
                                       n, available);
}

// scsp mempool
/*
struct rte_scsp_mempool
{
    rte_ring *r;
    void *buf;
    size_t ele_size;
    char *data_ptr;
    NumaAllocator *allocator;
};

static inline int32_t rte_spsc_mempool_get_ele_id(rte_scsp_mempool *pool, void *ele)
{
    int32_t id = (int32_t)(((char *)ele - pool->data_ptr) / pool->ele_size);
    return id;
}

static inline rte_scsp_mempool *rte_scsp_mempool_create(int64_t n, size_t size, NumaAllocator &allocator, int32_t numa_id, int32_t align = -1)
{
    if (align != -1)
    {
        p_assert(POWEROF2(align));
        size = ALIGN_UP(size, align);
    }
    rte_ring *r = rte_ring_create(n, RING_F_SC_DEQ | RING_F_SP_ENQ, allocator, numa_id);
    p_assert(r);
    rte_scsp_mempool *pool = (rte_scsp_mempool *)allocator.alloc(
            sizeof(rte_scsp_mempool), numa_id);
    pool->r = r;
    pool->allocator = &allocator;

    pool->buf = allocator.alloc(
            size * n + (align == -1 ? 0 : align), numa_id);
    char *data_ptr = align == -1 ? (char *)pool->buf : (char *)ALIGN_UP((uint64_t)pool->buf, align);
    pool->data_ptr = data_ptr;
    pool->ele_size = size;

    for (int i = 0; i < n; i++)
    {
        p_err_assert(0 == rte_ring_enqueue(r, &data_ptr[i * size]), "%d", i);
    }
    return pool;
}

static inline void *rte_scsp_mempool_get(rte_scsp_mempool *pool)
{
    void *p;
    p_assert(0 == rte_ring_dequeue(pool->r, &p));
    return p;
}

static inline void rte_scsp_mempool_put(rte_scsp_mempool *pool, void *ele)
{
    p_assert(0 == rte_ring_enqueue(pool->r, ele));
}

static inline void rte_scsp_mempool_free(rte_scsp_mempool *pool)
{
    p_assert(pool);
    pool->allocator->free(pool->buf);
    pool->allocator->free(pool);
}*/
#endif




// This is free and unencumbered software released into the public domain under The Unlicense (http://unlicense.org/)
// main repo: https://github.com/wangyi-fudan/wyhash
// author: 王一 Wang Yi <godspeed_china@yeah.net>
// contributors: Reini Urban, Dietrich Epp, Joshua Haberman, Tommy Ettinger, Daniel Lemire, Otmar Ertl, cocowalla, leo-yuriev, Diego Barrios Romero, paulie-g, dumblob, Yann Collet, ivte-ms, hyb, James Z.M. Gao, easyaspi314 (Devin), TheOneric

/* quick example:
   string s="fjsakfdsjkf";
   uint64_t hash=wyhash(s.c_str(), s.size(), 0, _wyp);
*/

#ifndef wyhash_final_version_4
#define wyhash_final_version_4

#ifndef WYHASH_CONDOM
// protections that produce different results:
// 1: normal valid behavior
// 2: extra protection against entropy loss (probability=2^-63), aka. "blind multiplication"
#define WYHASH_CONDOM 1
#endif

#ifndef WYHASH_32BIT_MUM
// 0: normal version, slow on 32 bit systems
// 1: faster on 32 bit systems but produces different results, incompatible with wy2u0k function
#define WYHASH_32BIT_MUM 0
#endif

// includes
#include <stdint.h>
#include <string.h>
#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
#pragma intrinsic(_umul128)
#endif

// likely and unlikely macros
#if defined(__GNUC__) || defined(__INTEL_COMPILER) || defined(__clang__)
#define _likely_(x) __builtin_expect(x, 1)
#define _unlikely_(x) __builtin_expect(x, 0)
#else
#define _likely_(x) (x)
#define _unlikely_(x) (x)
#endif

// 128bit multiply function
static inline uint64_t _wyrot(uint64_t x) { return (x >> 32) | (x << 32); }
static inline void _wymum(uint64_t *A, uint64_t *B)
{
#if (WYHASH_32BIT_MUM)
    uint64_t hh = (*A >> 32) * (*B >> 32), hl = (*A >> 32) * (uint32_t)*B, lh = (uint32_t)*A * (*B >> 32), ll = (uint64_t)(uint32_t)*A * (uint32_t)*B;
#if (WYHASH_CONDOM > 1)
    *A ^= _wyrot(hl) ^ hh;
    *B ^= _wyrot(lh) ^ ll;
#else
    *A = _wyrot(hl) ^ hh;
    *B = _wyrot(lh) ^ ll;
#endif
#elif defined(__SIZEOF_INT128__)
    __uint128_t r = *A;
    r *= *B;
#if (WYHASH_CONDOM > 1)
    *A ^= (uint64_t)r;
    *B ^= (uint64_t)(r >> 64);
#else
    *A = (uint64_t)r;
    *B = (uint64_t)(r >> 64);
#endif
#elif defined(_MSC_VER) && defined(_M_X64)
    #if (WYHASH_CONDOM > 1)
    uint64_t a, b;
    a = _umul128(*A, *B, &b);
    *A ^= a;
    *B ^= b;
#else
    *A = _umul128(*A, *B, B);
#endif
#else
    uint64_t ha = *A >> 32, hb = *B >> 32, la = (uint32_t)*A, lb = (uint32_t)*B, hi, lo;
    uint64_t rh = ha * hb, rm0 = ha * lb, rm1 = hb * la, rl = la * lb, t = rl + (rm0 << 32), c = t < rl;
    lo = t + (rm1 << 32);
    c += lo < t;
    hi = rh + (rm0 >> 32) + (rm1 >> 32) + c;
#if (WYHASH_CONDOM > 1)
    *A ^= lo;
    *B ^= hi;
#else
    *A = lo;
    *B = hi;
#endif
#endif
}

// multiply and xor mix function, aka MUM
static inline uint64_t _wymix(uint64_t A, uint64_t B)
{
    _wymum(&A, &B);
    return A ^ B;
}

// endian macros
#ifndef WYHASH_LITTLE_ENDIAN
#if defined(_WIN32) || defined(__LITTLE_ENDIAN__) || (defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
#define WYHASH_LITTLE_ENDIAN 1
#elif defined(__BIG_ENDIAN__) || (defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
#define WYHASH_LITTLE_ENDIAN 0
#else
#warning could not determine endianness! Falling back to little endian.
#define WYHASH_LITTLE_ENDIAN 1
#endif
#endif

// read functions
#if (WYHASH_LITTLE_ENDIAN)
static inline uint64_t _wyr8(const uint8_t *p)
{
    uint64_t v;
    memcpy(&v, p, 8);
    return v;
}
static inline uint64_t _wyr4(const uint8_t *p)
{
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}
#elif defined(__GNUC__) || defined(__INTEL_COMPILER) || defined(__clang__)
static inline uint64_t _wyr8(const uint8_t *p)
{
    uint64_t v;
    memcpy(&v, p, 8);
    return __builtin_bswap64(v);
}
static inline uint64_t _wyr4(const uint8_t *p)
{
    uint32_t v;
    memcpy(&v, p, 4);
    return __builtin_bswap32(v);
}
#elif defined(_MSC_VER)
static inline uint64_t _wyr8(const uint8_t *p)
{
    uint64_t v;
    memcpy(&v, p, 8);
    return _byteswap_uint64(v);
}
static inline uint64_t _wyr4(const uint8_t *p)
{
    uint32_t v;
    memcpy(&v, p, 4);
    return _byteswap_ulong(v);
}
#else
static inline uint64_t _wyr8(const uint8_t *p)
{
    uint64_t v;
    memcpy(&v, p, 8);
    return (((v >> 56) & 0xff) | ((v >> 40) & 0xff00) | ((v >> 24) & 0xff0000) | ((v >> 8) & 0xff000000) | ((v << 8) & 0xff00000000) | ((v << 24) & 0xff0000000000) | ((v << 40) & 0xff000000000000) | ((v << 56) & 0xff00000000000000));
}
static inline uint64_t _wyr4(const uint8_t *p)
{
    uint32_t v;
    memcpy(&v, p, 4);
    return (((v >> 24) & 0xff) | ((v >> 8) & 0xff00) | ((v << 8) & 0xff0000) | ((v << 24) & 0xff000000));
}
#endif
static inline uint64_t _wyr3(const uint8_t *p, size_t k)
{
    return (((uint64_t)p[0]) << 16) | (((uint64_t)p[k >> 1]) << 8) | p[k - 1];
}
// wyhash main function
static inline uint64_t wyhash(const void *key, size_t len, uint64_t seed, const uint64_t *secret)
{
    const uint8_t *p = (const uint8_t *)key;
    seed ^= _wymix(seed ^ secret[0], secret[1]);
    uint64_t a, b;
    if (_likely_(len <= 16))
    {
        if (_likely_(len >= 4))
        {
            a = (_wyr4(p) << 32) | _wyr4(p + ((len >> 3) << 2));
            b = (_wyr4(p + len - 4) << 32) | _wyr4(p + len - 4 - ((len >> 3) << 2));
        }
        else if (_likely_(len > 0))
        {
            a = _wyr3(p, len);
            b = 0;
        }
        else
            a = b = 0;
    }
    else
    {
        size_t i = len;
        if (_unlikely_(i > 48))
        {
            uint64_t see1 = seed, see2 = seed;
            do
            {
                seed = _wymix(_wyr8(p) ^ secret[1], _wyr8(p + 8) ^ seed);
                see1 = _wymix(_wyr8(p + 16) ^ secret[2], _wyr8(p + 24) ^ see1);
                see2 = _wymix(_wyr8(p + 32) ^ secret[3], _wyr8(p + 40) ^ see2);
                p += 48;
                i -= 48;
            } while (_likely_(i > 48));
            seed ^= see1 ^ see2;
        }
        while (_unlikely_(i > 16))
        {
            seed = _wymix(_wyr8(p) ^ secret[1], _wyr8(p + 8) ^ seed);
            i -= 16;
            p += 16;
        }
        a = _wyr8(p + i - 16);
        b = _wyr8(p + i - 8);
    }
    a ^= secret[1];
    b ^= seed;
    _wymum(&a, &b);
    return _wymix(a ^ secret[0] ^ len, b ^ secret[1]);
}

// the default secret parameters
static const uint64_t _wyp[4] = {0xa0761d6478bd642full, 0xe7037ed1a0b428dbull, 0x8ebc6af09c88c6e3ull, 0x589965cc75374cc3ull};

// a useful 64bit-64bit mix function to produce deterministic pseudo random numbers that can pass BigCrush and PractRand
static inline uint64_t wyhash64(uint64_t A, uint64_t B)
{
    A ^= 0xa0761d6478bd642full;
    B ^= 0xe7037ed1a0b428dbull;
    _wymum(&A, &B);
    return _wymix(A ^ 0xa0761d6478bd642full, B ^ 0xe7037ed1a0b428dbull);
}

// The wyrand PRNG that pass BigCrush and PractRand
static inline uint64_t wyrand(uint64_t *seed)
{
    *seed += 0xa0761d6478bd642full;
    return _wymix(*seed, *seed ^ 0xe7037ed1a0b428dbull);
}

// convert any 64 bit pseudo random numbers to uniform distribution [0,1). It can be combined with wyrand, wyhash64 or wyhash.
static inline double wy2u01(uint64_t r)
{
    const double _wynorm = 1.0 / (1ull << 52);
    return (r >> 12) * _wynorm;
}

// convert any 64 bit pseudo random numbers to APPROXIMATE Gaussian distribution. It can be combined with wyrand, wyhash64 or wyhash.
static inline double wy2gau(uint64_t r)
{
    const double _wynorm = 1.0 / (1ull << 20);
    return ((r & 0x1fffff) + ((r >> 21) & 0x1fffff) + ((r >> 42) & 0x1fffff)) * _wynorm - 3.0;
}

#ifdef WYTRNG
#include <sys/time.h>
// The wytrand true random number generator, passed BigCrush.
static inline uint64_t wytrand(uint64_t *seed)
{
    struct timeval t;
    gettimeofday(&t, 0);
    uint64_t teed = (((uint64_t)t.tv_sec) << 32) | t.tv_usec;
    teed = _wymix(teed ^ _wyp[0], *seed ^ _wyp[1]);
    *seed = _wymix(teed ^ _wyp[0], _wyp[2]);
    return _wymix(*seed, *seed ^ _wyp[3]);
}
#endif

#if (!WYHASH_32BIT_MUM)
// fast range integer random number generation on [0,k) credit to Daniel Lemire. May not work when WYHASH_32BIT_MUM=1. It can be combined with wyrand, wyhash64 or wyhash.
static inline uint64_t wy2u0k(uint64_t r, uint64_t k)
{
    _wymum(&r, &k);
    return k;
}
#endif

// make your own secret
static inline void make_secret(uint64_t seed, uint64_t *secret)
{
    uint8_t c[] = {15, 23, 27, 29, 30, 39, 43, 45, 46, 51, 53, 54, 57, 58, 60, 71, 75, 77, 78, 83, 85, 86, 89, 90, 92, 99, 101, 102, 105, 106, 108, 113, 114, 116, 120, 135, 139, 141, 142, 147, 149, 150, 153, 154, 156, 163, 165, 166, 169, 170, 172, 177, 178, 180, 184, 195, 197, 198, 201, 202, 204, 209, 210, 212, 216, 225, 226, 228, 232, 240};
    for (size_t i = 0; i < 4; i++)
    {
        uint8_t ok;
        do
        {
            ok = 1;
            secret[i] = 0;
            for (size_t j = 0; j < 64; j += 8)
                secret[i] |= ((uint64_t)c[wyrand(&seed) % sizeof(c)]) << j;
            if (secret[i] % 2 == 0)
            {
                ok = 0;
                continue;
            }
            for (size_t j = 0; j < i; j++)
            {
#if defined(__GNUC__) || defined(__INTEL_COMPILER) || defined(__clang__)
                if (__builtin_popcountll(secret[j] ^ secret[i]) != 32)
                {
                    ok = 0;
                    break;
                }
#elif defined(_MSC_VER) && defined(_M_X64)
                if (_mm_popcnt_u64(secret[j] ^ secret[i]) != 32)
                {
                    ok = 0;
                    break;
                }
#else
                // manual popcount
                uint64_t x = secret[j] ^ secret[i];
                x -= (x >> 1) & 0x5555555555555555;
                x = (x & 0x3333333333333333) + ((x >> 2) & 0x3333333333333333);
                x = (x + (x >> 4)) & 0x0f0f0f0f0f0f0f0f;
                x = (x * 0x0101010101010101) >> 56;
                if (x != 32)
                {
                    ok = 0;
                    break;
                }
#endif
            }
        } while (!ok);
    }
}

#endif