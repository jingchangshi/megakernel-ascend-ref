#pragma once

struct fai_args{
    void *q, *k, *v, *o;
    void *mask, *blockTables;
    void *qSeq, *kvSeq, *s, *p, *oTemp;
    void *oUpdate, *tiling;
    uint64_t numHeadsInTile, kvHeadsInTile, embeddingSize, numSeqlenInTile, numHTilePerGroup;
    uint64_t batch, numHeadsTotal;
};