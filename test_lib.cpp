#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <fcntl.h>
#include <unistd.h>
#include <dlfcn.h>
#include <time.h>
#include <string>
#include <unordered_map>
#include <mutex>
#include <pthread.h>
#include "utils.h"

FILE *g_logfp = NULL;

#define rmb() asm volatile("dmb ishld" : : : "memory")
#define wmb() asm volatile("dmb ishst" : : : "memory")
#define mb() asm volatile("dmb ish" : : : "memory")
#define cpu_relax() asm volatile("yield" ::: "memory")


#define TM_STR_LEN 30
static inline void get_now_time_str(char ts[TM_STR_LEN]) {
    time_t now_time;
    time(&now_time);
    ctime_r(&now_time, ts);
    for(int i=0;i<TM_STR_LEN;i++)if(ts[i] == '\n')ts[i] = '\0';
}
#ifdef p_err_assert
#undef p_err_assert
#endif
#define p_err_assert(b, fmt, ...)                                              \
  {                                                                            \
    if (unlikely(!(b))) {                                                      \
      if(g_logfp){                                                             \
      char ts[TM_STR_LEN]="";                                                     \
      get_now_time_str(ts);\
      fprintf(g_logfp, "PK Error %s  " " %s:%d " fmt "\n",                                 \
               ts, __FILE__, __LINE__, ##__VA_ARGS__);                             \
               fflush(g_logfp);                                                                \
               }                            \
      abort();                                                                 \
    }                                                                          \
  }

#ifdef p_assert
#undef p_assert
#endif

#define p_assert(b) p_err_assert(b, "")
#define p_info(fmt, ...) \
{                        \
if(g_logfp){             \
  char ts[TM_STR_LEN];   \
  get_now_time_str(ts);  \
  fprintf(g_logfp, "PK info %s  " "%s:%d     " fmt "\n", \
  ts, __FILE__, __LINE__, ##__VA_ARGS__);            \
  fflush(g_logfp);\
}\
}
extern "C" __attribute__((constructor)) void preload(int32_t argc, char **argv){
    g_logfp = fopen("/tmp/pk_log.log", "a+");
    //if(g_logfp == NULL)abort();
    p_info("\n\n\n");
    p_info("preload start %s", argv[0]);
}
//from megakernel.h
typedef int (*TileCallback)(void *cbCtx, int opCode, int tileId, int tileCnt);
std::unordered_map<size_t, TileCallback> g_funcMap;
std::mutex g_lk;
bool g_inited = false;
pthread_barrier_t g_barrier;
struct AicpuLocal{

} g_lctx;

void handShakeAic(AicCtx *ctx, int totalDim){
    const int vdc = ctx->aivCnt / ctx->aicCnt;
    const int totalHSCnt = totalDim + totalDim * vdc;
    const int totalCnt = ctx->aivCnt + ctx->aicCnt;
    auto lctx = ctx->local;
    //handshake aic
    int HSCnt = 0;
    p_info("start handshake, totalHSCnt %d, totalCnt %d", totalHSCnt, totalCnt);
    for(;HSCnt < totalHSCnt;){
        for (int i = 0; i < totalCnt; i++) {
            auto &x = lctx[i];
            uint32_t dfxVal;
            if(((dfxVal = __atomic_load_n(&x.dfxSts, __ATOMIC_RELAXED)) &  DFX_STS_MASK)== STAGE_START){
                p_info("NUM %d  handShake %s BID %d CID %d SBID %d GID %d at idx %d",
                       HSCnt, (dfxVal & DFX_AIV_FLAG) ? "AIV" : "AIC",
                       (int)x.blockID, (int)x.coreID, (int)x.subBlockID, (int)x.globalBlockID, i);
                mb();
                /*
                 * issue遗留：cache冲突问题，会带来哪些未知BUG？
                 */
                __atomic_store_n(&x.dfxSts, STAGE_AICPU_HS, __ATOMIC_RELAXED);
                ++HSCnt;
            }
        }
    }
    p_info("handshake done");
}

extern "C" int testFunc(void *_args){
    p_info("testFunc start");
    auto args = (AicpuCtxArgs *)_args;
    auto ctx = (AicCtx *)args->ctx;
    int tid = -1, totalThread = args->aicpuDim, totalDim = ctx->blockDim;
    // scheduler初始化
    {
        static int initId;
        g_lk.lock();
        if(g_inited == false){
            initId = 0;
            g_inited = true;
            p_assert(0 == pthread_barrier_init(&g_barrier, NULL, totalThread));
        }
        tid = initId++;
        g_lk.unlock();
        if(!tid){
            handShakeAic(ctx, totalDim);
        }
        pthread_barrier_wait(&g_barrier);
    }
    return 0;
}

extern "C" int loadCb(void *ctx){
    p_info("loadCb start %s", (char *)ctx);
    CbLoadArgs *args = (CbLoadArgs *)ctx;
    std::string fn = "/tmp/" + std::to_string(args->hash) + ".so";
    // write so
    {
        int fd = open(fn.c_str(), O_WRONLY | O_CREAT, 0700);
        p_assert(fd >= 0);
        p_assert(args->bufSize == write(fd, args->soBuf, args->bufSize));
        close(fd);
    }
    // load func
    {
        void *hdl = dlopen(fn.c_str(), RTLD_LAZY | RTLD_LOCAL);
        void *sym = NULL;
        p_assert(hdl);
        sym = dlsym(hdl, "cbFunc");
        p_assert(sym);
        dlclose(hdl);
        g_funcMap[args->hash] = (TileCallback)sym;
    }
    p_info("load %s -> cbFunc", fn.c_str());
    return 0;
}