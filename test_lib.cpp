#include <stdio.h>
#include <atomic>
#include <vector>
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
#include <sys/mman.h>
#include <sys/ioctl.h>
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

#define REG_AIC_CORE_ADDR_OFFSET (0x400000ULL + 0x400000ULL)
#define REG_AIC_CORE_CUBE_VECTOR_OFFSET 0x100000ULL
#define SOC_AIC_SC_REG_DATA_MAIN_BASE_0_REG 0xA0
#define SOC_AIC_SC_REG_COND_SPR_0_REG 0x4C8
#define PHYSICAL_AICORE_CNT 25

std::unordered_map<size_t, TileCallback> g_funcMap;
std::mutex g_lk;
bool g_inited = false;
std::atomic<int32_t> g_devId{-1};
void *g_aicRegBase = NULL;
pthread_barrier_t g_barrier;

struct AicpuLocal{
    struct CoreInfo{
        uint16_t blockID;
        uint16_t coreID;
        uint16_t subBlockID;
        uint16_t globalBlockID;
        void *regBase;
    };
    int cpuDim, blockDim;
    // aivCnt divide by aicCnt
    int vdc;
    std::vector<CoreInfo> coreInfo;
} g_lctx;

void *getRegBase(bool isAic, uint16_t cid){
    int coreId;
    if(isAic){
        coreId = cid;
        return (char *)g_aicRegBase + coreId * REG_AIC_CORE_ADDR_OFFSET;
    }else{
        coreId = cid - PHYSICAL_AICORE_CNT;
        return (char *)g_aicRegBase +
               (coreId / g_lctx.vdc) * REG_AIC_CORE_ADDR_OFFSET +
               (coreId % g_lctx.vdc + 1ULL) * REG_AIC_CORE_CUBE_VECTOR_OFFSET;
    }
}

void setReg(uint32_t globalBlockID, uint32_t reg, uint64_t val){
    auto &ci = g_lctx.coreInfo[globalBlockID];
    auto d = (volatile uint64_t *)((char *)ci.regBase + reg);
    *d = val;

    uint64_t aligned_addr = ALIGN_DOWN((uint64_t)d, 64);
    asm volatile(
            "dc civac, %[ptr]\n\t"  // 清理指定地址的数据缓存
            "dsb ish\n\t"          // 内存屏障：等待清理操作完成
            "isb"                  // 指令屏障：确保后续指令取指正确
            :
            : [ptr] "r" (aligned_addr)
    : "memory"
    );
}
uint64_t getReg(uint32_t globalBlockID, uint32_t reg){
    auto &ci = g_lctx.coreInfo[globalBlockID];
    auto d = (volatile uint64_t *)((char *)ci.regBase + reg);
    return *d;
}

void resetAllDataMainBase(){
    for(const auto &x : g_lctx.coreInfo){
        setReg(x.globalBlockID, SOC_AIC_SC_REG_DATA_MAIN_BASE_0_REG, -1);
    }
}

void handShakeAic(AicCtx *ctx, int totalDim){
    const int vdc = g_lctx.vdc;
    const int totalHSCnt = totalDim + totalDim * vdc;
    const int totalCnt = ctx->aivCnt + ctx->aicCnt;
    g_lctx.coreInfo.resize(0);
    g_lctx.coreInfo.resize(totalHSCnt);

    auto lctx = ctx->local;
    //handshake aic
    int HSCnt = 0;
    p_info("start handshake, totalHSCnt %d, totalCnt %d", totalHSCnt, totalCnt);
    for(;HSCnt < totalHSCnt;){
        p_info("FUCK HSCNT %d", HSCnt);
        for (int i = 0; i < totalCnt; i++) {
            auto &x = lctx[i];
            uint32_t dfxVal;
            if(((dfxVal = __atomic_load_n(&x.dfxSts, __ATOMIC_RELAXED)) &  DFX_STS_MASK)== STAGE_START){
                p_info("NUM %d  handShake %s BID %d CID %d SBID %d GID %d at idx %d",
                       HSCnt, (dfxVal & DFX_AIV_FLAG) ? "AIV" : "AIC",
                       (int)x.blockID, (int)x.coreID, (int)x.subBlockID, (int)x.globalBlockID, i);
                auto &ci = g_lctx.coreInfo[x.globalBlockID];
                ci.blockID = x.blockID;
                ci.coreID = x.coreID;
                ci.subBlockID = x.subBlockID;
                ci.globalBlockID = x.globalBlockID;
                if(dfxVal & DFX_AIC_FLAG){
                    p_assert(ci.globalBlockID < totalDim);
                }
                if(dfxVal & DFX_AIV_FLAG){
                    p_assert(ci.globalBlockID >= totalDim && ci.globalBlockID < totalHSCnt);
                }
                ci.regBase = getRegBase(!!(dfxVal & DFX_AIC_FLAG),ci.coreID);
                setReg(ci.globalBlockID, SOC_AIC_SC_REG_DATA_MAIN_BASE_0_REG, 0x343);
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

pthread_once_t g_doOnce = PTHREAD_ONCE_INIT;
void onceRoutine(){
    int32_t devId = g_devId.load();
    p_assert(devId != -1);

    {//set mmap
        struct set_dev_id_arg {
            uint32_t dev_id;
        }arg;
#define IOCTRL_SET_DEV_ID _IOWR('D', 1, set_dev_id_arg)
#define MB (1UL<<20)
#define MMAP_SIZE 200
        arg.dev_id = devId;
        int fd = open("/dev/aic-pt", O_RDWR);
        p_err_assert(fd >= 0, "%d %d", fd, errno);
        p_assert(0 == ioctl(fd, IOCTRL_SET_DEV_ID, &arg));
        g_aicRegBase = mmap(NULL, MMAP_SIZE * MB, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 1<<12);
        p_assert(g_aicRegBase != MAP_FAILED);
        close(fd);
        p_info("set mmap at %lx", (unsigned long)g_aicRegBase);
    }
}
extern "C" int testFunc(void *_args){
    p_info("testFunc start");
    auto args = (AicpuCtxArgs *)_args;
    auto ctx = (AicCtx *)args->ctx;

    //初始化地址空间
    {
        int32_t tmp_val = -1;
        g_devId.compare_exchange_weak(tmp_val, ctx->devId);
        pthread_once(&g_doOnce, onceRoutine);
    }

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
            // init local ctx
            g_lctx.blockDim = totalDim;
            g_lctx.cpuDim = totalThread;
            g_lctx.vdc = ctx->aivCnt / ctx->aicCnt;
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
        int fd = open(fn.c_str(), O_WRONLY | O_CREAT , 0700);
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