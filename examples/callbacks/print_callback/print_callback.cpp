#include "print_callback.h"
#include "logger.h"

namespace {

struct PrintPolicy {
    static void opPrepare(uint32_t opId, mk::callbacks::PrintCtx &ctx) {
        mk_debug("opId %u begin to execute", opId);
    }

    static void tileReady(mk::callbacks::PrintCtx &ctx,
                          const std::vector<uint32_t> &readyTiles,
                          std::vector<uint32_t> &launchTiles,
                          std::vector<uint32_t> &completeTiles) {
        for(auto index: readyTiles) {
            ctx.totalTiles++;
            mk_debug("tile: %u-%u begin to execute", ctx.tiles[index].opId, ctx.tiles[index].tileId);
            mk_debug("increase one to totalTiles: %u", ctx.totalTiles);
            launchTiles.push_back(index);
        }
    }

    static void opComplete(uint32_t opId, mk::callbacks::PrintCtx &ctx) {
        mk_debug("opId %u is done", opId);
    }
};

} // namespace

MK_DEFINE_CALLBACK_ENTRY(PrintPolicy, mk::callbacks::PrintCtx);
