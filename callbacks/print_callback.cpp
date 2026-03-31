#include "print_callback.h"
#include "core/logger.h"

namespace {

struct PrintPolicy {
    static void opPrepare(uint32_t opId, mk::callbacks::PrintCtx &ctx) {
        p_debug("opId %u begin to execute", opId);
    }

    static void tileReady(mk::callbacks::PrintCtx &ctx, 
                          const std::vector<mk::TileRef> &readyTiles, 
                          std::vector<mk::TileRef> &launchTiles, 
                          std::vector<mk::TileRef> &completeTiles) {
        for(auto &tile: readyTiles) {
            ctx.totalTiles++;
            p_debug("tile: %u-%u begin to execute", tile.opId, tile.tileLocal);
            p_debug("increase one to totalTiles: %u", ctx.totalTiles);
            launchTiles.push_back(tile);
        }
    }

    static void opComplete(uint32_t opId, mk::callbacks::PrintCtx &ctx) {
        p_debug("opId %u is done", opId);
    }
};

} // namespace

MK_DEFINE_CALLBACK_ENTRY(PrintPolicy, mk::callbacks::PrintCtx);
