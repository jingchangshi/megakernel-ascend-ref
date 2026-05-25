#include "print_callback.h"
#include "util/logger.h"

namespace {

struct PrintPolicy {
    static void opPrepare(uint32_t opId, mk::callbacks::PrintCtx &ctx) {
        mk_debug("opId %u begin to execute", opId);
    }

    static void tileReady(mk::callbacks::PrintCtx &ctx,
                          const std::vector<mk::Tile> &readyTiles,
                          std::vector<mk::Tile> &launchTiles,
                          std::vector<mk::Tile> &completeTiles) {
        for(auto &tile: readyTiles) {
            ctx.totalTiles++;
            mk_debug("tile: %u-%u begin to execute", tile.opId, tile.tileId);
            mk_debug("increase one to totalTiles: %u", ctx.totalTiles);
            launchTiles.push_back(tile);
        }
    }

    static void opComplete(uint32_t opId, mk::callbacks::PrintCtx &ctx) {
        mk_debug("opId %u is done", opId);
    }
};

} // namespace

MK_DEFINE_CALLBACK_ENTRY(PrintPolicy, mk::callbacks::PrintCtx);
