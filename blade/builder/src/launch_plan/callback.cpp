#include "launch_plan/callback.h"

namespace {

struct DefaultPolicy {};

} // namespace

MK_DEFINE_CALLBACK_ENTRY(DefaultPolicy, mk::CbCtxBase);