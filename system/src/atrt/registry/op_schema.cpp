#include "registry/op_schema_private.h"

extern "C" {__attribute__((weak)) void *__dso_handle = nullptr;}

namespace mk {

OpTileSpec makeElementwiseOpTileSpec(
    const std::vector<std::string> &outputNames,
    const std::vector<TensorDesc> &inputs,
    const std::vector<TensorDesc> &outputs) {
    OpTileSpec spec;
    for (size_t oi = 0; oi < outputs.size(); ++oi) {
        OutputTileSpec outSpec;
        outSpec.outputName =
            (oi < outputNames.size()) ? outputNames[oi] : ("out" + std::to_string(oi));
        const size_t rank = outputs[oi].shape.size();
        for (size_t d = 0; d < rank; ++d) {
            outSpec.tileDimNames.push_back("d" + std::to_string(d));
        }
        for (size_t ii = 0; ii < inputs.size(); ++ii) {
            InputRegionMap region;
            region.inputIndex = static_cast<int>(ii);
            for (size_t d = 0; d < inputs[ii].shape.size(); ++d) {
                if (d < rank) {
                    region.axes.push_back(axismap::dim("d" + std::to_string(d)));
                } else {
                    region.axes.push_back(axismap::all());
                }
            }
            outSpec.inputRegions.push_back(std::move(region));
        }
        spec.outputs.push_back(std::move(outSpec));
    }
    return spec;
}

void OpSchemaRegistry::registerSchema(const OpSchema &schema) {
    map_[schema.category] = schema;
    ++version_;
}

const OpSchema *OpSchemaRegistry::find(const std::string &category) const {
    auto it = map_.find(category);
    if (it == map_.end()) {
        return nullptr;
    }
    return &it->second;
}

OpSchemaRegistry &defaultOpSchemaRegistry() {
    static OpSchemaRegistry reg;
    return reg;
}

} // namespace mk
