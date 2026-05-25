#include "registry/op_schema_private.h"

namespace mk {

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
