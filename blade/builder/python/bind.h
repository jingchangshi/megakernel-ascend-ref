/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
 
#include "graph/tile_spec.h"
#include "registry/op_builder.h"
#include "registry/op_macros.h"
 
class OutputTileBuilderBind {
public:
    mk::OutputTileBuilder builder_;
    explicit OutputTileBuilderBind(mk::OutputTileBuilder builder): builder_(builder) {}

    OutputTileBuilderBind& tileDims(std::vector<std::string_view> names)
    {
        builder_.tileDims(names);
        return *this;
    }

    OutputTileBuilderBind& reads(std::string inputName, std::vector<mk::AxisMap> axes)
    {
        builder_.reads(inputName, axes);
        return *this;
    }
};

class SchemaBuilderBind {
public:
    mk::SchemaBuilder builder_;
    explicit SchemaBuilderBind(std::string opType): builder_(opType) {}

    SchemaBuilderBind& inputs(std::vector<std::string_view> names)
    {
        builder_.inputs(names);
        return *this;
    }

    SchemaBuilderBind& outputs(std::vector<std::string_view> names)
    {
        builder_.outputs(names);
        return *this;
    }

    SchemaBuilderBind& workspaces(std::vector<std::string_view> names)
    {
        builder_.workspaces(names);
        return *this;
    }

    SchemaBuilderBind& coarse()
    {
        builder_.coarse();
        return *this;
    }

    SchemaBuilderBind& skipPreDispatch()
    {
        builder_.skipPreDispatch();
        return *this;
    }

    SchemaBuilderBind& inlineSync()
    {
        builder_.inlineSync();
        return *this;
    }

    mk::TensorHandle input(std::string_view name)
    {
        return builder_.input(name);
    }

    mk::TensorHandle output(std::string_view name)
    {
        return builder_.output(name);
    }

    mk::TensorHandle workspace(std::string_view name)
    {
        return builder_.workspace(name);
    }

    OutputTileBuilderBind outputTile(std::string_view name)
    {
        return OutputTileBuilderBind(builder_.outputTile(name));
    }

    const std::string& opType() const
    {
        return builder_.opType();
    }
};