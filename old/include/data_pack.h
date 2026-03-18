/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.Date: 2025-12-22 15:42:10
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.LastEditTime: 2025-12-22 16:15:25
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.FilePath: \megakernel\include\data_pack.h
 */
#pragma once

#include <vector>
#include <cstring>
#include <type_traits>
#include <stdexcept>
#include <algorithm>
#include "logger.h"
#include <acl/acl.h>

// #include "build_tile_graph.h"

constexpr int MAX_SUCCEED_OP_CNT = 1;

// ===== Op types =====
enum class OpType {
    MATMUL = 0,
    ELEMENTWISE,
    SWIGLU,
    MoeInitRouting,
    GROUPEDMATMUL,
    RMSNorm,
    Rope,
    Reshape,
    FlashAttention,
    AddRMSNorm,
    FAKE,
    UNKNOWN
};

namespace serialization {

// 序列化缓冲区类
class SerializeBuffer {
private:
    std::vector<uint8_t> buffer_;
    size_t write_pos_ = 0;
    size_t read_pos_ = 0;
    bool has_size_header_ = false;

public:
    // 写入基本类型
    template<typename T>
    typename std::enable_if<std::is_trivially_copyable<T>::value>::type
    write(const T& value) {
        size_t size = sizeof(T);
        if (write_pos_ + size > buffer_.size()) {
            buffer_.resize(write_pos_ + size);
        }
        std::memcpy(buffer_.data() + write_pos_, &value, size);
        write_pos_ += size;
    }

    // 写入vector
    template<typename T>
    void write(const std::vector<T>& vec) {
        static_assert(std::is_trivially_copyable<T>::value,
                      "Vector element type must be trivially copyable");
        size_t size = vec.size();
        write(size);  // 先写入大小
        if (size > 0) {
            size_t data_size = size * sizeof(T);
            if (write_pos_ + data_size > buffer_.size()) {
                buffer_.resize(write_pos_ + data_size);
            }
            std::memcpy(buffer_.data() + write_pos_, vec.data(), data_size);
            write_pos_ += data_size;
        }
    }

    // 读取基本类型
    template<typename T>
    typename std::enable_if<std::is_trivially_copyable<T>::value>::type
    read(T& value) {
        if (read_pos_ + sizeof(T) > buffer_.size()) {
            throw std::runtime_error("Deserialization: read out of bounds");
        }
        std::memcpy(&value, buffer_.data() + read_pos_, sizeof(T));
        read_pos_ += sizeof(T);
    }

    // 读取vector
    template<typename T>
    void read(std::vector<T>& vec) {
        static_assert(std::is_trivially_copyable<T>::value,
                      "Vector element type must be trivially copyable");
        size_t size;
        read(size);  // 先读取大小
        vec.resize(size);
        if (size > 0) {
            size_t data_size = size * sizeof(T);
            if (read_pos_ + data_size > buffer_.size()) {
                throw std::runtime_error("Deserialization: read out of bounds");
            }
            std::memcpy(vec.data(), buffer_.data() + read_pos_, data_size);
            read_pos_ += data_size;
        }
    }

    // 获取序列化后的数据指针和大小
    const uint8_t* data() const { return buffer_.data(); }
    size_t size() const { return write_pos_; }

    // 重置读写位置
    void reset_read() {
        read_pos_ = has_size_header_ ? 8 : 0;  // 如果有大小头，跳过8字节
    }
    void reset_write() {
        write_pos_ = 0;
        buffer_.clear();
        has_size_header_ = false;
    }

    // 从外部数据初始化（传统方式，需要指定大小）
    void set_data(const uint8_t* data, size_t size) {
        buffer_.assign(data, data + size);
        write_pos_ = size;
        read_pos_ = 0;
        has_size_header_ = false;
    }

    // 从外部数据初始化（新方式）- 自动读取大小信息
    void set_data_auto(const uint8_t* data) {
        if (!data) {
            throw std::runtime_error("Null data pointer");
        }

        // 读取前8字节的大小信息
        uint64_t data_size;
        std::memcpy(&data_size, data, sizeof(uint64_t));

        // 计算总大小：8字节大小头 + 实际数据
        size_t total_size = 8 + data_size;
        buffer_.assign(data, data + total_size);
        write_pos_ = total_size;
        read_pos_ = 8;  // 跳过8字节的大小头
        has_size_header_ = true;
    }

    // 完成写入，在前面添加8字节大小信息
    void finalize_with_size_header() {
        if (has_size_header_) return;  // 已经有大小头了

        // 当前数据大小（不包含即将添加的8字节头）
        uint64_t data_size = write_pos_;

        // 在缓冲区前面插入8字节大小信息
        buffer_.insert(buffer_.begin(), 8, 0);  // 先插入8个字节的空间
        std::memcpy(buffer_.data(), &data_size, sizeof(uint64_t));  // 写入大小

        write_pos_ += 8;
        has_size_header_ = true;
    }

    // 检查是否还有数据可读
    bool has_data() const { return read_pos_ < write_pos_; }
    size_t remaining_bytes() const { return write_pos_ - read_pos_; }
};

// 序列化辅助函数
template<typename T>
void serialize_members(SerializeBuffer& buffer, T&& member) {
    buffer.write(member);
}

template<typename T, typename... Args>
void serialize_members(SerializeBuffer& buffer, T&& first, Args&&... rest) {
    buffer.write(first);
    serialize_members(buffer, rest...);
}

// 反序列化辅助函数
template<typename T>
void deserialize_members(SerializeBuffer& buffer, T& member) {
    buffer.read(member);
}

template<typename T, typename... Args>
void deserialize_members(SerializeBuffer& buffer, T& first, Args&... rest) {
    buffer.read(first);
    deserialize_members(buffer, rest...);
}

} // namespace serialization

// 自动生成序列化和反序列化方法
#define SERIALIZABLE_STRUCT(StructName, ...) \
    void serialize(::serialization::SerializeBuffer& buffer) const { \
        ::serialization::serialize_members(buffer, __VA_ARGS__); \
    } \
    void deserialize(::serialization::SerializeBuffer& buffer) { \
        ::serialization::deserialize_members(buffer, __VA_ARGS__); \
    } \
    std::vector<uint8_t> to_bytes() const { \
        ::serialization::SerializeBuffer buffer; \
        serialize(buffer); \
        buffer.finalize_with_size_header(); \
        return std::vector<uint8_t>(buffer.data(), buffer.data() + buffer.size()); \
    } \
    void from_bytes(const uint8_t* data, size_t size) { \
        ::serialization::SerializeBuffer buffer; \
        buffer.set_data(data, size); \
        deserialize(buffer); \
    } \
    void from_bytes(const uint8_t* data) { \
        ::serialization::SerializeBuffer buffer; \
        buffer.set_data_auto(data); \
        deserialize(buffer); \
    } \
    size_t serialized_size() const { \
        return to_bytes().size(); \
    }

// struct DepCbCtx{
//     uint64_t opNum;
//     uint64_t inputNum;
//     // for tile graph
//     // struct OpRange{
//     //     int baseIndex;
//     //     int tileRows;
//     //     int tileCols;
//     // };
//     std::vector<OpRange> opRanges;
//     std::vector<int> row_ptr;
//     std::vector<int> col_indices;

//     // scoreboard
//     std::vector<int> scoreboard;

//     // scoreboard
//     std::vector<int> readyTiles;

//     int findOpId(int tileId){
//         auto it = std::upper_bound(
//             opRanges.begin(), opRanges.end(), tileId,
//             [](int x, const OpRange& r){ return x < r.baseIndex; }
//         );
//         int left = int(it - opRanges.begin()) - 1;
//         if (left < 0) return -1;

//         const auto& R = opRanges[left];
//         const int cnt = R.tileRows * R.tileCols;
//         return (tileId < R.baseIndex + cnt) ? left : -1;
//     }

//     // 序列化
//     SERIALIZABLE_STRUCT(DepCbCtx, opNum, inputNum, opRanges, row_ptr, col_indices, scoreboard, readyTiles);
// };

template<typename T>
inline T alignUp(T input, uint32_t align)
{
    return (T)((((uint64_t)input + align - 1) / align) * align);
}
#define TILE_ID_ALIGN 16
struct DepCbCtx {
    uint64_t opNum;
    uint64_t layerOps;
    uint64_t expertNum;
    void* groupList;
    void* maxKvSeqlen;

    struct OpRange_{
        uint64_t baseIndex;
        uint64_t totalTiles;
        uint64_t needPreload = 0;
        uint64_t notifyAll = 0;
        uint64_t nextPreload = 0;
        // uint64_t nextPreload[MAX_SUCCEED_OP_CNT] = {0};
    };
    
    OpRange_* opRanges;
    size_t opRangesSize;

    uint16_t *opTable;
    size_t opTableSize;

    OpType* opTypes;
    size_t opTypesSize;

    int* row_ptr;
    size_t row_ptrSize;
    
    int* col_indices;
    size_t col_indicesSize;
    
    int* scoreboard;
    size_t scoreboardSize;

// #ifdef ENDLESS
    int* scoreboardBackup;
// #endif

    int* readyTiles;
    size_t readyTilesSize;
    
    DepCbCtx() : opNum(0), groupList(nullptr), maxKvSeqlen(nullptr), expertNum(0),
                 layerOps(0), opTableSize(0), opTable(nullptr),
                 opRanges(nullptr), opRangesSize(0),
                 opTypes(nullptr), opTypesSize(0),
                 row_ptr(nullptr), row_ptrSize(0),
                 col_indices(nullptr), col_indicesSize(0),
                 scoreboard(nullptr), scoreboardSize(0),
// #ifdef ENDLESS
                 scoreboardBackup(nullptr),
// #endif
                 readyTiles(nullptr), readyTilesSize(0) {}
    
    size_t getSerializedSize() const {
        return sizeof(uint64_t) * 3 + sizeof(void*) * 2 + sizeof(size_t) * 7 +
               sizeof(OpRange_) * opRangesSize + sizeof(OpType) * opTypesSize + sizeof(uint16_t) * opTableSize + 100 /* 100 is used for the memory safety */ +
// #ifdef ENDLESS
               sizeof(int) * (row_ptrSize + col_indicesSize + scoreboardSize + scoreboardSize + readyTilesSize);
// #else
//                sizeof(int) * (row_ptrSize + col_indicesSize + scoreboardSize + readyTilesSize);
// #endif
    }
    
    void* serialize() const {
        size_t totalSize = getSerializedSize();
        void* buffer = nullptr;
        aclrtMallocHost(&buffer, totalSize);
        if (!buffer) return nullptr;
        
        char* ptr = (char*)buffer;
        
        // 写入基本数据
        *(uint64_t*)ptr = opNum; ptr += sizeof(uint64_t);
        *(uint64_t*)ptr = layerOps; ptr += sizeof(uint64_t);
        *(uint64_t*)ptr = expertNum; ptr += sizeof(uint64_t);
        *(uint64_t*)ptr = (uint64_t)groupList; ptr += sizeof(int32_t*); // to check whether void* is okay
        *(uint64_t*)ptr = (uint64_t)maxKvSeqlen; ptr += sizeof(int32_t*);

        // 写入大小
        *(size_t*)ptr = opRangesSize; ptr += sizeof(size_t);
        *(size_t*)ptr = opTypesSize; ptr += sizeof(size_t);
        *(size_t*)ptr = row_ptrSize; ptr += sizeof(size_t);
        *(size_t*)ptr = col_indicesSize; ptr += sizeof(size_t);
        *(size_t*)ptr = scoreboardSize; ptr += sizeof(size_t);
        *(size_t*)ptr = readyTilesSize; ptr += sizeof(size_t);
        *(size_t*)ptr = opTableSize; ptr += sizeof(size_t);

        if (((uint64_t)ptr & 0x7) != 0) {
            ptr = alignUp<char*>(ptr, 8);
        }
        
        // 写入数组数据
        if (opRangesSize > 0) {
            memcpy(ptr, opRanges, sizeof(OpRange_) * opRangesSize);
            ptr += sizeof(OpRange_) * opRangesSize;
            if (((uint64_t)ptr & 0x7) != 0) {
                ptr = alignUp<char*>(ptr, 8);
            }
        }
        if (opTypesSize > 0) {
            memcpy(ptr, opTypes, sizeof(OpType) * opTypesSize);
            ptr += sizeof(int) * opTypesSize;
            if (((uint64_t)ptr & 0x7) != 0) {
                ptr = alignUp<char*>(ptr, 8);
            }
        }
        if (row_ptrSize > 0) {
            memcpy(ptr, row_ptr, sizeof(int) * row_ptrSize);
            ptr += sizeof(int) * row_ptrSize;
            if (((uint64_t)ptr & 0x7) != 0) {
                ptr = alignUp<char*>(ptr, 8);
            }
        }
        if (col_indicesSize > 0) {
            memcpy(ptr, col_indices, sizeof(int) * col_indicesSize);
            ptr += sizeof(int) * col_indicesSize;
            if (((uint64_t)ptr & 0x7) != 0) {
                ptr = alignUp<char*>(ptr, 8);
            }
        }
        if (scoreboardSize > 0) {
            memcpy(ptr, scoreboard, sizeof(int) * scoreboardSize);
            ptr += sizeof(int) * scoreboardSize;
            if (((uint64_t)ptr & 0x7) != 0) {
                ptr = alignUp<char*>(ptr, 8);
            }
        }
// #ifdef ENDLESS
        if (scoreboardSize > 0){
            memcpy(ptr, scoreboardBackup, sizeof(int) * scoreboardSize);
            ptr += sizeof(int) * scoreboardSize;
            if (((uint64_t)ptr & 0x7) != 0) {
                ptr = alignUp<char*>(ptr, 8);
            }
        }
// #endif
        if (readyTilesSize > 0) {
            memcpy(ptr, readyTiles, sizeof(int) * readyTilesSize);
            ptr += sizeof(int) * readyTilesSize;
            if (((uint64_t)ptr & 0x7) != 0) {
                ptr = alignUp<char*>(ptr, 8);
            }
        }
        if (opTableSize > 0) {
            // memcpy(ptr, &opTableSize, sizeof(size_t) * 1);
            // ptr += sizeof(size_t) * 1;
            // if (((uint64_t)ptr & 0x7) != 0) {
            //     ptr = alignUp<char*>(ptr, 8);
            // }
            // memcpy(ptr, &layerOps, sizeof(size_t) * 1);
            // ptr += sizeof(size_t) * 1;
            // if (((uint64_t)ptr & 0x7) != 0) {
            //     ptr = alignUp<char*>(ptr, 8);
            // }
            memcpy(ptr, opTable, sizeof(uint16_t) * opTableSize);
            ptr += sizeof(uint16_t) * opTableSize;
        }
        
        return buffer;
    }
    
    // 原位反序列化（直接使用内存中的数据，零拷贝）
    void deserializeInPlace(void* buffer) {
        char* ptr = (char*)buffer;
        
        // 读取基本数据
        opNum = *(uint64_t*)ptr; ptr += sizeof(uint64_t);
        layerOps = *(uint64_t*)ptr; ptr += sizeof(uint64_t);
        expertNum = *(uint64_t*)ptr; ptr += sizeof(uint64_t);
        // groupList = (void*)(*(uint64_t*)ptr); ptr += sizeof(void*);
        groupList = *(void**)ptr; ptr += sizeof(void*);
        maxKvSeqlen = *(void**)ptr; ptr += sizeof(void*);

        // 读取大小
        opRangesSize = *(size_t*)ptr; ptr += sizeof(size_t);
        opTypesSize = *(size_t*)ptr; ptr += sizeof(size_t);
        row_ptrSize = *(size_t*)ptr; ptr += sizeof(size_t);
        col_indicesSize = *(size_t*)ptr; ptr += sizeof(size_t);
        scoreboardSize = *(size_t*)ptr; ptr += sizeof(size_t);
        readyTilesSize = *(size_t*)ptr; ptr += sizeof(size_t);
        opTableSize = *(size_t*)ptr; ptr += sizeof(size_t);
        
        // 直接指向内存中的数据（零拷贝）
        if (((uint64_t)ptr & 0x7) != 0) {
            ptr = alignUp<char*>(ptr, 8);
        }
        opRanges = opRangesSize > 0 ? (OpRange_*)ptr : nullptr;
//        p_debug("opRanges ptr %d ", ((uint64_t)opRanges & 7));
        ptr += sizeof(OpRange_) * opRangesSize;

        if (((uint64_t)ptr & 0x7) != 0) {
            ptr = alignUp<char*>(ptr, 8);
        }
        opTypes = opTypesSize > 0 ? (OpType*)ptr : nullptr;
//        p_debug("opTypes ptr %d ", ((uint64_t)opTypes & 7));
        ptr += sizeof(OpType) * opTypesSize;

        if (((uint64_t)ptr & 0x7) != 0) {
            ptr = alignUp<char*>(ptr, 8);
        }
        row_ptr = row_ptrSize > 0 ? (int*)ptr : nullptr;
//        p_debug("row_ptr ptr %d ", ((uint64_t)row_ptr & 7));
        ptr += sizeof(int) * row_ptrSize;

        if (((uint64_t)ptr & 0x7) != 0) {
            ptr = alignUp<char*>(ptr, 8);
        }
        col_indices = col_indicesSize > 0 ? (int*)ptr : nullptr;
//        p_debug("col_indices ptr %d ", ((uint64_t)col_indices & 7));
        ptr += sizeof(int) * col_indicesSize;

        if (((uint64_t)ptr & 0x7) != 0) {
            ptr = alignUp<char*>(ptr, 8);
        }
        scoreboard = scoreboardSize > 0 ? (int*)ptr : nullptr;
//        p_debug("scoreboard ptr %d ", ((uint64_t)scoreboard & 7));
        ptr += sizeof(int) * scoreboardSize;

// #ifdef ENDLESS
        if (((uint64_t)ptr & 0x7) != 0) {
            ptr = alignUp<char*>(ptr, 8);
        }
        scoreboardBackup = scoreboardSize > 0 ? (int*)ptr : nullptr;
        ptr += sizeof(int) * scoreboardSize;
// #endif
        if (((uint64_t)ptr & 0x7) != 0) {
            ptr = alignUp<char*>(ptr, 8);
        }
        readyTiles = readyTilesSize > 0 ? (int*)ptr : nullptr;
        ptr += sizeof(int) * readyTilesSize;
        if (((uint64_t)ptr & 0x7) != 0) {
            ptr = alignUp<char*>(ptr, 8);
        }
        // opTableSize = *(size_t *)ptr;
        // ptr += sizeof(size_t) * 1;
        // if (((uint64_t)ptr & 0x7) != 0) {
        //     ptr = alignUp<char*>(ptr, 8);
        // }
        // layerOps = *(size_t *)ptr;
        // ptr += sizeof(size_t) * 1;
        // if (((uint64_t)ptr & 0x7) != 0) {
        //     ptr = alignUp<char*>(ptr, 8);
        // }
        opTable =  opTableSize > 0 ? (uint16_t *)ptr : nullptr;
//        p_debug("opTable ptr %d ", ((uint64_t)opTable & 7));
        ptr += sizeof(uint16_t) * opTableSize;
    }
    
    // 查找函数
    int findOpId(int tileId) const {
        // uint32_t index = tileId / opTableSize;
        // uint32_t tileTmp = tileId % opTableSize;
        // return opTable[tileTmp] + (layerOps * index);
        if (!opRanges || opRangesSize == 0)
            return -1;

        auto it = std::upper_bound(opRanges, opRanges + opRangesSize, tileId,
                                   [](int x, const OpRange_ &r) { return x < r.baseIndex; });
        int left = int(it - opRanges) - 1;
        if (left < 0)
            return -1;

        const auto &R = opRanges[left];
        const int cnt = R.totalTiles;
        return (tileId < R.baseIndex + cnt) ? left : -1;
    }
};