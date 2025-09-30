#ifndef ROPE_TILING_DATA_H_
#define ROPE_TILING_DATA_H_

#include <cstdint>
#include <string>

enum DATA_TYPE {
    TENSOR_DTYPE_FLOAT16 = 0,
    TENSOR_DTYPE_BF16 = 1,
    TENSOR_DTYPE_FLOAT = 2,
};

struct RopeWithSinCosCacheTilingData {
  void *position;
  void *query;
  void *key;
  void *cosSinCache;
  void *queryOut;
  void *keyOut;
  uint64_t core_num_use;
  uint64_t num_tokens;
  uint64_t num_q_heads;
  uint64_t num_kv_heads;
  uint64_t head_size;
  uint64_t rotary_dim;
  uint64_t mrope_section0{0};
  uint64_t mrope_section1{0};
  uint64_t mrope_section2{0};
  uint64_t q_leading_dimension;
  uint64_t k_leading_dimension;
  uint64_t isNeoxStyle;
  uint64_t front_core;
  uint64_t tail_core;
  uint64_t num_tokens_front_core_each_loop;
  uint64_t num_tokens_tail_core_each_loop;
  uint64_t num_tokens_each_front_core;
  uint64_t num_tokens_each_tail_core;
  uint64_t loop_time_each_front_core;
  uint64_t loop_time_each_tail_core;
  uint64_t num_tokens_front_core_last_loop;
  uint64_t num_tokens_tail_core_last_loop;
  uint64_t dataType;
};
#endif // ROPE_TILING_DATA_H_
