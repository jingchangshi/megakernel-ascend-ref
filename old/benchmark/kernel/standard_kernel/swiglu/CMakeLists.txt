# 以当前目录名作为算子名
get_filename_component(OP_NAME ${CMAKE_CURRENT_SOURCE_DIR} NAME)

# 源文件搜集
set(_op_srcs)
if (EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/interface.cpp)
  list(APPEND _op_srcs ${CMAKE_CURRENT_SOURCE_DIR}/interface.cpp)
endif()

file(GLOB_RECURSE _kernel_srcs
  ${CMAKE_CURRENT_SOURCE_DIR}/kernel/*.cpp
)
file(GLOB_RECURSE _tiling_srcs
  ${CMAKE_CURRENT_SOURCE_DIR}/tiling/*.cpp
)
list(APPEND _op_srcs ${_kernel_srcs} ${_tiling_srcs})

# add_standard_kernel(${OP_NAME} vec ${_op_srcs})