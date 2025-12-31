
get_filename_component(KERNEL_NAME ${CMAKE_CURRENT_SOURCE_DIR} NAME)

# add_standard_op(${KERNEL_NAME} 
#                 matmul
#                 cube
#                 ${MK_SOURCE_DIR}/benchmark/kernel/standard_kernel/ffn/kernel/matmul_forward.cpp
# )

# add_standard_op(${KERNEL_NAME} 
#                 swiglu
#                 vec
#                 ${MK_SOURCE_DIR}/benchmark/kernel/standard_kernel/ffn/kernel/swiglu_forward.cpp
# )

# add_standard_kernel_host(${KERNEL_NAME}
#                          ${MK_SOURCE_DIR}/benchmark/kernel/standard_kernel/ffn/interface.cpp
# )