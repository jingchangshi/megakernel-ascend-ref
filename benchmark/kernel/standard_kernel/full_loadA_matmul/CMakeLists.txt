# NOTE(lxj): 新版catlass中才有full loadA matmul
# 以当前目录名作为算子名
# get_filename_component(KERNEL_NAME ${CMAKE_CURRENT_SOURCE_DIR} NAME)

# add_standard_op(${KERNEL_NAME} 
#                 matmul
#                 cube
#                 ${MK_SOURCE_DIR}/benchmark/kernel/standard_kernel/full_loadA_matmul/kernel/matmul_forward.cpp
# )

# add_standard_kernel_host(${KERNEL_NAME}
#                          ${MK_SOURCE_DIR}/benchmark/kernel/standard_kernel/full_loadA_matmul/interface.cpp
# )