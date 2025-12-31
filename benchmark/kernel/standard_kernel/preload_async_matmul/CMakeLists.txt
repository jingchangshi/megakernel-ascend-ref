# 以当前目录名作为算子名
get_filename_component(KERNEL_NAME ${CMAKE_CURRENT_SOURCE_DIR} NAME)

add_standard_op(${KERNEL_NAME} 
                matmul
                cube
                ${MK_SOURCE_DIR}/benchmark/kernel/standard_kernel/preload_async_matmul/kernel/matmul_forward.cpp
)

add_standard_kernel_host(${KERNEL_NAME}
                         ${MK_SOURCE_DIR}/benchmark/kernel/standard_kernel/preload_async_matmul/interface.cpp
)