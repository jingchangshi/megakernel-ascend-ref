function(build_all_reduce target_name install_path)
    set(SHMEM_INSTALL_DIR /usr/local/Ascend/shmem/latest)
    set(ALL_REDUCE_KERNEL_SRC ${MK_SOURCE_DIR}/examples/allreduce_shmem/kernel/allgather_shmem_kernel.cpp)
    set(ALL_REDUCE_KERNEL_FLAGS
            -c
            -O2
            -g
            -x cce
            -std=c++17
            --cce-aicore-only
            #        --cce-aicore-arch=dav-c220-cube
            --cce-aicore-arch=dav-c220-vec
            --cce-enable-print
    )

    set(ALL_REDUCE_KERNEL_INCLUDE_DIR
            -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
            -I${ASCEND_TOOLKIT_HOME}/acllib/include
            -I${ASCEND_TOOLKIT_HOME}/
            -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
            -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
            -I${CATLASS_MK_SRC_DIR}/3rdparty/catlass/include
            -I${CATLASS_MK_SRC_DIR}/tileops/basic_matmul_tile
            -I${SHMEM_INSTALL_DIR}/shmem/include
            -I${SHMEM_INSTALL_DIR}/shmem/include/host
            -I${SHMEM_INSTALL_DIR}/shmem/include/host_device
            -I${SHMEM_INSTALL_DIR}/shmem/include/device
            -I${SHMEM_INSTALL_DIR}/shmem/include/internal/host
            -I${SHMEM_INSTALL_DIR}/shmem/include/internal/device
            -I${SHMEM_INSTALL_DIR}/memfabric_hybrid/include/smem/host/
            -I${SHMEM_INSTALL_DIR}/memfabric_hybrid/include/smem/device/

    )

    set(ALL_REDUCE_KERNEL_OBJ ${MK_DEMO_BUILD_DIR}/${target_name}.o)
    add_custom_target(build_${target_name} ALL
            COMMAND ${CCEC} ${ALL_REDUCE_KERNEL_FLAGS} ${ALL_REDUCE_KERNEL_INCLUDE_DIR} -o ${ALL_REDUCE_KERNEL_OBJ} ${ALL_REDUCE_KERNEL_SRC}
            WORKING_DIRECTORY ${MK_DEMO_BUILD_DIR}
    )

    install(FILES ${ALL_REDUCE_KERNEL_OBJ}
            DESTINATION ${MK_OUTPUT_DIR}/${install_path}
    )

ENDFUNCTION()