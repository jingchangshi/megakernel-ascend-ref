#set(CATLASS_MK_SRC_DIR ${3RDPARTY_SRD_DIR}/test/tileops)
#set(ALL_REDUCE_CB_SRC ${MK_SOURCE_DIR}/src/cb.cpp)
set(SHMEM_INSTALL_DIR /usr/local/Ascend/shmem/latest)
#project(Ascend_c)
#
#set(RUN_MODE "npu" CACHE STRING "cpu/sim/npu")
#set(SOC_VERSION "Ascend910B3" CACHE STRING "system on chip type")
#set(ASCEND_CANN_PACKAGE_PATH $ENV{ASCEND_HOME_PATH})
#if("${ASCEND_CANN_PACKAGE_PATH}" STREQUAL "")
#    message(FATAL_ERROR "ascend cann path not found!")
#endif()
#set(ASCENDC_CMAKE_DIR ${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake)
#include(${ASCENDC_CMAKE_DIR}/ascendc.cmake)
#
#set(ALL_REDUCE_KERNEL_SRC ${MK_SOURCE_DIR}/examples/allreduce_shmem/kernel/allgather_shmem_kernel.cpp)
#set(ALL_REDUCE_KERNEL_FLAGS
#        -c
#        -O2
#        -g
#        -x cce
#        -std=c++17
#        --cce-aicore-only
#        #        --cce-aicore-arch=dav-c220-cube
#        --cce-aicore-arch=dav-c220-vec
#        --cce-enable-print
#)
#
#set(ALL_REDUCE_KERNEL_INCLUDE_DIR
#        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
#        -I${ASCEND_TOOLKIT_HOME}/acllib/include
#        -I${ASCEND_TOOLKIT_HOME}/
#        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
#        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
#        -I${CATLASS_MK_SRC_DIR}/3rdparty/catlass/include
#        -I${CATLASS_MK_SRC_DIR}/tileops/basic_matmul_tile
#        -I${SHMEM_INSTALL_DIR}/shmem/include
#        -I${SHMEM_INSTALL_DIR}/shmem/include/host
#        -I${SHMEM_INSTALL_DIR}/shmem/include/host_device
#        -I${SHMEM_INSTALL_DIR}/shmem/include/device
#        -I${SHMEM_INSTALL_DIR}/shmem/include/internal/host
#        -I${SHMEM_INSTALL_DIR}/shmem/include/internal/device
#        -I${SHMEM_INSTALL_DIR}/memfabric_hybrid/include/smem/host/
#        -I${SHMEM_INSTALL_DIR}/memfabric_hybrid/include/smem/device/
#
#)
#
#ascendc_library(shm_allreduce_kernels SHARED ${CMAKE_CURRENT_LIST_DIR}/allgather_shmem_kernel.cpp)
#ascendc_include_directories(shm_allreduce_kernels
#        PUBLIC
#        ${MF_PATH}/aarch64-linux/include/smem/device/
#)
#
#set(ALL_REDUCE_KERNEL_OBJ ${MK_DEMO_BUILD_DIR}/allreduce_shmem.o)
#add_custom_target(build_tile_swiglu_op ALL
#        COMMAND ${CCEC} ${ALL_REDUCE_KERNEL_FLAGS} ${ALL_REDUCE_KERNEL_INCLUDE_DIR} -o ${ALL_REDUCE_KERNEL_OBJ} ${ALL_REDUCE_KERNEL_SRC}
#        WORKING_DIRECTORY ${MK_DEMO_BUILD_DIR}
#)
#
#add_library(allreduce_cb SHARED ${ALL_REDUCE_CB_SRC})
#
#target_compile_definitions(allreduce_cb PRIVATE
#        MatrixM=${MatrixM}
#        MatrixN=${MatrixN}
#        MatrixTM=${MatrixTM}
#        MatrixTN=${MatrixTN}
#)
#
#install(TARGETS allreduce_cb
#        LIBRARY DESTINATION ${MK_OUTPUT_DIR}/examples/allreduce_shmem
#)
#
#set(ALL_REDUCE_SRC
#        ${MK_SOURCE_DIR}/examples/allreduce_shmem/main.cpp
##        ${MK_SOURCE_DIR}/examples/allreduce_shmem/tiling/*
#)
#set(ALL_REDUCE_FLAGS
#        -O2
#        -g
#        -x cce
#        -std=c++17
#        --cce-aicore-arch=dav-c220-vec
#)
#
#set(ALL_REDUCE_INCLUDE_DIR
#        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include
#        -I${ASCEND_TOOLKIT_HOME}/tools/tikicpulib/lib/include
#        -I${MK_INCLUDE_DIR}
##        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/experiment/msprof
##        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn/opdev
#        -I${SHMEM_INSTALL_DIR}/shmem/include
#        -I${SHMEM_INSTALL_DIR}/shmem/include/host
#        -I${SHMEM_INSTALL_DIR}/shmem/include/host_device
#        -I${SHMEM_INSTALL_DIR}/shmem/include/device
#        -I${SHMEM_INSTALL_DIR}/shmem/include/internal/host
#        -I${SHMEM_INSTALL_DIR}/shmem/include/internal/device
#        -I${SHMEM_INSTALL_DIR}/memfabric_hybrid/include/smem/host/
#        -I${SHMEM_INSTALL_DIR}/memfabric_hybrid/include/smem/device/
#        -I${ASCEND_TOOLKIT_HOME}/include
#        -I${ASCEND_TOOLKIT_HOME}/include/experiment/runtime
#        -I${ASCEND_TOOLKIT_HOME}/include/experiment/msprof
#        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
#        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
#        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
#        -I${SHMEM_INSTALL_DIR}/3rdparty/memfabric_hybrid/output/smem/include/smem/host/
#        -I${SHMEM_INSTALL_DIR}/3rdparty/memfabric_hybrid/output/smem/include/smem/device/
#)
#
#set(ALL_REDUCE_LINK_DIR
#        -L${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64
#        -L${MK_OUTPUT_DIR}/lib
#)
#
#set(ALL_REDUCE_LINK_LIBRARIES
#        -lascendcl -lruntime -lmega -lstdc++ -lnnopbase -lm -lshmem -L${SHMEM_INSTALL_DIR}/shmem/lib
#        -L${SHMEM_INSTALL_DIR}/memfabric_hybrid/lib
#        -lmf_smem -lmf_hybm_core
#)
#
#set(ALL_REDUCE_EXE swiglu_exe)
set(ALL_REDUCE_BUILD_DIR ${MK_BUILD_DIR}/examples/allreduce_shmem)
#
#set(ALL_REDUCE_MACROS
#        -DMatrixM=${MatrixM}
#        -DMatrixN=${MatrixN}
#        -DMatrixK=${MatrixK}
#        -DMatrixTM=${MatrixTM}
#        -DMatrixTN=${MatrixTN}
#)
#
#add_custom_target(build_swiglu ALL
#        COMMAND ${CCEC} ${ALL_REDUCE_FLAGS} ${ALL_REDUCE_MACROS} ${ALL_REDUCE_INCLUDE_DIR} ${ALL_REDUCE_LINK_DIR}
#        ${ALL_REDUCE_LINK_LIBRARIES} ${MK_DEMO_BUILD_DIR}/allreduce_shmem.o -o ${ALL_REDUCE_EXE} ${ALL_REDUCE_SRC}
#        WORKING_DIRECTORY ${ALL_REDUCE_BUILD_DIR}
#)
#
#add_dependencies(build_swiglu build_libmega build_tile_swiglu_op)
#
#install(PROGRAMS ${ALL_REDUCE_BUILD_DIR}/${ALL_REDUCE_EXE}
#        DESTINATION ${MK_OUTPUT_DIR}/examples/allreduce_shmem
#)
#
#
#
#install(FILES ${ALL_REDUCE_KERNEL_OBJ}
#        DESTINATION ${MK_OUTPUT_DIR}/examples/allreduce_shmem
#)


#cmake_minimum_required(VERSION 3.16)
#project(Ascend_c)

set(RUN_MODE "npu" CACHE STRING "cpu/sim/npu")
set(SOC_VERSION "Ascend910B3" CACHE STRING "system on chip type")
set(ASCEND_CANN_PACKAGE_PATH $ENV{ASCEND_HOME_PATH})
if("${ASCEND_CANN_PACKAGE_PATH}" STREQUAL "")
    message(FATAL_ERROR "ascend cann path not found!")
endif()
set(ASCENDC_CMAKE_DIR ${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake)
include(${ASCENDC_CMAKE_DIR}/ascendc.cmake)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Debug" CACHE STRING "Build type Release/Debug (default Debug)" FORCE)
endif()
set(CMAKE_INSTALL_PREFIX ${CMAKE_CURRENT_LIST_DIR}/out)

set(MF_PATH ${SHMEM_INSTALL_DIR}/memfabric_hybrid/lib)
if("${MF_PATH}" STREQUAL "")
    message(FATAL_ERROR "memfabric_hybrid path not found!")
endif()

ascendc_library(shm_allreduce_kernels SHARED ${CMAKE_CURRENT_LIST_DIR}/kernel/allgather_shmem_kernel.cpp)
ascendc_include_directories(shm_allreduce_kernels
        PUBLIC
        ${SHMEM_INSTALL_DIR}/3rdparty/memfabric_hybrid/output/smem/include/smem/device/
        ${SHMEM_INSTALL_DIR}/shmem/include/device
        ${SHMEM_INSTALL_DIR}/memfabric_hybrid/include/smem/host/
        ${SHMEM_INSTALL_DIR}/memfabric_hybrid/include/smem/device/
        ${SHMEM_INSTALL_DIR}/shmem/include
        ${ASCEND_TOOLKIT_HOME}/include
        ${ASCEND_TOOLKIT_HOME}/include/experiment/runtime
        ${ASCEND_TOOLKIT_HOME}/include/experiment/msprof
        ${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
        ${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
        ${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
)

add_executable(allgather_shmem ${CMAKE_CURRENT_SOURCE_DIR}/main.cpp)

target_compile_options(allgather_shmem PRIVATE
        -O2 -D_GLIBCXX_USE_CXX11_ABI=0 -Wall -Werror
)

include_directories(${SHMEM_INSTALL_DIR}/shmem/include/host
        ${SHMEM_INSTALL_DIR}/memfabric_hybrid/include/smem/host/
        ${SHMEM_INSTALL_DIR}/shmem/include/internal/host
        ${SHMEM_INSTALL_DIR}/shmem/include

        ${ASCEND_TOOLKIT_HOME}/include
        ${ASCEND_TOOLKIT_HOME}/include/experiment/runtime
        ${ASCEND_TOOLKIT_HOME}/include/experiment/msprof
        ${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn
        ${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn/opdev)
target_link_directories(allgather_shmem PUBLIC ${MF_PATH}/aarch64-linux/lib64
        ${SHMEM_INSTALL_DIR}/shmem/lib
        ${SHMEM_INSTALL_DIR}/memfabric_hybrid/lib)

target_link_libraries(allgather_shmem PRIVATE
        shm_allreduce_kernels
        mf_smem
        mf_hybm_core
        shmem
)

install(TARGETS allgather_shmem
        LIBRARY DESTINATION ${MK_OUTPUT_DIR}/examples/allreduce_shmem
        ARCHIVE DESTINATION ${MK_OUTPUT_DIR}/examples/allreduce_shmem
        RUNTIME DESTINATION ${MK_OUTPUT_DIR}/examples/allreduce_shmem
)
