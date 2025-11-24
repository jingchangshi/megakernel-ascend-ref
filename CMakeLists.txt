cmake_minimum_required(VERSION 3.20.0)
project(megakernel)
option(BUILD_KERNELS "build kernel or not" ON)

if (NOT ASCEND_TOOLKIT_HOME)
    message(FATAL_ERROR "ASCEND_TOOLKIT_HOME is not specified!!")
endif()
# megkernel source code directory
set(MK_SOURCE_DIR ${CMAKE_SOURCE_DIR})
# megakernel build directory
set(MK_BUILD_DIR ${MK_SOURCE_DIR}/build)
# megakernel output directory
set(MK_OUTPUT_DIR ${MK_SOURCE_DIR}/output)

set(CCEC ${ASCEND_TOOLKIT_HOME}/compiler/ccec_compiler/bin/ccec)
set(ASCEND_LD ${ASCEND_TOOLKIT_HOME}/compiler/ccec_compiler/bin/ld.lld)
set(MK_INCLUDE_DIR ${MK_SOURCE_DIR}/include)

set(3RDPARTY_SRD_DIR ${MK_SOURCE_DIR}/3rdparty)

add_subdirectory(src)
add_subdirectory(tools)
add_subdirectory(examples)
# add_subdirectory(benchmark)
