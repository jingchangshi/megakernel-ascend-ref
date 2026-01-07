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

set(LIBMEGA_EXTRA_FLAGS "")
if ($ENV{ENABLE_PROFILE} MATCHES "ON")
    message(STATUS "ENABLE_PROFILE is ON")
    set(LIBMEGA_EXTRA_FLAGS ${LIBMEGA_EXTRA_FLAGS} -DENABLE_PROFILE)
endif()
if ($ENV{ENABLE_PROFILE_AICORE} MATCHES "ON")
    message(STATUS "ENABLE_PROFILE_AICORE is ON")
    set(LIBMEGA_EXTRA_FLAGS ${LIBMEGA_EXTRA_FLAGS} -DENABLE_PROFILE_AICORE)
endif()

if ($ENV{ENABLE_PLATFORM_A3} MATCHES "ON")
    message(STATUS "ENABLE_PLATFORM_A3 is ON")
    set(LIBMEGA_EXTRA_FLAGS ${LIBMEGA_EXTRA_FLAGS} -DENABLE_PLATFORM_A3)
endif()

add_subdirectory(src)
add_subdirectory(tools)
add_subdirectory(examples)
# add_subdirectory(benchmark)
