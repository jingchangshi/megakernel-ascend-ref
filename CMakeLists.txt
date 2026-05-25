cmake_minimum_required(VERSION 3.15)
project(megakernel)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT DEFINED ASCEND_TOOLKIT_HOME)
    if(DEFINED ENV{ASCEND_TOOLKIT_HOME})
        set(ASCEND_TOOLKIT_HOME "$ENV{ASCEND_TOOLKIT_HOME}" CACHE PATH "Ascend toolkit path")
    endif()
endif()

if(NOT ASCEND_TOOLKIT_HOME)
    message(FATAL_ERROR "ASCEND_TOOLKIT_HOME is not set. Please export ASCEND_TOOLKIT_HOME or pass -DASCEND_TOOLKIT_HOME=...")
endif()

message(STATUS "ASCEND_TOOLKIT_HOME = ${ASCEND_TOOLKIT_HOME}")

set(MK_SOURCE_DIR ${CMAKE_SOURCE_DIR})
set(MK_INCLUDE_DIR ${MK_SOURCE_DIR}/system/include)
set(MK_OUTPUT_DIR ${MK_SOURCE_DIR}/output)
set(MK_SRC_DIR ${MK_SOURCE_DIR}/system/src)
set(MK_OPERATOR_DIR ${MK_SOURCE_DIR}/operators)
set(REGISTRY_BUILD_DIR ${CMAKE_CURRENT_BINARY_DIR}/system/src/atrt)
file(MAKE_DIRECTORY ${MK_OUTPUT_DIR})

set(3RDPARTY_SRD_DIR ${MK_SOURCE_DIR}/3rdparty)

set(CCEC ${ASCEND_TOOLKIT_HOME}/tools/bisheng_compiler/bin/ccec)
set(ASCEND_LD ${ASCEND_TOOLKIT_HOME}/tools/bisheng_compiler/bin/ld.lld)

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

add_subdirectory(system)
add_subdirectory(operators)
add_subdirectory(callbacks)
add_subdirectory(examples)
add_subdirectory(tools)
