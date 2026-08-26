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
set(MK_OUTPUT_DIR ${MK_SOURCE_DIR}/output)

file(MAKE_DIRECTORY ${MK_OUTPUT_DIR})

set(3RDPARTY_SRC_DIR ${MK_SOURCE_DIR}/3rdparty)

set(CCEC ${ASCEND_TOOLKIT_HOME}/tools/bisheng_compiler/bin/ccec)
set(ASCEND_LD ${ASCEND_TOOLKIT_HOME}/tools/bisheng_compiler/bin/ld.lld)

message(STATUS "AARCH64_CROSS_CXX = ${_AARCH64_CROSS_CXX_FOUND}")
set(AARCH64_CROSS_CXX
    "/home/arm-gnu-toolchain-14.3.rel1-x86_64-aarch64-none-linux-gnu/bin/aarch64-none-linux-gnu-g++"
    CACHE FILEPATH "aarch64 cross-compiler for x86 host"
    FORCE
)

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

if ($ENV{ENABLE_PLATFORM_A5} MATCHES "ON")
    message(STATUS "ENABLE_PLATFORM_A5 is ON")
    set(LIBMEGA_EXTRA_FLAGS ${LIBMEGA_EXTRA_FLAGS} -DENABLE_PLATFORM_A5)
endif()

if ($ENV{ENABLE_PRE_DISPATCH} MATCHES "ON")
    message(STATUS "ENABLE_PRE_DISPATCH is ON")
    set(LIBMEGA_EXTRA_FLAGS ${LIBMEGA_EXTRA_FLAGS} -DENABLE_PRE_DISPATCH)
endif()

if (${CMAKE_BUILD_TYPE} MATCHES "Debug")
    message(STATUS "DEBUG_ENABLE is ON")
    set(LIBMEGA_EXTRA_FLAGS ${LIBMEGA_EXTRA_FLAGS} -DDEBUG_ENABLE)
endif()

if (${CMAKE_BUILD_TYPE} MATCHES "Dump")
    message(STATUS "DEBUG_DUMP is ON")
    set(LIBMEGA_EXTRA_FLAGS ${LIBMEGA_EXTRA_FLAGS} -DENABLE_TENSOR_DUMP)
endif() 

find_package(Python3 REQUIRED COMPONENTS Interpreter Development)
message(STATUS "Python3 found: ${Python3_FOUND}")

execute_process(
    COMMAND ${Python3_EXECUTABLE} -c "
import importlib.util, pybind11
p = lambda n: (s := importlib.util.find_spec(n)) and s.submodule_search_locations and s.submodule_search_locations[0] or ''
print(pybind11.get_include())
print(pybind11.get_cmake_dir())
print(p('torch'))
print(p('torch_npu'))
"
    OUTPUT_VARIABLE _PY_OUT
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _PY_RES
)

if(NOT _PY_RES EQUAL 0)
    message(FATAL_ERROR "Python script failed.")
endif()

string(REGEX REPLACE "\n" ";" _PY_LINES "${_PY_OUT}")
list(GET _PY_LINES 0 PYBIND11_INCLUDE_DIR)
list(GET _PY_LINES 1 PYBIND11_CMAKE_DIR)
list(GET _PY_LINES 2 TORCH_DIR)
list(GET _PY_LINES 3 TORCH_NPU_DIR)

set(PYBIND11_INCLUDE_DIR "${PYBIND11_INCLUDE_DIR}" CACHE PATH "" FORCE)
set(pybind11_DIR "${PYBIND11_CMAKE_DIR}" CACHE PATH "" FORCE)
set(TORCH_DIR "${TORCH_DIR}" CACHE PATH "" FORCE)
set(TORCH_NPU_DIR "${TORCH_NPU_DIR}" CACHE PATH "" FORCE)
set(TORCH_LIB_DIR "${TORCH_DIR}/lib" CACHE PATH "" FORCE)
set(TORCH_NPU_LIB_DIR "${TORCH_NPU_DIR}/lib" CACHE PATH "" FORCE)

message(STATUS "PYBIND11_INCLUDE_DIR=${PYBIND11_INCLUDE_DIR}")
message(STATUS "pybind11_DIR=${pybind11_DIR}")
message(STATUS "TORCH_DIR=${TORCH_DIR}")
message(STATUS "TORCH_NPU_DIR=${TORCH_NPU_DIR}")

find_package(pybind11 CONFIG REQUIRED)

set(Torch_DIR "${TORCH_DIR}/share/cmake/Torch" CACHE PATH "" FORCE)
find_package(Torch CONFIG REQUIRED)

add_subdirectory(blade)
add_subdirectory(examples)
add_subdirectory(tools)
