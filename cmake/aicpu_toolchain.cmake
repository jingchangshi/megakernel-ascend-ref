# AICPU libraries run in the device OS, not in the host/container userspace.
# CANN HCC supplies matching C++ headers, runtime and sysroot. Keep host CXX
# unchanged; an explicit cache override may select another compatible toolchain.
set(AICPU_MANAGER_GXX
    "${ASCEND_TOOLKIT_HOME}/tools/hcc/bin/aarch64-target-linux-gnu-g++"
    CACHE FILEPATH "AArch64 device compiler for AICPU manager and callbacks")
if(NOT EXISTS "${AICPU_MANAGER_GXX}")
    message(FATAL_ERROR
        "CANN AICPU compiler not found: ${AICPU_MANAGER_GXX}. "
        "Install CANN HCC or set -DAICPU_MANAGER_GXX to a compatible device compiler.")
endif()
execute_process(COMMAND "${AICPU_MANAGER_GXX}" -dumpmachine
    OUTPUT_VARIABLE MK_AICPU_TARGET OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE MK_AICPU_COMPILER_RESULT)
if(NOT MK_AICPU_COMPILER_RESULT EQUAL 0 OR NOT MK_AICPU_TARGET MATCHES "^aarch64")
    message(FATAL_ERROR "AICPU_MANAGER_GXX must target AArch64: ${AICPU_MANAGER_GXX}")
endif()

set(MK_AICPU_COMPILE_FLAGS -march=armv8-a+nolse -pthread)
# GCC before 10 has no outlined atomics and does not recognize this switch.
execute_process(COMMAND "${AICPU_MANAGER_GXX}" -mno-outline-atomics
    -x c++ -c /dev/null -o "${CMAKE_BINARY_DIR}/CMakeFiles/aicpu_flag_check.o"
    RESULT_VARIABLE MK_AICPU_OUTLINE_RESULT OUTPUT_QUIET ERROR_QUIET)
if(MK_AICPU_OUTLINE_RESULT EQUAL 0)
    list(APPEND MK_AICPU_COMPILE_FLAGS -mno-outline-atomics)
endif()
message(STATUS "AICPU compiler: ${AICPU_MANAGER_GXX} (${MK_AICPU_TARGET})")
