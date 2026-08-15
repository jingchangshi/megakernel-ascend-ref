# # callbacks/CMakeLists.txt

# # Cross-compile callbacks for aarch64 device on x86 host (both A3 and A5).
# # Previously this was A5-only, which left A3 x86 builds using the host x86
# # g++ — producing x86 .so files that can't be dlopen'd on the aarch64 device.
# if (NOT CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64")
#     set(CMAKE_CXX_COMPILER ${AARCH64_CROSS_CXX})
# endif()

# if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64")
#     set(ARCH_PREFIX "aarch64-linux")
#     set(CROSS_COMPILE ON)
# else()
#     set(ARCH_PREFIX "x86_64-linux")
#     set(CROSS_COMPILE OFF)
# endif()

# option(AICORE_ARCH "AI Core architecture: c220 or c310" "c310")

# if (AICORE_ARCH STREQUAL "c220")
#     set(MK_CCE_COMMON_DEFINES # todo
#         -DCATLASS_ARCH=2201
#     )
# elseif (AICORE_ARCH STREQUAL "c310")
#     set(MK_CCE_COMMON_DEFINES # todo
#         -DCATLASS_ARCH=3510
# )
# endif()

# set(MK_CALLBACK_OUTPUT_DIR ${MK_OUTPUT_DIR})

# set(MK_CALLBACK_COMMON_COMPILE_OPTIONS
#     -O2
#     ${LIBMEGA_EXTRA_FLAGS}
# )

# set(MK_CALLBACK_COMMON_INCLUDES
#     "${MK_SOURCE_DIR}/blade/builder/include"
#     "${MK_SOURCE_DIR}/blade/runtime/include"
#     "${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/include"
#     "${ASCEND_TOOLKIT_HOME}/tools/tikicpulib/lib/include"
#     "${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/include/experiment/msprof"
#     "${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/include/aclnn/opdev"
#     "${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/include/aclnn"
#     "${ASCEND_TOOLKIT_HOME}/include"
#     "${ASCEND_TOOLKIT_HOME}/include/experiment/runtime"
#     "${ASCEND_TOOLKIT_HOME}/include/experiment/msprof"
#     "${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface"
#     "${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw"
#     "${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl"
#     "${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/pkg_inc/runtime/runtime"
#     "${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/tikcpp/tikcfw"
# )

# function(mk_add_callback CB_NAME)
#     set(CB_SRC "${CMAKE_CURRENT_SOURCE_DIR}/${CB_NAME}/${CB_NAME}.cpp")
#     set(CB_TARGET "${CB_NAME}")

#     if(NOT EXISTS "${CB_SRC}")
#         message(FATAL_ERROR "Callback source not found: ${CB_SRC}")
#     endif()

#     add_library(${CB_TARGET} SHARED
#         ${CB_SRC}
#     )

#     target_compile_options(${CB_TARGET}
#         PRIVATE
#             #${AARCH64_CROSS_B_FLAGS}
#             ${MK_CALLBACK_COMMON_COMPILE_OPTIONS}
#     )

#     # Statically link libstdc++/libgcc so the .so doesn't depend on the
#     # device's older libstdc++ (GLIBCXX_3.4.30).  Without this, callbacks
#     # built with GCC 14.3 fail to dlopen with "GLIBCXX_3.4.32 not found".
#     # Also pass -B flags at link time so g++ finds the correct aarch64 ld.
#     target_link_options(${CB_TARGET}
#         PRIVATE
#             #${AARCH64_CROSS_B_FLAGS}
#             -static-libstdc++ -static-libgcc
#     )

#     target_include_directories(${CB_TARGET}
#         PRIVATE
#             ${MK_CALLBACK_COMMON_INCLUDES}
#     )

#     install(TARGETS ${CB_TARGET}
#         LIBRARY DESTINATION ${MK_CALLBACK_OUTPUT_DIR}
#     )
# endfunction()

# mk_add_callback(print_callback)
# mk_add_callback(skip_inactive_callback)