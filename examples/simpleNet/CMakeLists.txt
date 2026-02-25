set(CATLASS_SRC_DIR ${3RDPARTY_SRD_DIR}/catlass)
set(NET_CB_SRC ${MK_SOURCE_DIR}/src/cb.cpp)
add_library(net_cb SHARED ${NET_CB_SRC})
target_compile_options(net_cb PRIVATE -O2 -DENABLE_PROFILE ${LIBMEGA_EXTRA_FLAGS})
target_include_directories(net_cb PRIVATE
        "${ASCEND_TOOLKIT_HOME}/aarch64-linux/include"
        "${ASCEND_TOOLKIT_HOME}/tools/tikicpulib/lib/include"
        "${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/experiment/msprof"
        "${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn/opdev"
        "${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn"
        "${ASCEND_TOOLKIT_HOME}/include"
        "${ASCEND_TOOLKIT_HOME}/include/experiment/runtime"
        "${ASCEND_TOOLKIT_HOME}/include/experiment/msprof"
        "${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface"
        "${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw"
        "${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl"
)
install(TARGETS net_cb LIBRARY DESTINATION ${MK_OUTPUT_DIR}/examples/simpleNet)

set(NET_SRC ${MK_SOURCE_DIR}/examples/simpleNet/mega_simple_net.cpp ${MK_SOURCE_DIR}/examples/simpleNet/tiling/*)
set(NET_FLAGS -O2 -g -xcce -std=c++17 --cce-aicore-arch=dav-c220-vec)
set(NET_INCLUDE_DIR
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include
    -I${ASCEND_TOOLKIT_HOME}/tools/tikicpulib/lib/include
    -I${MK_INCLUDE_DIR}
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/experiment/msprof
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn/opdev
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
    -I${ASCEND_TOOLKIT_HOME}/acllib/include
    -I${ASCEND_TOOLKIT_HOME}
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
)
set(NET_LINK_DIR -L${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64 -L${MK_OUTPUT_DIR}/lib)
set(NET_LINK_LIBRARIES -lascendcl -lruntime -lmega -lstdc++ -lnnopbase)
set(NET_EXE net_exe)
set(NET_BUILD_DIR ${MK_BUILD_DIR}/examples/simpleNet)
add_custom_target(build_net ALL
    COMMAND ${CCEC} ${NET_FLAGS} ${NET_INCLUDE_DIR} ${NET_LINK_DIR} ${NET_LINK_LIBRARIES} -o ${NET_EXE} ${NET_SRC}
    WORKING_DIRECTORY ${NET_BUILD_DIR}
)
add_dependencies(build_net build_libmega)
install(PROGRAMS ${NET_BUILD_DIR}/${NET_EXE} DESTINATION ${MK_OUTPUT_DIR}/examples/simpleNet)

set(MATMUL_KERNEL_SRC ${MK_SOURCE_DIR}/examples/matmul/tiled_matmul_op.cpp)
set(MATMUL_KERNEL_FLAGS -c -O2 -xcce -std=c++17 --cce-aicore-only --cce-aicore-arch=dav-c220-cube)
set(MATMUL_KERNEL_INCLUDE_DIR
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
    -I${ASCEND_TOOLKIT_HOME}/acllib/include
    -I${ASCEND_TOOLKIT_HOME}/
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
    -I${CATLASS_SRC_DIR}/include
)
set(MATMUL_KERNEL_OBJ ${NET_BUILD_DIR}/tiled_matmul_op.o)
add_custom_target(build_tiled_matmul_op ALL
    COMMAND ${CCEC} ${MATMUL_KERNEL_FLAGS} ${MATMUL_KERNEL_INCLUDE_DIR} -o ${MATMUL_KERNEL_OBJ} ${MATMUL_KERNEL_SRC}
    WORKING_DIRECTORY ${NET_BUILD_DIR}
)
install(FILES ${MATMUL_KERNEL_OBJ} DESTINATION ${MK_OUTPUT_DIR}/examples/simpleNet)

set(SWIGLU_KERNEL_SRC ${MK_SOURCE_DIR}/examples/simpleNet/kernel/swiglu_forward.cpp)
set(SWIGLU_KERNEL_FLAGS -c -O2 -g -xcce -std=c++17 --cce-aicore-only --cce-aicore-arch=dav-c220-vec)
set(SWIGLU_KERNEL_INCLUDE_DIR
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
    -I${ASCEND_TOOLKIT_HOME}/acllib/include
    -I${ASCEND_TOOLKIT_HOME}/
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
)
set(SWIGLU_KERNEL_OBJ ${NET_BUILD_DIR}/swiglu_forward.o)
add_custom_target(build_tile_swiglu_op ALL
        COMMAND ${CCEC} ${SWIGLU_KERNEL_FLAGS} ${SWIGLU_KERNEL_INCLUDE_DIR} -o ${SWIGLU_KERNEL_OBJ} ${SWIGLU_KERNEL_SRC}
        WORKING_DIRECTORY ${NET_BUILD_DIR}
)
install(FILES ${SWIGLU_KERNEL_OBJ} DESTINATION ${MK_OUTPUT_DIR}/examples/simpleNet)