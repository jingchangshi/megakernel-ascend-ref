set(CATLASS_SRC_DIR ${3RDPARTY_SRD_DIR}/catlass)

set(FAI_CB_SRC ${MK_SOURCE_DIR}/src/cb.cpp)

add_library(fai_cb SHARED ${FAI_CB_SRC})
target_compile_options(fai_cb PRIVATE
        -O2
        -DENABLE_PROFILE
        ${LIBMEGA_EXTRA_FLAGS}
)

target_include_directories(fai_cb PRIVATE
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

install(TARGETS fai_cb
        LIBRARY DESTINATION ${MK_OUTPUT_DIR}/examples/fai
)

set(FAI_SRC ${MK_SOURCE_DIR}/examples/fai/mega_fai.cpp)
set(FAI_FLAGS
        -O2
        -g
        -x cce
        -std=c++17
        --cce-aicore-arch=dav-c220
)

set(FAI_INCLUDE_DIR
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include
        -I${ASCEND_TOOLKIT_HOME}/tools/tikicpulib/lib/include
        -I${MK_INCLUDE_DIR}
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/experiment/msprof
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn/opdev
        -I${CATLASS_SRC_DIR}/include
)

set(FAI_LINK_DIR
        -L${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64
        -L${MK_OUTPUT_DIR}/lib
)

set(FAI_LINK_LIBRARIES
        -lascendcl -lruntime -lmega -lstdc++ -lnnopbase -lm
)

set(FAI_EXE fai_exe)
set(FAI_BUILD_DIR ${MK_BUILD_DIR}/examples/fai)

add_custom_target(build_fai ALL
        COMMAND ${CCEC} ${FAI_FLAGS} ${FAI_INCLUDE_DIR} ${FAI_LINK_DIR}
        ${FAI_LINK_LIBRARIES} -o ${FAI_EXE} ${FAI_SRC}
        WORKING_DIRECTORY ${FAI_BUILD_DIR}
)

add_dependencies(build_fai build_libmega)

install(PROGRAMS ${FAI_BUILD_DIR}/${FAI_EXE}
        DESTINATION ${MK_OUTPUT_DIR}/examples/fai
)

set(FAI_KERNEL_SRC ${MK_SOURCE_DIR}/examples/fai/tiled_fai_op.cpp)
set(FAI_KERNEL_FLAGS
        -c
        -O2
        -g
        -x cce
        -std=c++17
        --cce-aicore-only
        --cce-aicore-arch=dav-c220
)

set(FAI_KERNEL_INCLUDE_DIR
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
        -I${ASCEND_TOOLKIT_HOME}/acllib/include
        -I${ASCEND_TOOLKIT_HOME}/
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
        -I${CATLASS_SRC_DIR}/include
)

set(FAI_KERNEL_OBJ ${FAI_BUILD_DIR}/tiled_fai_op.o)
add_custom_target(build_tile_fai_op ALL
        COMMAND ${CCEC} ${FAI_KERNEL_FLAGS} ${FAI_KERNEL_INCLUDE_DIR} -o ${FAI_KERNEL_OBJ} ${FAI_KERNEL_SRC}
        WORKING_DIRECTORY ${FAI_BUILD_DIR}
)

install(FILES ${FAI_KERNEL_OBJ}
        DESTINATION ${MK_OUTPUT_DIR}/examples/fai
)