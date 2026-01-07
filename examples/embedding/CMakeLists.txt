set(CATLASS_MK_SRC_DIR ${3RDPARTY_SRD_DIR}/test/tileops)
set(EMB_CB_SRC ${MK_SOURCE_DIR}/src/cb.cpp)

add_library(emb_cb SHARED ${EMB_CB_SRC})

target_compile_options(emb_cb PRIVATE -std=c++17)

install(TARGETS emb_cb
    LIBRARY DESTINATION ${MK_OUTPUT_DIR}/examples/embedding
)

set(EMB_SRC
        ${MK_SOURCE_DIR}/examples/embedding/mega_embedding.cpp
        ${MK_SOURCE_DIR}/examples/embedding/tiling/*
)
set(EMB_FLAGS
    -O2
    -g
    -x cce
    -std=c++17
    --cce-aicore-arch=dav-c220-vec
)

set(EMB_INCLUDE_DIR
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include
        -I${ASCEND_TOOLKIT_HOME}/tools/tikicpulib/lib/include
        -I${MK_INCLUDE_DIR}
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/experiment/msprof
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn/opdev
)

set(EMB_LINK_DIR
        -L${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64
        -L${MK_OUTPUT_DIR}/lib
        -L/usr/local/Ascend/driver/lib64/common/
)

set(EMB_LINK_LIBRARIES
        -lascendcl -lruntime -lmega -lstdc++ -lnnopbase
        -lplatform -ltiling_api -lregister -lascendalog -lsecurec -lm
)

set(EMB_EXE emb_exe)
set(EMB_BUILD_DIR ${MK_BUILD_DIR}/examples/embedding)

add_custom_target(build_emb ALL
    COMMAND ${CCEC} ${EMB_FLAGS} ${EMB_INCLUDE_DIR} ${EMB_LINK_DIR}
            ${EMB_LINK_LIBRARIES} -o ${EMB_EXE} ${EMB_SRC}
    WORKING_DIRECTORY ${EMB_BUILD_DIR}
)

add_dependencies(build_emb build_libmega)

install(PROGRAMS ${EMB_BUILD_DIR}/${EMB_EXE}
        DESTINATION ${MK_OUTPUT_DIR}/examples/embedding
)

set(GATHER_KERNEL_SRC ${MK_SOURCE_DIR}/examples/embedding/kernel/gather_v2.cpp)
set(GATHER_KERNEL_FLAGS
        -c
        -O2
        -g
        -x cce
        -std=c++17
        --cce-aicore-only
        --cce-aicore-arch=dav-c220-vec
        --cce-enable-print
)

set(GATHER_KERNEL_INCLUDE_DIR
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
        -I${ASCEND_TOOLKIT_HOME}/acllib/include
        -I${ASCEND_TOOLKIT_HOME}/
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
        -I${CATLASS_MK_SRC_DIR}/3rdparty/catlass/include
        -I${CATLASS_MK_SRC_DIR}/tileops/basic_matmul_tile
)

set(GATHER_KERNEL_OBJ ${EMB_BUILD_DIR}/gather_v2.o)
add_custom_target(build_tile_gather_v2_op ALL
        COMMAND ${CCEC} ${GATHER_KERNEL_FLAGS} ${GATHER_KERNEL_INCLUDE_DIR} -o ${GATHER_KERNEL_OBJ} ${GATHER_KERNEL_SRC}
        WORKING_DIRECTORY ${EMB_BUILD_DIR}
)

install(FILES ${GATHER_KERNEL_OBJ}
        DESTINATION ${MK_OUTPUT_DIR}/examples/embedding
)

