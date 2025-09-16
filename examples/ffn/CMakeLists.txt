set(CATLASS_MK_SRC_DIR ${3RDPARTY_SRD_DIR}/test/tileops)
set(FFN_CB_SRC ${MK_SOURCE_DIR}/examples/ffn/cb.cpp)

add_library(ffn_cb SHARED ${FFN_CB_SRC})

target_compile_options(ffn_cb PRIVATE -std=c++17)

install(TARGETS ffn_cb
        LIBRARY DESTINATION ${MK_OUTPUT_DIR}/examples/ffn
)

set(FFN_SRC
        ${MK_SOURCE_DIR}/examples/ffn/mega_ffn.cpp
        ${MK_SOURCE_DIR}/examples/ffn/swiglu_tiling/*
)
set(FFN_FLAGS
        -O2
        -g
        -x cce
        -std=c++17
        --cce-aicore-arch=dav-c220
)

set(FFN_INCLUDE_DIR
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include
        -I${ASCEND_TOOLKIT_HOME}/tools/tikicpulib/lib/include
        -I${MK_INCLUDE_DIR}
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/experiment/msprof
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn/opdev
)

set(FFN_LINK_DIR
        -L${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64
        -L${MK_OUTPUT_DIR}/lib
)

set(FFN_LINK_LIBRARIES
        -lascendcl -lruntime -lmega -lstdc++ -lnnopbase -lm
)

set(FFN_EXE ffn_exe)
set(FFN_BUILD_DIR ${MK_BUILD_DIR}/examples/ffn)

add_custom_target(build_ffn ALL
    COMMAND ${CCEC} ${FFN_FLAGS} ${FFN_INCLUDE_DIR} ${FFN_LINK_DIR}
            ${FFN_LINK_LIBRARIES} -o ${FFN_EXE} ${FFN_SRC}
    WORKING_DIRECTORY ${FFN_BUILD_DIR}
)

add_dependencies(build_ffn build_libmega)

install(PROGRAMS ${FFN_BUILD_DIR}/${FFN_EXE}
        DESTINATION ${MK_OUTPUT_DIR}/examples/ffn
)

set(SWIGLU_KERNEL_SRC ${MK_SOURCE_DIR}/examples/ffn/kernels/swiglu_forward.cpp)
set(SWIGLU_KERNEL_FLAGS
        -c
        -O2
        -g
        -x cce
        -std=c++17
        --cce-aicore-only
        --cce-aicore-arch=dav-c220-vec
        --cce-enable-print
)

set(SWIGLU_KERNEL_INCLUDE_DIR
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
        -I${ASCEND_TOOLKIT_HOME}/acllib/include
        -I${ASCEND_TOOLKIT_HOME}/
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
        -I${CATLASS_MK_SRC_DIR}/3rdparty/catlass/include
        -I${CATLASS_MK_SRC_DIR}/tileops/basic_matmul_tile
)

set(SWIGLU_KERNEL_OBJ ${FFN_BUILD_DIR}/swiglu_forward.o)
add_custom_target(build_tile_swiglu_op ALL
        COMMAND ${CCEC} ${SWIGLU_KERNEL_FLAGS} ${SWIGLU_KERNEL_INCLUDE_DIR} -o ${SWIGLU_KERNEL_OBJ} ${SWIGLU_KERNEL_SRC}
        WORKING_DIRECTORY ${FFN_BUILD_DIR}
)

install(FILES ${SWIGLU_KERNEL_OBJ}
        DESTINATION ${MK_OUTPUT_DIR}/examples/ffn
)

set(PROJ_KERNEL_SRC ${MK_SOURCE_DIR}/examples/ffn/kernels/tiled_matmul_op.cpp)
set(PROJ_KERNEL_FLAGS
        -c
        -O2
        -g
        -x cce
        -std=c++17
        --cce-aicore-only
        --cce-aicore-arch=dav-c220-cube
        --cce-enable-print
)

set(PROJ_KERNEL_INCLUDE_DIR
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
        -I${ASCEND_TOOLKIT_HOME}/acllib/include
        -I${ASCEND_TOOLKIT_HOME}/
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
        -I${CATLASS_MK_SRC_DIR}/3rdparty/catlass/include
        -I${CATLASS_MK_SRC_DIR}/tileops/basic_matmul_tile
)

set(PROJ_KERNEL_OBJ ${FFN_BUILD_DIR}/tile_up_proj_op.o)
add_custom_target(build_tiled_matmul_op ALL
        COMMAND ${CCEC} ${PROJ_KERNEL_FLAGS} ${PROJ_KERNEL_INCLUDE_DIR} -o ${PROJ_KERNEL_OBJ} ${PROJ_KERNEL_SRC}
        WORKING_DIRECTORY ${FFN_BUILD_DIR}
)

install(FILES ${PROJ_KERNEL_OBJ}
        DESTINATION ${MK_OUTPUT_DIR}/examples/ffn
)