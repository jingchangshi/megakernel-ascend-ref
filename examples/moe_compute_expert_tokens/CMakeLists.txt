set(CATLASS_MK_SRC_DIR ${3RDPARTY_SRD_DIR}/test/tileops)
set(MOE_COMPUTE_EXPERT_TOKENS_CB_SRC ${MK_SOURCE_DIR}/examples/moe_compute_expert_tokens/cb.cpp)

add_library(moe_compute_expert_tokens_cb SHARED ${MOE_COMPUTE_EXPERT_TOKENS_CB_SRC})

set(MatrixM "2048" CACHE STRING "M dimension")
set(MatrixN "2048" CACHE STRING "N dimension")
set(MatrixK "2048" CACHE STRING "K dimension")
set(MatrixTM "256" CACHE STRING "Tile Shape at M dimension")
set(MatrixTN "512" CACHE STRING "Tile Shape at N dimension")

target_compile_definitions(moe_compute_expert_tokens_cb PRIVATE
    MatrixM=${MatrixM}
    MatrixN=${MatrixN}
    MatrixTM=${MatrixTM}
    MatrixTN=${MatrixTN}
)

install(TARGETS moe_compute_expert_tokens_cb
    LIBRARY DESTINATION ${MK_OUTPUT_DIR}/examples/moe_compute_expert_tokens
)

set(MOE_COMPUTE_EXPERT_TOKENS_SRC
        ${MK_SOURCE_DIR}/examples/moe_compute_expert_tokens/mega_tiled_moe_compute_expert_tokens.cpp
        ${MK_SOURCE_DIR}/examples/moe_compute_expert_tokens/tiling/*
)
set(MOE_COMPUTE_EXPERT_TOKENS_FLAGS
    -O2
    -g
    -x cce
    -std=c++17
    --cce-aicore-arch=dav-c220-vec
)

set(MOE_COMPUTE_EXPERT_TOKENS_INCLUDE_DIR
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include
        -I${ASCEND_TOOLKIT_HOME}/tools/tikicpulib/lib/include
        -I${MK_INCLUDE_DIR}
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/experiment/msprof
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn/opdev
)

set(MOE_COMPUTE_EXPERT_TOKENS_LINK_DIR
        -L${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64
        -L${MK_OUTPUT_DIR}/lib
)

set(MOE_COMPUTE_EXPERT_TOKENS_LINK_LIBRARIES
        -lascendcl -lruntime -lmega -lstdc++ -lnnopbase -lm
)

set(MOE_COMPUTE_EXPERT_TOKENS_EXE moe_compute_expert_tokens_exe)
set(MOE_COMPUTE_EXPERT_TOKENS_BUILD_DIR ${MK_BUILD_DIR}/examples/moe_compute_expert_tokens)

set(MOE_COMPUTE_EXPERT_TOKENS_MACROS
    -DMatrixM=${MatrixM}
    -DMatrixN=${MatrixN}
    -DMatrixK=${MatrixK}
    -DMatrixTM=${MatrixTM}
    -DMatrixTN=${MatrixTN}
)

add_custom_target(build_moe_compute_expert_tokens ALL
    COMMAND ${CCEC} ${MOE_COMPUTE_EXPERT_TOKENS_FLAGS} ${MOE_COMPUTE_EXPERT_TOKENS_MACROS} ${MOE_COMPUTE_EXPERT_TOKENS_INCLUDE_DIR} ${MOE_COMPUTE_EXPERT_TOKENS_LINK_DIR}
            ${MOE_COMPUTE_EXPERT_TOKENS_LINK_LIBRARIES} -o ${MOE_COMPUTE_EXPERT_TOKENS_EXE} ${MOE_COMPUTE_EXPERT_TOKENS_SRC}
    WORKING_DIRECTORY ${MOE_COMPUTE_EXPERT_TOKENS_BUILD_DIR}
)

add_dependencies(build_moe_compute_expert_tokens build_libmega)

install(PROGRAMS ${MOE_COMPUTE_EXPERT_TOKENS_BUILD_DIR}/${MOE_COMPUTE_EXPERT_TOKENS_EXE}
        DESTINATION ${MK_OUTPUT_DIR}/examples/moe_compute_expert_tokens
)

set(MOE_COMPUTE_EXPERT_TOKENS_KERNEL_SRC ${MK_SOURCE_DIR}/examples/moe_compute_expert_tokens/kernel/moe_compute_expert_tokens.cpp)
set(MOE_COMPUTE_EXPERT_TOKENS_KERNEL_FLAGS
        -c
        -O2
        -g
        -x cce
        -std=c++17
        --cce-aicore-only
#        --cce-aicore-arch=dav-c220-cube
        --cce-aicore-arch=dav-c220-vec
        --cce-enable-print
)

set(MOE_COMPUTE_EXPERT_TOKENS_KERNEL_INCLUDE_DIR
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
        -I${ASCEND_TOOLKIT_HOME}/acllib/include
        -I${ASCEND_TOOLKIT_HOME}/
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
        -I${CATLASS_MK_SRC_DIR}/3rdparty/catlass/include
        -I${CATLASS_MK_SRC_DIR}/tileops/basic_matmul_tile
)

set(MOE_COMPUTE_EXPERT_TOKENS_KERNEL_OBJ ${MK_DEMO_BUILD_DIR}/moe_compute_expert_tokens.o)
add_custom_target(build_tile_moe_compute_expert_tokens_op ALL
        COMMAND ${CCEC} ${MOE_COMPUTE_EXPERT_TOKENS_KERNEL_FLAGS} ${MOE_COMPUTE_EXPERT_TOKENS_KERNEL_INCLUDE_DIR} -o ${MOE_COMPUTE_EXPERT_TOKENS_KERNEL_OBJ} ${MOE_COMPUTE_EXPERT_TOKENS_KERNEL_SRC}
        WORKING_DIRECTORY ${MK_DEMO_BUILD_DIR}
)

install(FILES ${MOE_COMPUTE_EXPERT_TOKENS_KERNEL_OBJ}
        DESTINATION ${MK_OUTPUT_DIR}/examples/moe_compute_expert_tokens
)