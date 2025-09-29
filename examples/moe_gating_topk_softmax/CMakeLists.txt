set(CATLASS_MK_SRC_DIR ${3RDPARTY_SRD_DIR}/test/tileops)
set(MOE_GATING_TOPK_SOFTMAX_CB_SRC ${MK_SOURCE_DIR}/examples/moe_gating_topk_softmax/cb.cpp)

add_library(moe_gating_topk_softmax_cb SHARED ${MOE_GATING_TOPK_SOFTMAX_CB_SRC})

set(ROW "3500" CACHE STRING "ROW dimension")
set(COL "128" CACHE STRING "COL dimension")

target_compile_definitions(moe_gating_topk_softmax_cb PRIVATE
    ROW=${ROW}
    COL=${COL}
)

install(TARGETS moe_gating_topk_softmax_cb
    LIBRARY DESTINATION ${MK_OUTPUT_DIR}/examples/moe_gating_topk_softmax
)

set(MOE_GATING_TOPK_SOFTMAX_SRC
        ${MK_SOURCE_DIR}/examples/moe_gating_topk_softmax/mega_moe_gating_topk_softmax.cpp
        ${MK_SOURCE_DIR}/examples/moe_gating_topk_softmax/tiling/*
)
set(MOE_GATING_TOPK_SOFTMAX_FLAGS
    -O2
    -g
    -x cce
    -std=c++17
    --cce-aicore-arch=dav-c220-vec
)

set(MOE_GATING_TOPK_SOFTMAX_INCLUDE_DIR
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include
        -I${ASCEND_TOOLKIT_HOME}/tools/tikicpulib/lib/include
        -I${MK_INCLUDE_DIR}
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/experiment/msprof
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn/opdev
)

set(MOE_GATING_TOPK_SOFTMAX_LINK_DIR
        -L${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64
        -L${MK_OUTPUT_DIR}/lib
)

set(MOE_GATING_TOPK_SOFTMAX_LINK_LIBRARIES
        -lascendcl -lruntime -lmega -lstdc++ -lnnopbase -lm
)

set(MOE_GATING_TOPK_SOFTMAX_EXE moe_gating_topk_softmax_exe)
set(MOE_GATING_TOPK_SOFTMAX_BUILD_DIR ${MK_BUILD_DIR}/examples/moe_gating_topk_softmax)

set(MOE_GATING_TOPK_SOFTMAX_MACROS
    -DROW=${ROW}
    -DCOL=${COL}
    -DMatrixK=${MatrixK}
)

add_custom_target(build_moe_gating_topk_softmax ALL
    COMMAND ${CCEC} ${MOE_GATING_TOPK_SOFTMAX_FLAGS} ${MOE_GATING_TOPK_SOFTMAX_MACROS} ${MOE_GATING_TOPK_SOFTMAX_INCLUDE_DIR} ${MOE_GATING_TOPK_SOFTMAX_LINK_DIR}
            ${MOE_GATING_TOPK_SOFTMAX_LINK_LIBRARIES} -o ${MOE_GATING_TOPK_SOFTMAX_EXE} ${MOE_GATING_TOPK_SOFTMAX_SRC}
    WORKING_DIRECTORY ${MOE_GATING_TOPK_SOFTMAX_BUILD_DIR}
)

add_dependencies(build_moe_gating_topk_softmax build_libmega)

install(PROGRAMS ${MOE_GATING_TOPK_SOFTMAX_BUILD_DIR}/${MOE_GATING_TOPK_SOFTMAX_EXE}
        DESTINATION ${MK_OUTPUT_DIR}/examples/moe_gating_topk_softmax
)

set(MOE_GATING_TOPK_SOFTMAX_KERNEL_SRC ${MK_SOURCE_DIR}/examples/moe_gating_topk_softmax/kernel/moe_gating_topk_softmax.cpp)
set(MOE_GATING_TOPK_SOFTMAX_KERNEL_FLAGS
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

set(MOE_GATING_TOPK_SOFTMAX_KERNEL_INCLUDE_DIR
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
        -I${ASCEND_TOOLKIT_HOME}/acllib/include
        -I${ASCEND_TOOLKIT_HOME}/
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
        -I${CATLASS_MK_SRC_DIR}/3rdparty/catlass/include
        -I${CATLASS_MK_SRC_DIR}/tileops/basic_matmul_tile
)

set(MOE_GATING_TOPK_SOFTMAX_KERNEL_OBJ ${MK_DEMO_BUILD_DIR}/moe_gating_topk_softmax.o)
add_custom_target(build_tile_moe_gating_topk_softmax_op ALL
        COMMAND ${CCEC} ${MOE_GATING_TOPK_SOFTMAX_KERNEL_FLAGS} ${MOE_GATING_TOPK_SOFTMAX_KERNEL_INCLUDE_DIR} -o ${MOE_GATING_TOPK_SOFTMAX_KERNEL_OBJ} ${MOE_GATING_TOPK_SOFTMAX_KERNEL_SRC}
        WORKING_DIRECTORY ${MK_DEMO_BUILD_DIR}
)

install(FILES ${MOE_GATING_TOPK_SOFTMAX_KERNEL_OBJ}
        DESTINATION ${MK_OUTPUT_DIR}/examples/moe_gating_topk_softmax
)