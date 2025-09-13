set(CATLASS_MK_SRC_DIR ${3RDPARTY_SRD_DIR}/test/tileops)
set(SWIGLU_CB_SRC ${MK_SOURCE_DIR}/examples/swiglu_forward/cb.cpp)

add_library(swiglu_cb SHARED ${SWIGLU_CB_SRC})

set(MatrixM "2048" CACHE STRING "M dimension")
set(MatrixN "2048" CACHE STRING "N dimension")
set(MatrixK "2048" CACHE STRING "K dimension")
set(MatrixTM "256" CACHE STRING "Tile Shape at M dimension")
set(MatrixTN "512" CACHE STRING "Tile Shape at N dimension")

target_compile_definitions(swiglu_cb PRIVATE
    MatrixM=${MatrixM}
    MatrixN=${MatrixN}
    MatrixTM=${MatrixTM}
    MatrixTN=${MatrixTN}
)

install(TARGETS swiglu_cb
    LIBRARY DESTINATION ${MK_OUTPUT_DIR}/examples/swiglu_forward
)

set(SWIGLU_SRC
        ${MK_SOURCE_DIR}/examples/swiglu_forward/mega_tiled_swiglu.cpp
        ${MK_SOURCE_DIR}/examples/swiglu_forward/tiling/*
)
set(SWIGLU_FLAGS
    -O2
    -g
    -x cce
    -std=c++17
    --cce-aicore-arch=dav-c220-vec
)

set(SWIGLU_INCLUDE_DIR
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include
        -I${ASCEND_TOOLKIT_HOME}/tools/tikicpulib/lib/include
        -I${MK_INCLUDE_DIR}
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/experiment/msprof
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn/opdev
)

set(SWIGLU_LINK_DIR
        -L${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64
        -L${MK_OUTPUT_DIR}/lib
)

set(SWIGLU_LINK_LIBRARIES
        -lascendcl -lruntime -lmega -lstdc++ -lnnopbase -lm
)

set(SWIGLU_EXE swiglu_exe)
<<<<<<< HEAD
<<<<<<< HEAD
set(SWIGLU_BUILD_DIR ${MK_BUILD_DIR}/examples/swiglu_forward)
=======
set(SWIGLU_BUILD_DIR ${MK_BUILD_DIR}/examples/matmul)
>>>>>>> 0e8d3c2 (clean code)
=======
set(SWIGLU_BUILD_DIR ${MK_BUILD_DIR}/examples/swiglu_forward)
>>>>>>> 537cd09 (moe_compute_expert_tokens 算子合入)

set(SWIGLU_MACROS
    -DMatrixM=${MatrixM}
    -DMatrixN=${MatrixN}
    -DMatrixK=${MatrixK}
    -DMatrixTM=${MatrixTM}
    -DMatrixTN=${MatrixTN}
)

add_custom_target(build_swiglu ALL
    COMMAND ${CCEC} ${SWIGLU_FLAGS} ${SWIGLU_MACROS} ${SWIGLU_INCLUDE_DIR} ${SWIGLU_LINK_DIR}
            ${SWIGLU_LINK_LIBRARIES} -o ${SWIGLU_EXE} ${SWIGLU_SRC}
    WORKING_DIRECTORY ${SWIGLU_BUILD_DIR}
)

add_dependencies(build_swiglu build_libmega)

install(PROGRAMS ${SWIGLU_BUILD_DIR}/${SWIGLU_EXE}
        DESTINATION ${MK_OUTPUT_DIR}/examples/swiglu_forward
)

set(SWIGLU_KERNEL_SRC ${MK_SOURCE_DIR}/examples/swiglu_forward/kernel/swiglu_forward.cpp)
set(SWIGLU_KERNEL_FLAGS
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

set(SWIGLU_KERNEL_INCLUDE_DIR
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
        -I${ASCEND_TOOLKIT_HOME}/acllib/include
        -I${ASCEND_TOOLKIT_HOME}/
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
        -I${CATLASS_MK_SRC_DIR}/3rdparty/catlass/include
        -I${CATLASS_MK_SRC_DIR}/tileops/basic_matmul_tile
)

set(SWIGLU_KERNEL_OBJ ${MK_DEMO_BUILD_DIR}/swiglu_forward.o)
add_custom_target(build_tile_swiglu_op ALL
        COMMAND ${CCEC} ${SWIGLU_KERNEL_FLAGS} ${SWIGLU_KERNEL_INCLUDE_DIR} -o ${SWIGLU_KERNEL_OBJ} ${SWIGLU_KERNEL_SRC}
        WORKING_DIRECTORY ${MK_DEMO_BUILD_DIR}
)

install(FILES ${SWIGLU_KERNEL_OBJ}
        DESTINATION ${MK_OUTPUT_DIR}/examples/swiglu_forward
)