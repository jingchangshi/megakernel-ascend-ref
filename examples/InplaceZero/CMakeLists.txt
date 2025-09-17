set(INPLACE_ZERO_CB_SRC ${MK_SOURCE_DIR}/examples/InplaceZero/cb.cpp)

add_library(InplaceZero_cb SHARED ${INPLACE_ZERO_CB_SRC})

install(TARGETS InplaceZero_cb
    LIBRARY DESTINATION ${MK_OUTPUT_DIR}/examples/InplaceZero
)

set(INPLACE_ZERO_DEMO_SRC 
    ${MK_SOURCE_DIR}/examples/InplaceZero/InplaceZero_demo.cpp
    ${MK_SOURCE_DIR}/examples/InplaceZero/tiling/*
)
set(INPLACE_ZERO_DEMO_FLAGS
    -g
    -O2
    --cce-aicore-arch=dav-c220-vec
    -x cce 
    -std=c++17
)

set(INPLACE_ZERO_DEMO_INCLUDE_DIR
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include 
    -I${ASCEND_TOOLKIT_HOME}/tools/tikicpulib/lib/include
    -I${MK_INCLUDE_DIR}
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/experiment/msprof
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn/opdev
)

set(INPLACE_ZERO_DEMO_LINK_DIR
    -L${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64
    -L${MK_OUTPUT_DIR}/lib
    -L/usr/local/Ascend/driver/lib64/common/
)

set(INPLACE_ZERO_DEMO_LINK_LIBRARIES
    -lascendcl -lruntime -lmega -lstdc++ -lnnopbase
    -lplatform -ltiling_api -lregister -lascendalog -lsecurec -lm
)

set(INPLACE_ZERO_DEMO_EXE InplaceZero_demo_exe)
set(MK_INPLACE_ZERO_BUILD_DIR ${MK_BUILD_DIR}/examples/InplaceZero)

add_custom_target(build_InplaceZero_demo ALL
    COMMAND ${CCEC} ${INPLACE_ZERO_DEMO_FLAGS} ${INPLACE_ZERO_DEMO_INCLUDE_DIR} ${INPLACE_ZERO_DEMO_SRC} 
            ${INPLACE_ZERO_DEMO_LINK_DIR} ${INPLACE_ZERO_DEMO_LINK_LIBRARIES} -o ${INPLACE_ZERO_DEMO_EXE}
    WORKING_DIRECTORY ${MK_INPLACE_ZERO_BUILD_DIR}
)

add_dependencies(build_InplaceZero_demo build_libmega)

install(PROGRAMS ${MK_INPLACE_ZERO_BUILD_DIR}/${INPLACE_ZERO_DEMO_EXE}
    DESTINATION ${MK_OUTPUT_DIR}/examples/InplaceZero
)

set(INPLACE_ZERO_SRC ${MK_SOURCE_DIR}/examples/InplaceZero/kernel/InplaceZero.cpp)
set(INPLACE_ZERO_FLAGS
    -c 
    -O2
    -g 
    -x cce 
    -std=c++17
    --cce-aicore-only
    --cce-aicore-arch=dav-c220-vec
)

set(INPLACE_ZERO_INCLUDE_DIR
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
    -I${ASCEND_TOOLKIT_HOME}/acllib/include
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
)

set(INPLACE_ZERO_OBJ ${MK_INPLACE_ZERO_BUILD_DIR}/InplaceZero_op.o)
add_custom_target(build_InplaceZero_op ALL
    COMMAND ${CCEC} ${INPLACE_ZERO_FLAGS} ${INPLACE_ZERO_INCLUDE_DIR} -o ${INPLACE_ZERO_OBJ} ${INPLACE_ZERO_SRC}
    WORKING_DIRECTORY ${MK_INPLACE_ZERO_BUILD_DIR}
)

install(FILES ${INPLACE_ZERO_OBJ}
    DESTINATION ${MK_OUTPUT_DIR}/examples/InplaceZero
)

