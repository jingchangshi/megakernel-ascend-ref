set(INPLACE_COPY_CB_SRC ${MK_SOURCE_DIR}/examples/InplaceCopy/cb.cpp)

add_library(InplaceCopy_cb SHARED ${INPLACE_COPY_CB_SRC})

install(TARGETS InplaceCopy_cb
    LIBRARY DESTINATION ${MK_OUTPUT_DIR}/examples/InplaceCopy
)

set(INPLACE_COPY_DEMO_SRC 
    ${MK_SOURCE_DIR}/examples/InplaceCopy/InplaceCopy_demo.cpp
    ${MK_SOURCE_DIR}/examples/InplaceCopy/tiling/*
)
set(INPLACE_COPY_DEMO_FLAGS
    -g
    -O2
    --cce-aicore-arch=dav-c220-vec
    -x cce 
    -std=c++17
)

set(INPLACE_COPY_DEMO_INCLUDE_DIR
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include 
    -I${ASCEND_TOOLKIT_HOME}/tools/tikicpulib/lib/include
    -I${MK_INCLUDE_DIR}
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/experiment/msprof
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn/opdev
)

set(INPLACE_COPY_DEMO_LINK_DIR
    -L${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64
    -L${MK_OUTPUT_DIR}/lib
    -L/usr/local/Ascend/driver/lib64/common/
)

set(INPLACE_COPY_DEMO_LINK_LIBRARIES
    -lascendcl -lruntime -lmega -lstdc++ -lnnopbase
    -lplatform -ltiling_api -lregister -lascendalog -lsecurec -lm
)

set(INPLACE_COPY_DEMO_EXE InplaceCopy_demo_exe)
set(MK_INPLACE_COPY_BUILD_DIR ${MK_BUILD_DIR}/examples/InplaceCopy)

add_custom_target(build_InplaceCopy_demo ALL
    COMMAND ${CCEC} ${INPLACE_COPY_DEMO_FLAGS} ${INPLACE_COPY_DEMO_INCLUDE_DIR} ${INPLACE_COPY_DEMO_SRC} 
            ${INPLACE_COPY_DEMO_LINK_DIR} ${INPLACE_COPY_DEMO_LINK_LIBRARIES} -o ${INPLACE_COPY_DEMO_EXE}
    WORKING_DIRECTORY ${MK_INPLACE_COPY_BUILD_DIR}
)

add_dependencies(build_InplaceCopy_demo build_libmega)

install(PROGRAMS ${MK_INPLACE_COPY_BUILD_DIR}/${INPLACE_COPY_DEMO_EXE}
    DESTINATION ${MK_OUTPUT_DIR}/examples/InplaceCopy
)

set(INPLACE_COPY_SRC ${MK_SOURCE_DIR}/examples/InplaceCopy/kernel/InplaceCopy.cpp)
set(INPLACE_COPY_FLAGS
    -c 
    -O2
    -g 
    -x cce 
    -std=c++17
    --cce-aicore-only
    --cce-aicore-arch=dav-c220-vec
)

set(INPLACE_COPY_INCLUDE_DIR
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
    -I${ASCEND_TOOLKIT_HOME}/acllib/include
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
)

set(INPLACE_COPY_OBJ ${MK_INPLACE_COPY_BUILD_DIR}/InplaceCopy_op.o)
add_custom_target(build_InplaceCopy_op ALL
    COMMAND ${CCEC} ${INPLACE_COPY_FLAGS} ${INPLACE_COPY_INCLUDE_DIR} -o ${INPLACE_COPY_OBJ} ${INPLACE_COPY_SRC}
    WORKING_DIRECTORY ${MK_INPLACE_COPY_BUILD_DIR}
)

install(FILES ${INPLACE_COPY_OBJ}
    DESTINATION ${MK_OUTPUT_DIR}/examples/InplaceCopy
)

