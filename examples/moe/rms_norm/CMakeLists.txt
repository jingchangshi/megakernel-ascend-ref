set(RMS_NORM_CB_SRC ${MK_SOURCE_DIR}/src/cb.cpp)

add_library(rms_norm_cb SHARED ${RMS_NORM_CB_SRC})

install(TARGETS rms_norm_cb
    LIBRARY DESTINATION ${MK_OUTPUT_DIR}/examples/rms_norm
)

set(RMS_NORM_DEMO_SRC ${MK_SOURCE_DIR}/examples/rms_norm/RmsNormNodeTest.cpp)
set(RMS_NORM_DEMO_FLAGS
    -g
    -O2
    --cce-aicore-arch=dav-c220-vec
    -x cce 
    -std=c++17
)

set(RMS_NORM_DEMO_INCLUDE_DIR
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include 
    -I${ASCEND_TOOLKIT_HOME}/tools/tikicpulib/lib/include
    -I${MK_INCLUDE_DIR}
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/experiment/msprof
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn/opdev
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn
)

set(RMS_NORM_DEMO_LINK_DIR
    -L${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64
    -L${MK_OUTPUT_DIR}/lib
    -L/usr/local/Ascend/driver/lib64/common/
)

set(RMS_NORM_DEMO_LINK_LIBRARIES
    -lascendcl -lruntime -lmega -lstdc++ -lnnopbase
    -lplatform -ltiling_api -lregister -lascendalog -lsecurec -lm
)

set(RMS_NORM_DEMO_EXE rms_norm_demo_exe)
set(MK_RMS_NORM_BUILD_DIR ${MK_BUILD_DIR}/examples/rms_norm)

add_custom_target(build_rms_norm_demo ALL
    COMMAND ${CCEC} ${RMS_NORM_DEMO_FLAGS} ${RMS_NORM_DEMO_INCLUDE_DIR} ${RMS_NORM_DEMO_SRC} 
            ${RMS_NORM_DEMO_LINK_DIR} ${RMS_NORM_DEMO_LINK_LIBRARIES} -o ${RMS_NORM_DEMO_EXE}
    WORKING_DIRECTORY ${MK_RMS_NORM_BUILD_DIR}
)

add_dependencies(build_rms_norm_demo build_libmega)

install(PROGRAMS ${MK_RMS_NORM_BUILD_DIR}/${RMS_NORM_DEMO_EXE}
    DESTINATION ${MK_OUTPUT_DIR}/examples/rms_norm
)

set(RMS_NORM_SRC ${MK_SOURCE_DIR}/examples/rms_norm/kernel/rms_norm.cpp)
set(RMS_NORM_FLAGS
    -c 
    -O2
    -g 
    -x cce 
    -std=c++17
    --cce-aicore-only
    --cce-aicore-arch=dav-c220-vec
)

set(RMS_NORM_INCLUDE_DIR
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
    -I${ASCEND_TOOLKIT_HOME}/acllib/include
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
)

set(RMS_NORM_OBJ ${MK_RMS_NORM_BUILD_DIR}/rms_norm_op.o)
add_custom_target(build_rms_norm_op ALL
    COMMAND ${CCEC} ${RMS_NORM_FLAGS} ${RMS_NORM_INCLUDE_DIR} -o ${RMS_NORM_OBJ} ${RMS_NORM_SRC}
    WORKING_DIRECTORY ${MK_RMS_NORM_BUILD_DIR}
)

install(FILES ${RMS_NORM_OBJ}
    DESTINATION ${MK_OUTPUT_DIR}/examples/rms_norm
)

