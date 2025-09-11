set(ADD_RMS_NORM_CB_SRC ${MK_SOURCE_DIR}/examples/add_rms_norm/cb.cpp)

add_library(add_rms_norm_cb SHARED ${ADD_RMS_NORM_CB_SRC})

install(TARGETS add_rms_norm_cb
    LIBRARY DESTINATION ${MK_OUTPUT_DIR}/examples/add_rms_norm
)

set(ADD_RMS_NORM_DEMO_SRC ${MK_SOURCE_DIR}/examples/add_rms_norm/add_rms_norm_demo.cpp)
set(ADD_RMS_NORM_DEMO_FLAGS
    -g
    -O2
    --cce-aicore-arch=dav-c220-vec
    -x cce 
    -std=c++17
)

set(ADD_RMS_NORM_DEMO_INCLUDE_DIR
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include 
    -I${ASCEND_TOOLKIT_HOME}/tools/tikicpulib/lib/include
    -I${MK_INCLUDE_DIR}
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/experiment/msprof
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn/opdev
)

set(ADD_RMS_NORM_DEMO_LINK_DIR
    -L${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64
    -L${MK_OUTPUT_DIR}/lib
    -L/usr/local/Ascend/driver/lib64/common/
)

set(ADD_RMS_NORM_DEMO_LINK_LIBRARIES
    -lascendcl -lruntime -lmega -lstdc++ -lnnopbase
    -lplatform -ltiling_api -lregister -lascendalog -lsecurec -lm
)

set(ADD_RMS_NORM_DEMO_EXE add_rms_norm_demo_exe)
set(MK_ADD_RMS_NORM_BUILD_DIR ${MK_BUILD_DIR}/examples/add_rms_norm)

add_custom_target(build_add_rms_norm_demo ALL
    COMMAND ${CCEC} ${ADD_RMS_NORM_DEMO_FLAGS} ${ADD_RMS_NORM_DEMO_INCLUDE_DIR} ${ADD_RMS_NORM_DEMO_SRC} 
            ${ADD_RMS_NORM_DEMO_LINK_DIR} ${ADD_RMS_NORM_DEMO_LINK_LIBRARIES} -o ${ADD_RMS_NORM_DEMO_EXE}
    WORKING_DIRECTORY ${MK_ADD_RMS_NORM_BUILD_DIR}
)

add_dependencies(build_add_rms_norm_demo build_libmega)

install(PROGRAMS ${MK_ADD_RMS_NORM_BUILD_DIR}/${ADD_RMS_NORM_DEMO_EXE}
    DESTINATION ${MK_OUTPUT_DIR}/examples/add_rms_norm
)

set(ADD_RMS_NORM_SRC ${MK_SOURCE_DIR}/examples/add_rms_norm/kernel/add_rms_norm.cpp)
set(ADD_RMS_NORM_FLAGS
    -c 
    -O2
    -g 
    -x cce 
    -std=c++17
    --cce-aicore-only
    --cce-aicore-arch=dav-c220-vec
)

set(ADD_RMS_NORM_INCLUDE_DIR
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
    -I${ASCEND_TOOLKIT_HOME}/acllib/include
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
)

set(ADD_RMS_NORM_OBJ ${MK_ADD_RMS_NORM_BUILD_DIR}/add_rms_norm_op.o)
add_custom_target(build_add_rms_norm_op ALL
    COMMAND ${CCEC} ${ADD_RMS_NORM_FLAGS} ${ADD_RMS_NORM_INCLUDE_DIR} -o ${ADD_RMS_NORM_OBJ} ${ADD_RMS_NORM_SRC}
    WORKING_DIRECTORY ${MK_ADD_RMS_NORM_BUILD_DIR}
)

install(FILES ${ADD_RMS_NORM_OBJ}
    DESTINATION ${MK_OUTPUT_DIR}/examples/add_rms_norm
)

