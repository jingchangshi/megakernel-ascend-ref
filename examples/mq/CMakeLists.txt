set(MEGA_MQ_CB_SRC ${MK_SOURCE_DIR}/examples/mq/cb.cpp)

add_library(mega_mq_cb SHARED ${MEGA_MQ_CB_SRC})

install(TARGETS mega_mq_cb
    LIBRARY DESTINATION ${MK_OUTPUT_DIR}/examples/mq
)

set(MEGA_MQ_SRC ${MK_SOURCE_DIR}/examples/mq/mega_mq_demo.cpp)
set(MEGA_MQ_FLAGS
    -g
    -O0
    --cce-aicore-arch=dav-c220-vec
    -xcce 
    -std=c++17
)

set(MEGA_MQ_INCLUDE_DIR
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include 
    -I${ASCEND_TOOLKIT_HOME}/tools/tikicpulib/lib/include
    -I${MK_INCLUDE_DIR}
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/experiment/msprof
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn/opdev
)

set(MEGA_MQ_LINK_DIR
    -L${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64
    -L${MK_OUTPUT_DIR}/lib
)

set(MEGA_MQ_LINK_LIBRARIES
    -lascendcl -lruntime -lmega -lstdc++ -lnnopbase
)

set(MEGA_MQ_EXE mega_mq_exe)
set(MK_MQ_BUILD_DIR ${MK_BUILD_DIR}/examples/mq)

add_custom_target(build_mega_mq ALL
    COMMAND ${CCEC} ${MEGA_MQ_FLAGS} ${MEGA_MQ_INCLUDE_DIR} ${MEGA_MQ_SRC} 
            ${MEGA_MQ_LINK_DIR} ${MEGA_MQ_LINK_LIBRARIES} -o ${MEGA_MQ_EXE}
    WORKING_DIRECTORY ${MK_MQ_BUILD_DIR}
)

add_dependencies(build_mega_mq build_libmega)

install(PROGRAMS ${MK_MQ_BUILD_DIR}/${MEGA_MQ_EXE}
    DESTINATION ${MK_OUTPUT_DIR}/examples/mq
)

set(ADD_CUSTOM_SRC ${MK_SOURCE_DIR}/examples/mq/mega_mq_op.cpp)
set(ADD_CUSTOM_FLAGS
    -c 
    -O2
    -g 
    -x cce 
    -std=c++17
    --cce-aicore-only
    --cce-aicore-arch=dav-c220-vec
)

set(ADD_CUSTOM_INCLUDE_DIR
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
    -I${ASCEND_TOOLKIT_HOME}/acllib/include
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
)

set(ADD_CUSTOM_OBJ ${MK_MQ_BUILD_DIR}/mega_mq_op.o)
add_custom_target(build_mega_mp_op ALL
    COMMAND ${CCEC} ${ADD_CUSTOM_FLAGS} ${ADD_CUSTOM_INCLUDE_DIR} -o ${ADD_CUSTOM_OBJ} ${ADD_CUSTOM_SRC}
    WORKING_DIRECTORY ${MK_MQ_BUILD_DIR}
)

install(FILES ${ADD_CUSTOM_OBJ}
    DESTINATION ${MK_OUTPUT_DIR}/examples/mq
)

