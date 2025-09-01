set(DEMO_CB_SRC ${MK_SOURCE_DIR}/examples/demo/cb.cpp)

add_library(demo_cb SHARED ${DEMO_CB_SRC})

install(TARGETS demo_cb
    LIBRARY DESTINATION ${MK_OUTPUT_DIR}/examples/demo
)

set(MEGA_DEMO_SRC ${MK_SOURCE_DIR}/examples/demo/mega_demo.cpp)
set(MEGA_DEMO_FLAGS
    -g
    -O0
    --cce-aicore-arch=dav-c220-vec
    -xcce 
    -std=c++17
)

set(MEGA_DEMO_INCLUDE_DIR
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include 
    -I${ASCEND_TOOLKIT_HOME}/tools/tikicpulib/lib/include
    -I${MK_INCLUDE_DIR}
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/experiment/msprof
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn/opdev
)

set(MEGA_DEMO_LINK_DIR
    -L${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64
    -L${MK_OUTPUT_DIR}/lib
)

set(MEGA_DEMO_LINK_LIBRARIES
    -lascendcl -lruntime -lmega -lstdc++ -lnnopbase
)

set(MEGA_DEMO_EXE mega_demo_exe)
set(MK_DEMO_BUILD_DIR ${MK_BUILD_DIR}/examples/demo)

add_custom_target(build_mega_demo ALL
    COMMAND ${CCEC} ${MEGA_DEMO_FLAGS} ${MEGA_DEMO_INCLUDE_DIR} ${MEGA_DEMO_SRC} 
            ${MEGA_DEMO_LINK_DIR} ${MEGA_DEMO_LINK_LIBRARIES} -o ${MEGA_DEMO_EXE}
    WORKING_DIRECTORY ${MK_DEMO_BUILD_DIR}
)

add_dependencies(build_mega_demo build_libmega)

install(PROGRAMS ${MK_DEMO_BUILD_DIR}/${MEGA_DEMO_EXE}
    DESTINATION ${MK_OUTPUT_DIR}/examples/demo
)

set(ADD_CUSTOM_SRC ${MK_SOURCE_DIR}/examples/demo/add_custom_op.cpp)
set(ADD_CUSTOM_FLAGS
    -c 
    -O0 
    -g 
    -x cce 
    -std=c++17
    --cce-aicore-only
    --cce-aicore-arch=dav-c220-cube
)

set(ADD_CUSTOM_INCLUDE_DIR
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
    -I${ASCEND_TOOLKIT_HOME}/acllib/include
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
)

set(ADD_CUSTOM_OBJ ${MK_DEMO_BUILD_DIR}/add_custom_op.o)
add_custom_target(build_add_custom_op ALL
    COMMAND ${CCEC} ${ADD_CUSTOM_FLAGS} ${ADD_CUSTOM_INCLUDE_DIR} -o ${ADD_CUSTOM_OBJ} ${ADD_CUSTOM_SRC}
    WORKING_DIRECTORY ${MK_DEMO_BUILD_DIR}
)

install(FILES ${ADD_CUSTOM_OBJ}
    DESTINATION ${MK_OUTPUT_DIR}/examples/demo
)

