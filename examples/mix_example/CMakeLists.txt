set(MIX_CB_SRC ${MK_SOURCE_DIR}/examples/mix_example/cb.cpp)

add_library(mix_cb SHARED ${MIX_CB_SRC})

install(TARGETS mix_cb
    LIBRARY DESTINATION ${MK_OUTPUT_DIR}/examples/mix_example
)

set(MIX_DEMO_SRC ${MK_SOURCE_DIR}/examples/mix_example/mix_demo.cpp)
set(MIX_DEMO_FLAGS
    -g
    -O0
    --cce-aicore-arch=dav-c220
    -x cce
    -std=c++17
)

set(MIX_DEMO_INCLUDE_DIR
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include 
    -I${ASCEND_TOOLKIT_HOME}/tools/tikicpulib/lib/include
    -I${MK_INCLUDE_DIR}
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/experiment/msprof
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn/opdev
)

set(MIX_DEMO_LINK_DIR
    -L${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64
    -L${MK_OUTPUT_DIR}/lib
    -L/usr/local/Ascend/driver/lib64/common/
)

set(MIX_DEMO_LINK_LIBRARIES
    -lascendcl -lruntime -lmega -lstdc++ -lnnopbase
    -lplatform -ltiling_api -lregister -lascendalog -lsecurec -lm
)

set(MIX_DEMO_EXE mix_demo_exe)
set(MK_MIX_BUILD_DIR ${MK_BUILD_DIR}/examples/mix_example)

add_custom_target(build_mix_demo ALL
    COMMAND ${CCEC} ${MIX_DEMO_FLAGS} ${MIX_DEMO_INCLUDE_DIR} ${MIX_DEMO_SRC} 
            ${MIX_DEMO_LINK_DIR} ${MIX_DEMO_LINK_LIBRARIES} -o ${MIX_DEMO_EXE}
    WORKING_DIRECTORY ${MK_MIX_BUILD_DIR}
)

add_dependencies(build_mix_demo build_libmega)

install(PROGRAMS ${MK_MIX_BUILD_DIR}/${MIX_DEMO_EXE}
    DESTINATION ${MK_OUTPUT_DIR}/examples/mix_example
)

set(MIX_SRC ${MK_SOURCE_DIR}/examples/mix_example/matmul_leaky_kernel.cpp)
set(MIX_FLAGS
    -c 
    -O2
    -g 
    -x cce 
    -std=c++17
    --cce-aicore-only
    --cce-aicore-arch=dav-c220
)

set(MIX_INCLUDE_DIR
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
    -I${ASCEND_TOOLKIT_HOME}/acllib/include
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
)

set(MIX_OBJ ${MK_MIX_BUILD_DIR}/matmul_leaky_op.o)
add_custom_target(build_matmul_leaky_op ALL
    COMMAND ${CCEC} ${MIX_FLAGS} ${MIX_INCLUDE_DIR} -o ${MIX_OBJ} ${MIX_SRC}
    WORKING_DIRECTORY ${MK_DEMO_BUILD_DIR}
)

install(FILES ${MIX_OBJ}
    DESTINATION ${MK_OUTPUT_DIR}/examples/mix_example
)

