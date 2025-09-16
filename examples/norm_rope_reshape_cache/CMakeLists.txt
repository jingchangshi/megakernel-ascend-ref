set(NORM_ROPE_CB_SRC ${MK_SOURCE_DIR}/examples/norm_rope_reshape_cache/cb.cpp)

add_library(norm_rope_cb SHARED ${NORM_ROPE_CB_SRC})

install(TARGETS norm_rope_cb
    LIBRARY DESTINATION ${MK_OUTPUT_DIR}/examples/norm_rope_reshape_cache
)

set(NORM_ROPE_DEMO_SRC 
    ${MK_SOURCE_DIR}/examples/norm_rope_reshape_cache/mega_norm_rope_reshape_cache_demo.cpp
    ${MK_SOURCE_DIR}/examples/norm_rope_reshape_cache/tiling/*
)
set(NORM_ROPE_DEMO_FLAGS
    -g
    -O2
    --cce-aicore-arch=dav-c220-vec
    -x cce
    -std=c++17
)

set(NORM_ROPE_DEMO_INCLUDE_DIR
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include 
    -I${ASCEND_TOOLKIT_HOME}/tools/tikicpulib/lib/include
    -I${MK_INCLUDE_DIR}
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/experiment/msprof
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn/opdev
)

set(NORM_ROPE_DEMO_LINK_DIR
    -L${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64
    -L${MK_OUTPUT_DIR}/lib
    -L/usr/local/Ascend/driver/lib64/common/
)

set(NORM_ROPE_DEMO_LINK_LIBRARIES
    -lascendcl -lruntime -lmega -lstdc++ -lnnopbase
    -lplatform -ltiling_api -lregister -lascendalog -lsecurec -lm
)

set(NORM_ROPE_DEMO_EXE norm_rope_demo_exe)
set(MK_NORM_ROPE_BUILD_DIR ${MK_BUILD_DIR}/examples/norm_rope_reshape_cache)

add_custom_target(build_norm_rope_demo ALL
    COMMAND ${CCEC} ${NORM_ROPE_DEMO_FLAGS} ${NORM_ROPE_DEMO_INCLUDE_DIR} ${NORM_ROPE_DEMO_SRC} 
            ${NORM_ROPE_DEMO_LINK_DIR} ${NORM_ROPE_DEMO_LINK_LIBRARIES} -o ${NORM_ROPE_DEMO_EXE}
    WORKING_DIRECTORY ${MK_NORM_ROPE_BUILD_DIR}
)

add_dependencies(build_norm_rope_demo build_libmega)

install(PROGRAMS ${MK_NORM_ROPE_BUILD_DIR}/${NORM_ROPE_DEMO_EXE}
    DESTINATION ${MK_OUTPUT_DIR}/examples/norm_rope_reshape_cache
)

set(NORM_ROPE_SRC ${MK_SOURCE_DIR}/examples/norm_rope_reshape_cache/mega_norm_rope_reshape_cache_kernel.cpp)
set(NORM_ROPE_FLAGS
    -c 
    -O2
    -g 
    -x cce 
    -std=c++17
    --cce-aicore-only
    --cce-aicore-arch=dav-c220-vec
)

set(NORM_ROPE_INCLUDE_DIR
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
    -I${ASCEND_TOOLKIT_HOME}/acllib/include
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
)

set(NORM_ROPE_OBJ ${MK_NORM_ROPE_BUILD_DIR}/norm_rope_reshape_cache.o)
add_custom_target(build_norm_rope ALL
    COMMAND ${CCEC} ${NORM_ROPE_FLAGS} ${NORM_ROPE_INCLUDE_DIR} -o ${NORM_ROPE_OBJ} ${NORM_ROPE_SRC}
    WORKING_DIRECTORY ${MK_DEMO_BUILD_DIR}
)

install(FILES ${NORM_ROPE_OBJ}
    DESTINATION ${MK_OUTPUT_DIR}/examples/norm_rope_reshape_cache
)

