<<<<<<< HEAD
set(RMS_NORM_CB_SRC ${MK_SOURCE_DIR}/examples/rms_norm/cb.cpp)

add_library(rms_norm_cb SHARED ${RMS_NORM_CB_SRC})

install(TARGETS rms_norm_cb
    LIBRARY DESTINATION ${MK_OUTPUT_DIR}/examples/rms_norm
)

set(RMS_NORM_DEMO_SRC ${MK_SOURCE_DIR}/examples/rms_norm/rms_norm_demo.cpp)
set(RMS_NORM_DEMO_FLAGS
    -g
    -O2
    --cce-aicore-arch=dav-c220-vec
    -x cce 
    -std=c++17
)

set(RMS_NORM_DEMO_INCLUDE_DIR
=======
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
>>>>>>> e5f419e (tiling_data version tmp done)
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include 
    -I${ASCEND_TOOLKIT_HOME}/tools/tikicpulib/lib/include
    -I${MK_INCLUDE_DIR}
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/experiment/msprof
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn/opdev
)

<<<<<<< HEAD
set(RMS_NORM_DEMO_LINK_DIR
=======
set(MIX_DEMO_LINK_DIR
>>>>>>> e5f419e (tiling_data version tmp done)
    -L${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64
    -L${MK_OUTPUT_DIR}/lib
    -L/usr/local/Ascend/driver/lib64/common/
)

<<<<<<< HEAD
set(RMS_NORM_DEMO_LINK_LIBRARIES
=======
set(MIX_DEMO_LINK_LIBRARIES
>>>>>>> e5f419e (tiling_data version tmp done)
    -lascendcl -lruntime -lmega -lstdc++ -lnnopbase
    -lplatform -ltiling_api -lregister -lascendalog -lsecurec -lm
)

<<<<<<< HEAD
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
=======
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
>>>>>>> e5f419e (tiling_data version tmp done)
    -c 
    -O2
    -g 
    -x cce 
    -std=c++17
    --cce-aicore-only
<<<<<<< HEAD
    --cce-aicore-arch=dav-c220-vec
)

set(RMS_NORM_INCLUDE_DIR
=======
    --cce-aicore-arch=dav-c220
)

set(MIX_INCLUDE_DIR
>>>>>>> e5f419e (tiling_data version tmp done)
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
    -I${ASCEND_TOOLKIT_HOME}/acllib/include
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
)

<<<<<<< HEAD
set(RMS_NORM_OBJ ${MK_RMS_NORM_BUILD_DIR}/rms_norm_op.o)
add_custom_target(build_rms_norm_op ALL
    COMMAND ${CCEC} ${RMS_NORM_FLAGS} ${RMS_NORM_INCLUDE_DIR} -o ${RMS_NORM_OBJ} ${RMS_NORM_SRC}
    WORKING_DIRECTORY ${MK_RMS_NORM_BUILD_DIR}
)

install(FILES ${RMS_NORM_OBJ}
    DESTINATION ${MK_OUTPUT_DIR}/examples/rms_norm
=======
set(MIX_OBJ ${MK_MIX_BUILD_DIR}/matmul_leaky_op.o)
add_custom_target(build_matmul_leaky_op ALL
    COMMAND ${CCEC} ${MIX_FLAGS} ${MIX_INCLUDE_DIR} -o ${MIX_OBJ} ${MIX_SRC}
    WORKING_DIRECTORY ${MK_DEMO_BUILD_DIR}
)

install(FILES ${MIX_OBJ}
    DESTINATION ${MK_OUTPUT_DIR}/examples/mix_example
>>>>>>> e5f419e (tiling_data version tmp done)
)

