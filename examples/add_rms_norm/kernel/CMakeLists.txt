function(build_add_rms_norm target_name install_path)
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

set(ADD_RMS_NORM_OBJ ${MK_ADD_RMS_NORM_BUILD_DIR}/${target_name}.o)
add_custom_target(build_${target_name} ALL
        COMMAND ${CCEC} ${ADD_RMS_NORM_FLAGS} ${ADD_RMS_NORM_INCLUDE_DIR} -o ${ADD_RMS_NORM_OBJ} ${ADD_RMS_NORM_SRC}
        WORKING_DIRECTORY ${MK_ADD_RMS_NORM_BUILD_DIR}
)

install(FILES ${ADD_RMS_NORM_OBJ}
        DESTINATION ${MK_OUTPUT_DIR}/${install_path}
)
ENDFUNCTION()