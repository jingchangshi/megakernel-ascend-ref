function(add_standard_kernel OP_NAME OP_TYPE)
  # 其余参数为源文件列表
  set(op_srcs ${ARGN})

  # 归一化 OP_TYPE 并选择架构
  string(TOLOWER "${OP_TYPE}" _op_type_lc)
  if(_op_type_lc STREQUAL "cube")
    set(_AICORE_ARCH "--cce-aicore-arch=dav-c220-cube")
  elseif(_op_type_lc STREQUAL "vec")
    set(_AICORE_ARCH "--cce-aicore-arch=dav-c220-vec")
  elseif(_op_type_lc STREQUAL "mix")
    set(_AICORE_ARCH "--cce-aicore-arch=dav-c220")
  else()
    message(FATAL_ERROR "add_standard_kernel(${OP_NAME}): invalid OP_TYPE='${OP_TYPE}'. Expected one of: cube|vec|mix")
  endif()

  set(KERNEL_BUILD_DIR ${MK_BUILD_DIR}/benchmark)

  set(CATLASS_MK_SRC_DIR ${3RDPARTY_SRD_DIR}/test/tileops)

  set(STANDARD_KERNEL_FLAGS
      -O2
      # -g
      -x cce
      -std=c++17
      ${_AICORE_ARCH}
  )

  set(LIB_FLAGS
      --shared -fPIC
  )

  set(STANDARD_KERNEL_INCLUDE_DIR
      -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn/opdev
      -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
      -I${ASCEND_TOOLKIT_HOME}/acllib/include
      -I${ASCEND_TOOLKIT_HOME}/
      -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
      -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
      -I${CATLASS_MK_SRC_DIR}/3rdparty/catlass/include
      -I${CATLASS_MK_SRC_DIR}/tileops/basic_matmul_tile
      -I${MK_INCLUDE_DIR}
  )

  set(STANDARD_KERNEL_LINK_DIR
      -L${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64
      -L${MK_OUTPUT_DIR}/lib
  )

  set(STANDARD_KERNEL_LINK_LIBRARIES
      -lascendcl -lruntime -lstdc++ -lnnopbase
  )

  add_custom_target(build_standardkernel${OP_NAME}
      COMMAND ${CCEC} ${STANDARD_KERNEL_FLAGS} ${LIB_FLAGS}
              ${STANDARD_KERNEL_INCLUDE_DIR} ${STANDARD_KERNEL_LINK_DIR}
              ${STANDARD_KERNEL_LINK_LIBRARIES} ${op_srcs} -o libstandardkernel${OP_NAME}.so
      WORKING_DIRECTORY ${KERNEL_BUILD_DIR}
      DEPENDS ${op_srcs}
      COMMENT "Compiling shared library: libstandardkernel${OP_NAME}.so"
  )

  # 汇总到全局属性，供顶层汇总/依赖
  set_property(GLOBAL APPEND PROPERTY STANDARDKERNEL_BUILD_TARGETS build_standardkernel${OP_NAME})
  set_property(GLOBAL APPEND PROPERTY STANDARDKERNEL_LIB_TARGETS   standardkernel${OP_NAME})

  install(PROGRAMS ${KERNEL_BUILD_DIR}/libstandardkernel${OP_NAME}.so
      DESTINATION ${MK_OUTPUT_DIR}/benchmark/
  )
endfunction()

function(add_standard_kernel_host KERNEL_NAME KERNEL_SRC)
  set(KERNEL_BUILD_DIR ${MK_BUILD_DIR}/benchmark)

  set(STANDARD_KERNEL_FLAGS
          -O2
          # -g
          -std=c++17
  )

  set(LIB_FLAGS
          --shared -fPIC
  )

  set(STANDARD_KERNEL_INCLUDE_DIR
          -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include
          -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/experiment/msprof
          -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/experiment/mmpa
          -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn/opdev
          -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn
          -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
          -I${ASCEND_TOOLKIT_HOME}/acllib/include
          -I${ASCEND_TOOLKIT_HOME}/
          -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
          -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
          -I${MK_INCLUDE_DIR}
  )

  set(STANDARD_KERNEL_LINK_DIR
          -L${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64
  )

  set(STANDARD_KERNEL_LINK_LIBRARIES
          -lascendcl -lruntime -lstdc++ -lnnopbase
  )

  add_custom_target(build_standardkernel${KERNEL_NAME}
          COMMAND ${CCEC} ${STANDARD_KERNEL_FLAGS} ${LIB_FLAGS}
                  ${STANDARD_KERNEL_INCLUDE_DIR} ${STANDARD_KERNEL_LINK_DIR}
                  ${STANDARD_KERNEL_LINK_LIBRARIES} ${KERNEL_SRC} -o libstandardkernel${KERNEL_NAME}.so
          WORKING_DIRECTORY ${KERNEL_BUILD_DIR}
          DEPENDS ${op_srcs}
          COMMENT "Compiling shared library: libstandardkernel${KERNEL_NAME}.so"
  )

  # 汇总到全局属性，供顶层汇总/依赖
  set_property(GLOBAL APPEND PROPERTY STANDARDKERNEL_BUILD_TARGETS build_standardkernel${KERNEL_NAME})
  set_property(GLOBAL APPEND PROPERTY STANDARDKERNEL_LIB_TARGETS   -lstandardkernel${KERNEL_NAME})

  install(PROGRAMS ${KERNEL_BUILD_DIR}/libstandardkernel${KERNEL_NAME}.so
          DESTINATION ${MK_OUTPUT_DIR}/benchmark/
  )

endfunction()

function(add_standard_op KERNEL_NAME OP_NAME OP_TYPE OP_SRC)
    
    # 归一化 OP_TYPE 并选择架构
    string(TOLOWER "${OP_TYPE}" _op_type_lc)
    if(_op_type_lc STREQUAL "cube")
      set(_AICORE_ARCH "--cce-aicore-arch=dav-c220-cube")
    elseif(_op_type_lc STREQUAL "vec")
      set(_AICORE_ARCH "--cce-aicore-arch=dav-c220-vec")
    elseif(_op_type_lc STREQUAL "mix")
      set(_AICORE_ARCH "--cce-aicore-arch=dav-c220")
    else()
      message(FATAL_ERROR "add_standard_kernel(${OP_NAME}): invalid OP_TYPE='${OP_TYPE}'. Expected one of: cube|vec|mix")
    endif()

    set(OP_BUILD_DIR ${MK_BUILD_DIR}/benchmark/standard_op_obj/${KERNEL_NAME})
    file(MAKE_DIRECTORY ${OP_BUILD_DIR})

    set(OP_FLAGS
        -c
        -O2
        # -g
        -x cce
        -std=c++17
        --cce-aicore-only
        ${_AICORE_ARCH}
    )

    set(CATLASS_MK_SRC_DIR ${3RDPARTY_SRD_DIR}/test/tileops)
    set(OP_INCLUDE_DIR
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn/opdev
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
        -I${ASCEND_TOOLKIT_HOME}/acllib/include
        -I${ASCEND_TOOLKIT_HOME}/
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
        -I${CATLASS_MK_SRC_DIR}/3rdparty/catlass/include
        -I${CATLASS_MK_SRC_DIR}/tileops/basic_matmul_tile
        -I${MK_INCLUDE_DIR}
    )

    set(OP_OBJ ${OP_BUILD_DIR}/${OP_NAME}.o)

    add_custom_target(build_${KERNEL_NAME}_${OP_NAME}_op ALL
        COMMAND ${CCEC} ${OP_FLAGS} ${OP_INCLUDE_DIR}
                -o ${OP_OBJ} ${OP_SRC}
        WORKING_DIRECTORY ${OP_BUILD_DIR}
    )

    install(PROGRAMS ${OP_BUILD_DIR}/${OP_NAME}.o
      DESTINATION ${MK_OUTPUT_DIR}/benchmark/standard_op_obj/${KERNEL_NAME}
    )
endfunction()

file(GLOB _children RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/*)
foreach(_child ${_children})
  if (IS_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/${_child})
    add_subdirectory(${_child})
  endif()
endforeach()