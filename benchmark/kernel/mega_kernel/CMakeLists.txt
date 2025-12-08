
function(add_mega_kernel OP_NAME)
  # 其余参数为源文件列表
  set(op_srcs ${ARGN})

  # 目标输出目录（本算子下的 obj/）
  set(_obj_dir ${CMAKE_CURRENT_BINARY_DIR}/obj)
  file(MAKE_DIRECTORY ${_obj_dir})

  set(MEGA_KERNEL_FLAGS
      -O2
      # -g
      -x cce
      -std=c++17
      --cce-aicore-arch=dav-c220-vec
  )

  set(MEGA_KERNEL_INCLUDE_DIR
      -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include
      -I${ASCEND_TOOLKIT_HOME}/tools/tikicpulib/lib/include
      -I${MK_INCLUDE_DIR}
      -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/experiment/msprof
      -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn/opdev
      -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn
  )

  set(_op_objs)
  foreach(_src ${op_srcs})
    # 为避免同名文件冲突，前缀上相对路径的 hash
    file(RELATIVE_PATH _rel ${CMAKE_CURRENT_SOURCE_DIR} ${_src})
    string(REPLACE "/" "_" _rel_flat ${_rel})
    set(_obj ${_obj_dir}/${_rel_flat}.o)

    add_custom_command(
      OUTPUT ${_obj}
      COMMAND ${CCEC} ${MEGA_KERNEL_FLAGS} -fPIC -c
              ${MEGA_KERNEL_INCLUDE_DIR}
              ${_src} -o ${_obj}
      DEPENDS ${_src}
      VERBATIM
      COMMENT "ccec compiling ${OP_NAME}: ${_rel}"
    )
    list(APPEND _op_objs ${_obj})
  endforeach()

  add_custom_target(${OP_NAME}_mega_objs
    DEPENDS ${_op_objs}
  )

  # 把 .o 文件路径注入父层聚合清单（供 libmegakernel.so 链接）
  set_property(GLOBAL APPEND PROPERTY MEGA_OBJECTS ${_op_objs})
  set_property(GLOBAL APPEND PROPERTY MEGA_OBJECT_TARGETS ${OP_NAME}_mega_objs)

  add_dependencies(${OP_NAME}_mega_objs build_libmega)
endfunction()

file(GLOB _children RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/*)
foreach(_child ${_children})
  if (IS_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/${_child})
    add_subdirectory(${_child})
  endif()
endforeach()

# 汇总 .o 与子目录聚合目标名
get_property(_mega_objs GLOBAL PROPERTY MEGA_OBJECTS)
get_property(_mega_obj_targets  GLOBAL PROPERTY MEGA_OBJECT_TARGETS)

set(KERNEL_BUILD_DIR ${MK_BUILD_DIR}/benchmark)

set(LIB_FLAGS
    --shared
)

set(MEGA_KERNEL_LINK_DIR
    -L${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64
    -L${MK_OUTPUT_DIR}/lib
)

set(MEGA_KERNEL_LINK_LIBRARIES
    -lascendcl -lruntime -lmega -lstdc++ -lnnopbase
)

set(_mega_so ${KERNEL_BUILD_DIR}/libmegakernel.so)
add_custom_command(
  OUTPUT  ${_mega_so}
  COMMAND ${CCEC} ${LIB_FLAGS}
          ${MEGA_KERNEL_LINK_DIR}
          ${_mega_objs}                 # 先放对象文件
          ${MEGA_KERNEL_LINK_LIBRARIES} # 再放 -l*
          -o libmegakernel.so
  WORKING_DIRECTORY ${KERNEL_BUILD_DIR}
  DEPENDS ${_mega_objs}
  VERBATIM
  COMMENT "Linking with ccec: libmegakernel.so"
)

add_custom_target(build_megakernel ALL
  DEPENDS ${_mega_so}
)

# 显式依赖每个算子子目录的聚合目标和libmega.so的target
if (_mega_obj_targets)
  add_dependencies(build_megakernel ${_mega_obj_targets})
endif()
add_dependencies(build_megakernel build_libmega)

install(PROGRAMS ${_mega_so}
  DESTINATION ${MK_OUTPUT_DIR}/benchmark/
)