add_custom_target(build_mod ALL
    COMMAND make -C ${MK_SOURCE_DIR}/mod
    WORKING_DIRECTORY ${MK_SOURCE_DIR}
)
