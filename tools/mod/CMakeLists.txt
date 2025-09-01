add_custom_target(build_mod ALL
    COMMAND make -C ${MK_SOURCE_DIR}/tools/mod
    WORKING_DIRECTORY ${MK_SOURCE_DIR}
)
