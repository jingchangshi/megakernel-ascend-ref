add_custom_target(build_mod ALL
    COMMAND make -C ${MK_SOURCE_DIR}/tools/mod
    WORKING_DIRECTORY ${MK_SOURCE_DIR}
)

set(AIC_PT_KO ${MK_SOURCE_DIR}/tools/mod/aic_pt.ko)
install(FILES ${AIC_PT_KO}
    DESTINATION ${MK_OUTPUT_DIR}/tools/mod/
)

# install pre-built aic_pt_sig.ko
set(AIC_PT_SIG_KO ${MK_SOURCE_DIR}/tools/mod/aic_pt_sig.ko)
install(FILES ${AIC_PT_SIG_KO}
    DESTINATION ${MK_OUTPUT_DIR}/tools/mod/
)
