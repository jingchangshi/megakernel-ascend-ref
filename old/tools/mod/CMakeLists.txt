# add_custom_target(build_mod ALL
#     COMMAND make -C ${MK_SOURCE_DIR}/tools/mod
#     WORKING_DIRECTORY ${MK_SOURCE_DIR}
# )

# set(AIC_PT_KO ${MK_SOURCE_DIR}/tools/mod/aic_pt.ko)
# install(FILES ${AIC_PT_KO}
#     DESTINATION ${MK_OUTPUT_DIR}/tools/mod/
# )

# install pre-built aic_pt_sig.ko
set(AIC_PT_SIG_KO_A2 ${MK_SOURCE_DIR}/tools/mod/aic_pt_sig_a2.ko)
install(FILES ${AIC_PT_SIG_KO_A2}
    DESTINATION ${MK_OUTPUT_DIR}/tools/mod/
)

set(AIC_PT_SIG_KO_A3 ${MK_SOURCE_DIR}/tools/mod/aic_pt_sig_a3.ko)
install(FILES ${AIC_PT_SIG_KO_A3}
        DESTINATION ${MK_OUTPUT_DIR}/tools/mod/
)

set(AIC_PT_SIG_KO_25_6 ${MK_SOURCE_DIR}/tools/mod/aic_pt_sig_25_6.ko)
install(FILES ${AIC_PT_SIG_KO_25_6}
        DESTINATION ${MK_OUTPUT_DIR}/tools/mod/
)