add_executable(aicpu_scheduler aicpu_scheduler.c)

install(TARGETS aicpu_scheduler
    DESTINATION ${MK_OUTPUT_DIR}/tools/fake/
)


add_executable(sha256sum sha256sum.c)

install(TARGETS sha256sum
    DESTINATION ${MK_OUTPUT_DIR}/tools/fake/
)

