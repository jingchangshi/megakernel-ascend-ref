add_executable(aicpu_scheduler aicpu_scheduler.c)
target_compile_options(aicpu_scheduler PRIVATE
        -O2
        -g
        -pie
        -fPIE
        ${LIBMEGA_EXTRA_FLAGS}
)

install(TARGETS aicpu_scheduler
    DESTINATION ${MK_OUTPUT_DIR}
)

add_executable(sha256sum sha256sum.cpp)
target_compile_options(sha256sum PRIVATE
        -O2
        -std=c++17
        -g
        -pie
        -fPIE
        ${LIBMEGA_EXTRA_FLAGS}
)


install(TARGETS sha256sum
    DESTINATION ${MK_OUTPUT_DIR}
)

