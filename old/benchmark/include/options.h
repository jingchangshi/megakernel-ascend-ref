#pragma once

struct Options {
    int kernelType;
    std::string inputJsonPath{};

    int Parse(int argc, char **argv)
    {
        enum ArgsIndex {
            KERNEL_TYPE_INDEX = 1,
            INPUT_JSON_PATH_INDEX,
            INDEX_MAX
        };

        if (argc > INDEX_MAX) {
            return -1;
        }

        kernelType = std::atoi(argv[KERNEL_TYPE_INDEX]);
        inputJsonPath = argv[INPUT_JSON_PATH_INDEX];
        return 0;
    }
};