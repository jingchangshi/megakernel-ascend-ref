#pragma once

#include <cstdio>
#include <acl/acl.h>

#define CHECK_ACL(x)                                                                 \
    do {                                                                             \
        aclError __ret = (x);                                                        \
        if (__ret != ACL_ERROR_NONE) {                                               \
            fprintf(stderr, "%s:%d aclError: %d\n", __FILE__, __LINE__, (int)__ret); \
        }                                                                            \
    } while (0)
    