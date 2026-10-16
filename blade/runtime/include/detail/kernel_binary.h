/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 */

#pragma once

// Canonical interface to symbols emitted by ld -r -b binary for embedded kernels.
// These addresses are defined by the linked binary objects, not by C++ storage.
extern char _binary_kernel_o_start[];
extern char _binary_kernel_o_end[];
extern char _binary_static_kernel_o_start[];
extern char _binary_static_kernel_o_end[];
