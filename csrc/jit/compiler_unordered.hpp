#pragma once

// MIT License
//
// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

#include <nccl.h>
#include <string>
#include <utility>

#include <deep_ep/common/exception.cuh>

#include "../kernels/elastic/kernel_select.hpp"
#include "../utils/format.hpp"

namespace deep_ep::jit {

// The NCCL the kernels run on, from the loaded library (`check_nccl_so` ties the JIT headers under
// `nccl_root` to it). Device code gates paths that need a newer NCCL on this value, e.g. the
// thread-exclusive GIN handle of the combine proxy (`comm::unordered::kNcclHasThreadPut`). Part of
// the flags, so the JIT cache keeps one cubin per NCCL version.
static std::string unordered_nccl_version_flag() {
    int nccl_runtime_version = 0;
    NCCL_CHECK(ncclGetVersion(&nccl_runtime_version));
    return fmt::format(" -DEP_NCCL_RUNTIME_VERSION={}", nccl_runtime_version);
}

// Different configurations have different compute power, so combine's
// batching is adjusted accordingly: sweeps found 12 on SM90 (flat from 6 up),
// 6 on SM100 (the only interior optimum) and 12 on SM103.
static std::string unordered_combine_batch_size_flag(const std::pair<int, int>& arch_pair) {
    const auto [arch_major, arch_minor] = arch_pair;
    int combine_batch_size = 12;
    if (arch_major == 10 and arch_minor == 0)
        combine_batch_size = 6;
    return fmt::format(" -DEP_COMBINE_BATCH_SIZE={}", combine_batch_size);
}

}  // namespace deep_ep::jit
