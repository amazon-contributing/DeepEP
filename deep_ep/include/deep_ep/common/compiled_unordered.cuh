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

#include <deep_ep/common/compiled.cuh>

#ifndef EP_DEBUG_CHECKS
#define EP_DEBUG_CHECKS 0
#endif

namespace deep_ep {

// Debug checks compiled into the unordered kernels. The host maps the names set in `EP_DEBUG_CHECKS` to these bits
// (`get_debug_check_mask` in `csrc/kernels/elastic/debug_checks_unordered.hpp`) and passes the mask to the JIT.
// The default build has none.
constexpr int kDebugChecks = EP_DEBUG_CHECKS;
constexpr int kDebugCheckGinQueue = 1 << 0;
constexpr bool kReportGinQueue = (kDebugChecks & kDebugCheckGinQueue) != 0;
constexpr int kDebugCheckTokens = 1 << 1;   // Scan each token in the dispatch and combine epilogues
constexpr int kDebugCheckTokenSync = 1 << 2;   // Check the GIN signals at the entry of the unordered kernels
constexpr int kDebugCheckSyncDelay = 1 << 4;
constexpr int kDebugCheckSyncDelayWaits = 1 << 5;
// `1` and `all` leave these checks off, as they change the timing of the kernels
constexpr int kUnorderedDebugChecksByNameOnly = kDebugCheckSyncDelay | kDebugCheckSyncDelayWaits;
constexpr int kDebugCheckAbortFlag = 1 << 6;   // Read the communicator abort flag in the waits of the unordered kernels
constexpr bool kCheckAbortFlag = (kDebugChecks & kDebugCheckAbortFlag) != 0;

struct DebugCheckName {
    const char* name;
    int bit;
};
constexpr DebugCheckName kUnorderedDebugCheckNames[] = {{"queue", kDebugCheckGinQueue},
                                                       {"token_integrity", kDebugCheckTokens},
                                                       {"token_sync", kDebugCheckTokenSync},
                                                       {"sync_delay", kDebugCheckSyncDelay},
                                                       {"sync_delay_waits", kDebugCheckSyncDelayWaits},
                                                       {"abort_flag", kDebugCheckAbortFlag}};

} // namespace deep_ep
