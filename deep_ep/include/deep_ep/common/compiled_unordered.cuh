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

// Debug checks of the unordered kernels, one bit each in the mask of `EP_DEBUG_CHECKS`. The host maps the names
// to these bits (`get_debug_check_mask` in `csrc/kernels/elastic/debug_checks_unordered.hpp`). The default build
// has none
constexpr int kDebugCheckQueue = 1 << 0;   // Report the GIN queue of a context whose flush times out
constexpr int kDebugCheckTokens = 1 << 1;   // Scan each token in the dispatch and combine epilogues
constexpr int kDebugCheckTokenSync = 1 << 2;   // Check the GIN signals at the entry of the unordered kernels
// The GIN wrappers have no template argument for the mask, so the queue report reads the macro
constexpr bool kUnorderedReportGinQueue = (EP_DEBUG_CHECKS & kDebugCheckQueue) != 0;

struct UnorderedDebugCheckName {
    const char* name;
    int bit;
};
constexpr UnorderedDebugCheckName kUnorderedDebugCheckNames[] = {{"queue", kDebugCheckQueue},
                                                                {"token_integrity", kDebugCheckTokens},
                                                                {"token_sync", kDebugCheckTokenSync}};

} // namespace deep_ep
