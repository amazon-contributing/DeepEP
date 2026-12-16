#pragma once

#include <cstdint>

#include "debug_checks_unordered.hpp"

// MIT License
//
// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.


namespace deep_ep::elastic {

// Dispatch arguments used only by the unordered hybrid kernel
struct UnorderedDispatchExtendedArgs {
    // Captured by dispatch and used by combine to correlate the `gin.put` batch granularity to tokens,
    // so combine knows how many tokens each batch carries. Usually every batch carries the same token
    // count, and only the last batch is a bit smaller as it holds the remainder
    int* token_map_at_dispatch;
    // Allocated indexed-signal budget, spread across tokens: e.g. 10 signals and 20 tokens means each
    // batch can carry 2 tokens
    int gin_indexed_signals_cnt;
    // Whether to allocate a double buffer for the TMA loads, so that each forward warp can issue two TMA
    // loads in parallel
    bool double_buffer_forward;
    // Dictates the `token_map_at_dispatch` slot encoding
    bool allow_multiple_reduction;
    // Expanded dispatch, selects the `token_map_at_dispatch` slot numbering
    bool do_expand;
    // The mask of `EP_DEBUG_CHECKS`, the last template argument of the kernel
    int debug_checks;
};

// Whether `num_buffers_per_channel` TMA token buffers per channel fit next to the notify area
inline bool dispatch_tma_pool_fits(const int& num_buffers_per_channel, const int& num_channels_per_sm,
                                   const int& num_token_bytes, const int& num_notify_smem_bytes,
                                   const int& num_smem_bytes) {
    return static_cast<int64_t>(num_buffers_per_channel) * num_channels_per_sm * num_token_bytes +
               num_notify_smem_bytes <= num_smem_bytes;
}

}  // namespace deep_ep::elastic

#include "dispatch_copy_epilogue_unordered.hpp"
