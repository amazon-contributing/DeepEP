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

#include <optional>
#include <string>

#include <deep_ep/common/exception.cuh>

#include "../../utils/format.hpp"
#include "kernel_select.hpp"

namespace deep_ep::elastic {

// Add the mask as the last template argument of an unordered kernel: `name<a, b>` becomes `name<a, b, mask>`.
// An ordered hybrid kernel comes without the unordered arguments and stays as it is. A hybrid buffer on one node
// runs the direct kernels and still has the arguments, so the callers pass only names of the hybrid kernels
template <typename UnorderedArgs>
static std::string append_unordered_debug_checks(const std::string& func_name, const std::optional<UnorderedArgs>& unordered) {
    if (not unordered.has_value())
        return func_name;
    EP_HOST_ASSERT(func_name.rfind("hybrid_unordered_", 0) == 0 and func_name.back() == '>');
    return fmt::format("{}, {}>", func_name.substr(0, func_name.size() - 1), unordered->debug_checks);
}

}  // namespace deep_ep::elastic
