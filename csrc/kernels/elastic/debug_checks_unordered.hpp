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
#include <sstream>
#include <string>

#include <deep_ep/common/compiled_unordered.cuh>
#include <deep_ep/common/exception.cuh>

#include "../../utils/format.hpp"
#include "../../utils/system.hpp"
#include "kernel_select.hpp"

namespace deep_ep::elastic {

static int unordered_debug_check_bit(const std::string& name) {
    for (const auto& check: kUnorderedDebugCheckNames)
        if (name == check.name)
            return check.bit;
    EP_HOST_UNREACHABLE(fmt::format("Unknown check in EP_DEBUG_CHECKS: {}", name));
}

// The mask of `EP_DEBUG_CHECKS` for the unordered kernels, read once per process. Unset or `0` is no check, `1` or
// `all` is every check of `compiled_unordered.cuh` that is not by name only, and a comma-separated list is the checks
// it names. An unknown name stops here, before any kernel is compiled. The JIT generators pass the mask to the
// kernels as the template argument `kDebugChecks`
static int get_debug_check_mask() {
    static const int mask = [] {
        const auto value = get_env<std::string>("EP_DEBUG_CHECKS");
        int result = 0;
        if (value.empty() or value == "0")
            return result;
        if (value == "1" or value == "all") {
            for (const auto& check: kUnorderedDebugCheckNames)
                if ((check.bit & kUnorderedDebugChecksByNameOnly) == 0)
                    result |= check.bit;
            return result;
        }
        std::stringstream list(value);
        for (std::string name; std::getline(list, name, ',');)
            result |= unordered_debug_check_bit(name);
        return result;
    }();
    return mask;
}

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
