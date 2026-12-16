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


#include <algorithm>
#include <cstdio>
#include <cstdlib>

#include <nccl.h>
#include <nccl_device.h>

#include <deep_ep/common/compiled.cuh>
#include <deep_ep/common/exception.cuh>
#include <deep_ep/common/gin_resource_alloc_unordered.cuh>

#include "../../jit/no_ref.hpp"
#include "../../utils/system.hpp"

namespace deep_ep::elastic {

// GIN requirements of the unordered hybrid kernels: shared contexts and weak signals only
static gin_alloc::GinResourceConfig configure_unordered_gin(const ncclComm_t& comm, ncclDevCommRequirements_t& reqs,
                                                            const int& num_ranks, const bool& with_gin,
                                                            int& num_allocated_qps) {
#if NCCL_VERSION_CODE < NCCL_VERSION(2, 31, 2)
    EP_HOST_ASSERT(false and "EP_HYBRID_KERNEL=unordered requires NCCL 2.31.2 or later");
#endif

    const int requested = num_allocated_qps == 0 ? gin_alloc::kDefaultGinContextCnt : num_allocated_qps;
    const int team_rail_size = ncclTeamRail(comm).nRanks;
    const int max_ctx = gin_alloc::max_gin_context(team_rail_size);
    EP_HOST_ASSERT(max_ctx >= gin_alloc::kMinGinContextCnt and "too many rail ranks for the unordered GIN layout");
    const int ctx = std::clamp(requested, gin_alloc::kMinGinContextCnt, max_ctx);
    if (ctx != requested)
        printf("[WARN] DeepEP clamped num_allocated_qps from %d to %d: the unordered GIN layout "
               "supports [%d, %d] GIN contexts on a rail of %d ranks\n",
               requested, ctx, gin_alloc::kMinGinContextCnt, max_ctx, team_rail_size);
    num_allocated_qps = ctx;

    gin_alloc::GinResourceConfig gin_config = {};
    gin_config.gin_context_cnt = ctx;
    if (not with_gin)
        return gin_config;

    EP_HOST_ASSERT(num_ranks == ncclTeamLsa(comm).nRanks * team_rail_size);

    const ncclDevCommRequirements_t default_reqs = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
    reqs.ginContextCount = ctx;
    reqs.ginExclusiveContexts = false;
    if (team_rail_size > 1) {
        gin_config = gin_alloc::make_gin_resources(ctx);
        reqs.ginSignalCount = gin_config.gin_indexed_signals_cnt;
    } else {
        reqs.ginSignalCount = default_reqs.ginSignalCount;
    }
    EP_HOST_ASSERT(gin_config.gin_indexed_signals_cnt >= (team_rail_size - 1) and
                   "GIN indexed-signal budget cannot give each peer rail team a dedicated "
                   "signal; reduce num_allocated_qps to raise the per-context signal count");

#if NCCL_VERSION_CODE >= NCCL_VERSION(2, 31, 2)
    reqs.ginVaSignalsRequired = false;
    reqs.ginStrongSignalsRequired = false;
#endif

    if (get_env<int>("EP_BUFFER_DEBUG"))
        printf("GIN layout: gin_context_cnt=%d, gin_indexed_signals_cnt=%d\n",
               gin_config.gin_context_cnt, gin_config.gin_indexed_signals_cnt);
    return gin_config;
}

// GIN device communicator of PP and Engram with `EP_HYBRID_KERNEL=unordered`. Both issue GIN even inside
// one NVLink domain, where the buffer's own `dev_comm` carries none, so it is created on their first use
struct UnorderedGinDevComm {
    // The buffer's `dev_comm` when that carries GIN
    jit::NoRefPtr handle;
    bool allow_hybrid_mode = false;
    // RDMA service level, passed to NCCL as the GIN traffic class
    int sl_idx = 0;
};

// Collective, as `ncclDevCommCreate` is. Does nothing if the communicator already exists
// NOTES: the requirements follow the constructor of `NCCLSymmetricMemoryContext`, keep them in sync. This only
// creates one when the constructor skipped GIN, so `gin_config_unordered` holds only the context count and
// `num_allocated_qps` is already resolved, and both keep the values the constructor produced
template <typename Context>
static void create_unordered_gin_dev_comm(Context& context) {
    auto& gin_dev_comm = context.unordered_gin_dev_comm;
    if (gin_dev_comm.handle.ptr != nullptr)
        return;
    const bool with_gin = get_env("EP_DISABLE_GIN", 0) == 0;

    ncclCommProperties props = NCCL_COMM_PROPERTIES_INITIALIZER;
    NCCL_CHECK(ncclCommQueryProperties(context.comm, &props));
    ncclDevCommRequirements_t reqs = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
    if (with_gin) {
        EP_HOST_ASSERT(
            (gin_dev_comm.allow_hybrid_mode ? props.railedGinType : props.ginType) != NCCL_GIN_TYPE_NONE and
            "NCCL GIN is unavailable. This is usually due to a network configuration issue, "
            "such as `allow_hybrid_mode=0` (disable direct RDMA kernels) in multi-plane network.");

        // PP and Engram are upstream's kernels, so they take upstream's requirements, as in the constructor
        reqs.ginContextCount = context.num_allocated_qps;  // PP and Engram: one GIN context per allocated QP
        reqs.ginExclusiveContexts = true;                  // PP and Engram: exclusive contexts, as upstream
        reqs.ginQueueDepth = kGinQPDepth;                  // PP and Engram: queue depth of each GIN context
        reqs.ginTrafficClass = gin_dev_comm.sl_idx;        // PP and Engram: the buffer's RDMA service level
        // PP and Engram: customized RDMA barrier needs extra signals
        reqs.ginSignalCount = context.num_ranks + 2 * 2;
        // PP and Engram: a hybrid buffer connects the rail peers, a direct buffer every rank
        reqs.ginConnectionType = gin_dev_comm.allow_hybrid_mode ? NCCL_GIN_CONNECTION_RAIL : NCCL_GIN_CONNECTION_FULL;
    }
    if (context.use_unordered_hybrid_kernel)
        context.gin_config_unordered = configure_unordered_gin(context.comm, reqs, context.num_ranks, with_gin,
                                                               context.num_allocated_qps);

#if NCCL_VERSION_CODE >= NCCL_VERSION(2, 31, 0)
    reqs.useRuntimeVersion = true;  // PP and Engram: as the constructor, the loaded NCCL defines the layout
    gin_dev_comm.handle.ptr = malloc(props.devCommRuntimeVersionSize);
#else
    int nccl_runtime_version;
    NCCL_CHECK(ncclGetVersion(&nccl_runtime_version));
    EP_HOST_ASSERT(NCCL_VERSION_CODE == nccl_runtime_version and "Prior to NCCL 2.31, NCCL compile-time and runtime versions must be the same. Please re-compile DeepEP.");
    gin_dev_comm.handle.ptr = malloc(sizeof(ncclDevComm_t));
#endif
    EP_HOST_ASSERT(gin_dev_comm.handle.ptr != nullptr);
    NCCL_CHECK(ncclDevCommCreate(context.comm, &reqs, static_cast<ncclDevComm_t*>(gin_dev_comm.handle.ptr)));
}

template <typename Context>
static void destroy_unordered_gin_dev_comm(Context& context) {
    auto& gin_dev_comm = context.unordered_gin_dev_comm;
    if (gin_dev_comm.handle.ptr == nullptr or gin_dev_comm.handle.ptr == context.dev_comm.ptr)
        return;
    NCCL_CHECK(ncclDevCommDestroy(context.comm, static_cast<ncclDevComm_t*>(gin_dev_comm.handle.ptr)));
    free(gin_dev_comm.handle.ptr);
}

}  // namespace deep_ep::elastic
