# MIT License
#
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

# Test the `sync_delay` and `sync_delay_waits` checks of `EP_DEBUG_CHECKS`, one check in each run
# (`--check sync_delay`, the default, or `--check sync_delay_waits`). The test compiles the kernels
# with the check and runs dispatch and combine many times. In each iteration, each received token
# must be equal to its source token, and each combined token must be equal to the sum of its
# copies. After the loop, each rank must have printed an engaged line from each delay point of the
# check.
# An iteration launches dispatch, combine, dispatch and combine with no host read between them,
# so that a kernel starts while the kernel before it can still have writes on the network. With
# `sync_delay`, the default shape, the buffer that prefers overlap with compute and the default
# iteration count, a dispatch that did not flush the writes of the combine before it gave a wrong
# result in this test. That control ran at two nodes on three platforms. On one the result was
# wrong only with the check, on one it was wrong without a check as well, and on one the test
# passed. Where the check was needed, most runs of that control passed with the points of both
# checks in one build, so each check has its own name and its own run. A run with
# `sync_delay_waits` alone passed there as well.
# A rank waits at a point with a chance of one in eight, and the draw changes with each timer
# window of about 1 ms. The loop sleeps for more than one window after each iteration, so each
# iteration draws again. A rank then misses a point that it reaches in each iteration in all
# `--num-iters` iterations with a chance of (7/8)^num_iters, which is below 1e-59 for the default
# of 1024.
# The engaged lines come from device printf, so the test captures file descriptor 1.
# The delay points are in the unordered hybrid kernels, so the test needs at least two nodes.

import argparse
import os
import re
import time
import torch
import torch.distributed as dist

import deep_ep
from deep_ep.utils.envs import init_dist, dist_print
from device_printf import capture_device_printf

# `kNumMaxSyncDelayNs` and `kSyncDelaySeedShift` in `deep_ep/include/deep_ep/common/diag_gin_unordered.cuh`
_MAX_DELAY_NS = 1 << 20
_DELAY_WINDOW_SECONDS = 2**20 / 1e9

# A call scales its tokens by one of these powers of two, so that a slot that still holds the
# token of an earlier call differs from the reference
_NUM_SCALES = 8

_ENGAGED = re.compile(r'DeepEP sync delay engaged: ([a-z ]+), first delay: (\d+) ns')
# `kNames` in `deep_ep/include/deep_ep/common/diag_gin_unordered.cuh`, by the check that compiles the point
_POINTS = {
    'sync_delay': ('dispatch entry', 'dispatch after entry barrier', 'dispatch exit', 'combine entry', 'combine after entry barrier'),
    'sync_delay_waits': ('dispatch notify gpu', 'dispatch notify scaleout', 'dispatch notify scaleup', 'dispatch forward', 'dispatch drain',
                         'combine ring', 'combine scaleup', 'combine scaleout'),
}


def expect(condition: bool, message: str):
    if not condition:
        raise AssertionError(f'rank {dist.get_rank()}: {message}')


# noinspection PyShadowingNames
def test_sync_delay(buffer: deep_ep.ElasticBuffer, args: argparse.Namespace):
    rank, num_ranks = dist.get_rank(), dist.get_world_size()
    num_tokens, hidden, num_experts = args.num_tokens, args.hidden, args.num_experts
    num_local_experts = num_experts // num_ranks

    num_scaleout_ranks, _ = buffer.get_logical_domain_size()
    hybrid_kernel = os.environ.get('EP_HYBRID_KERNEL') or 'unordered'
    expect(num_scaleout_ranks > 1 and hybrid_kernel == 'unordered',
           'the delay points are in the unordered hybrid kernels, so the test needs at least two nodes and `EP_HYBRID_KERNEL=unordered`')

    # The tokens of all ranks, from the same seed on each rank. The values are small integers, so
    # that the sum of the copies of a token is exact in BF16 in any order, also at each scale
    gen = torch.Generator(device='cpu')
    gen.manual_seed(0)
    all_x = torch.randint(-16, 16, (num_ranks * num_tokens, hidden), dtype=torch.int8, generator=gen, device='cpu')
    all_x = all_x.to('cuda', torch.bfloat16)
    x = all_x[rank * num_tokens:(rank + 1) * num_tokens]

    scores = torch.randn((num_tokens, num_experts), dtype=torch.float, device='cuda').abs()
    topk_weights, topk_idx = torch.topk(scores, args.num_topk, dim=-1, largest=True, sorted=False)
    topk_idx = topk_idx.to(deep_ep.topk_idx_t)

    # Combine gets what dispatch gave, so a combined token is its source token times the number
    # of ranks that received it
    dst_ranks = (topk_idx // num_local_experts).long()
    num_copies = torch.zeros((num_tokens, num_ranks)).scatter_(1, dst_ranks, 1.0).sum(dim=-1, keepdim=True)
    ref_combined_x = x * num_copies

    # The inputs of all calls exist before the first launch, as a launch does not wait for its kernel
    scaled_x = [x * 2**k for k in range(_NUM_SCALES)]

    def dispatch_and_combine(k: int):
        recv_x, _, recv_topk_weights, handle, _ = buffer.dispatch(x=scaled_x[k],
                                                                  topk_idx=topk_idx,
                                                                  topk_weights=topk_weights,
                                                                  num_max_tokens_per_rank=num_tokens,
                                                                  num_experts=num_experts,
                                                                  num_sms=args.num_sms,
                                                                  do_cpu_sync=False)
        combined_x = buffer.combine(x=recv_x, handle=handle, topk_weights=recv_topk_weights)[0]
        return 2**k, recv_x, handle, combined_x

    dist_print(f' > Dispatch and combine with `{args.check}`', once_in_node=True)
    lines = []
    with capture_device_printf(lines, _ENGAGED):
        for i in range(args.num_iters):
            calls = [dispatch_and_combine((2 * i + j) % _NUM_SCALES) for j in range(2)]
            for scale, recv_x, handle, combined_x in calls:
                num_recv_tokens = handle.psum_num_recv_tokens_per_scaleup_rank[-1].item()
                src = handle.recv_src_metadata[:num_recv_tokens, 0].long()
                expect(torch.equal(recv_x[:num_recv_tokens], all_x[src] * scale),
                       f'iteration {i}: a received token differs from its source token')
                expect(torch.equal(combined_x, ref_combined_x * scale),
                       f'iteration {i}: a combined token differs from the sum of its copies')
            # Start the next iteration in a new timer window, so that it draws again
            time.sleep(_DELAY_WINDOW_SECONDS * 1.1)

    points = _POINTS[args.check]
    engaged = [_ENGAGED.search(line).groups() for line in lines]
    missing = [point for point in points if point not in dict(engaged)]
    expect(not missing, f'no engaged line from: {missing}, got: {lines}')
    expect(all(point in points and 0 < int(num_ns) < _MAX_DELAY_NS for point, num_ns in engaged), f'unexpected engaged line: {lines}')
    dist.barrier()
    dist_print(' > Sync delay checks passed', once_in_node=True)


# noinspection PyShadowingNames
@torch.inference_mode()
def test_loop(local_rank: int, num_local_ranks: int, args: argparse.Namespace):
    # The flags must be set before the first kernel compiles. Only the unordered kernels have the delay points
    os.environ['EP_DEBUG_CHECKS'] = args.check
    os.environ['EP_HYBRID_KERNEL'] = os.environ.get('EP_HYBRID_KERNEL') or 'unordered'
    rank_idx, num_ranks, group = init_dist(local_rank, num_local_ranks)
    buffer = deep_ep.ElasticBuffer(group,
                                   num_max_tokens_per_rank=args.num_tokens,
                                   hidden=args.hidden,
                                   num_topk=args.num_topk,
                                   prefer_overlap_with_compute=True,
                                   sl_idx=0,
                                   explicitly_destroy=True)
    test_sync_delay(buffer, args)
    buffer.destroy()
    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Test the sync_delay and sync_delay_waits checks of EP_DEBUG_CHECKS')
    parser.add_argument('--check', choices=tuple(_POINTS), default='sync_delay', help='The check to compile and test')
    parser.add_argument('--num-processes', type=int, default=8, help='Number of processes to spawn (default: 8)')
    parser.add_argument('--num-tokens', type=int, default=8192, help='Number of tokens')
    parser.add_argument('--hidden', type=int, default=7168, help='Hidden dimension size')
    parser.add_argument('--num-topk', type=int, default=8, help='Number of top-k experts')
    parser.add_argument('--num-experts', type=int, default=256, help='Number of experts')
    parser.add_argument('--num-sms',
                        type=int,
                        default=12,
                        help='Number of SMs to use (0 means auto, which probes the NIC set by `EP_NIC_NAME`)')
    parser.add_argument('--num-iters', type=int, default=1024, help='Dispatch and combine iterations')
    args = parser.parse_args()

    torch.multiprocessing.spawn(test_loop, args=(args.num_processes, args), nprocs=args.num_processes)
