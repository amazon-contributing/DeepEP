# MIT License
#
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

import functools
import os
import re
from typing import Optional

from .envs import _DEFAULT_NIC_NAME, get_rdma_gbs


def _get_sysfs_rdma_gbs(nic_name: str) -> float:
    """
    Read one RDMA device's link rate from sysfs (`/sys/class/infiniband/<nic>/ports/*/rate`).
    Works for any verbs provider (mlx5, EFA's `rdmap*`, ...) without external tools.

    Arguments:
        nic_name: the NIC device name.

    Returns:
        gbs: the device's link rate in GB/s (0 if the device or its rate is unavailable).
    """
    rate = 0
    ports_dir = os.path.join('/sys/class/infiniband', nic_name, 'ports')
    try:
        for port in os.listdir(ports_dir):
            with open(os.path.join(ports_dir, port, 'rate')) as f:
                match = re.match(r'\s*(\d+)\s*Gb/sec', f.read())
            if match:
                rate = max(rate, int(match.group(1)))
    except OSError:
        pass
    return rate / 8


@functools.lru_cache()
def _get_unordered_rdma_gbs(nic_name: Optional[str] = None) -> float:
    """
    Get the RDMA bandwidth in GB/s for the unordered hybrid kernels, cached.

    The rate comes from sysfs, which every verbs provider has, and `get_rdma_gbs` (`ibstat`) is the
    fallback. `ibstat` does not list providers without a umad interface, such as EFA. When no NIC is
    named, neither by `nic_name` nor by `EP_NIC_NAME`, and the default NIC has no rate, the fastest
    device under `/sys/class/infiniband` gives the rate. A named NIC never falls back to another device.

    Arguments:
        nic_name: the NIC device name. None (the default) resolves to `EP_NIC_NAME`, then to `mlx5_0`.

    Returns:
        gbs: the RDMA bandwidth in GB/s.

    Raises:
        RuntimeError: when no probe finds a link rate. Set `EP_NIC_NAME` to a device listed under
            `/sys/class/infiniband`, or pass the SM count explicitly (e.g. `--num-sms`).
    """
    explicit = nic_name is not None or 'EP_NIC_NAME' in os.environ
    if nic_name is None:
        nic_name = _DEFAULT_NIC_NAME
    gbs = _get_sysfs_rdma_gbs(nic_name)
    if gbs == 0 and not explicit:
        try:
            devices = sorted(os.listdir('/sys/class/infiniband'))
        except OSError:
            devices = []
        gbs = max((_get_sysfs_rdma_gbs(device) for device in devices), default=0)
    if gbs == 0:
        gbs = get_rdma_gbs(nic_name)
    if gbs == 0:
        raise RuntimeError(
            f"Could not determine the RDMA link rate for '{nic_name}': no readable rate under "
            f"/sys/class/infiniband and `ibstat` failed. Set EP_NIC_NAME to a device listed under "
            f"/sys/class/infiniband, or pass the SM count explicitly (e.g. `--num-sms`)."
        )
    return gbs
