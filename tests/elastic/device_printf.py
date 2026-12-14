# MIT License
#
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

# Capture of device printf, for the tests of `EP_DEBUG_CHECKS`

import contextlib
import ctypes
import os
import re
import sys
import tempfile
import torch


@contextlib.contextmanager
def capture_device_printf(lines: list, pattern):
    """Capture what this process writes to file descriptor 1, device printf included, and keep the lines the regex `pattern` matches."""
    libc = ctypes.CDLL(None)
    torch.cuda.synchronize()
    libc.fflush(None)
    with tempfile.TemporaryFile(mode='w+') as f:
        saved_fd = os.dup(1)
        os.dup2(f.fileno(), 1)
        try:
            yield
            torch.cuda.synchronize()
            libc.fflush(None)
        except BaseException:
            # A check that traps fails the step here: show what the kernels printed before the failure
            libc.fflush(None)
            f.seek(0)
            sys.stderr.write(f.read())
            raise
        finally:
            os.dup2(saved_fd, 1)
            os.close(saved_fd)
        f.seek(0)
        lines.extend(line for line in f.read().splitlines() if re.search(pattern, line))
