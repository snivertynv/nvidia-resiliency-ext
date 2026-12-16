# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Sequential DCP shard sink. Only the opener crosses the async worker boundary."""

import errno
import mmap
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from functools import partial


def packed_opener(mode, chunk_size, depth):
    """Validate in the caller. Allocate buffers and threads in the worker."""
    if mode not in ("packed", "direct"):
        raise ValueError("io_mode must be 'default', 'packed' or 'direct'")
    if type(chunk_size) is not int or chunk_size <= 0 or chunk_size % mmap.PAGESIZE:
        raise ValueError("io_chunk_size must be a positive multiple of the system page size")
    direct = mode == "direct"
    if direct and not hasattr(os, "O_DIRECT"):
        raise NotImplementedError("Direct checkpoint I/O requires os.O_DIRECT")
    if not hasattr(os, "pwrite"):
        raise NotImplementedError("Packed checkpoint I/O requires os.pwrite")
    if depth is None:
        depth = 4 if direct else 1
    if type(depth) is not int or depth < 1 or (not direct and depth != 1):
        raise ValueError("io_depth must be a positive integer and must be 1 for packed I/O")
    return partial(_open_shard, direct=direct, chunk_size=chunk_size, depth=depth)


@contextmanager
def _open_shard(path, mode, *, direct, chunk_size, depth):
    if mode != "wb":
        raise ValueError("Packed shards support only sequential binary writes")
    with ExitStack() as stack:
        # Close the pool before releasing mappings or the descriptor, even on errors.
        buffers = [stack.enter_context(mmap.mmap(-1, chunk_size)) for _ in range(depth)]
        flags = os.O_WRONLY | os.O_TRUNC | os.O_CREAT
        fd = os.open(path, flags | os.O_DIRECT if direct else flags, 0o666)
        stack.callback(os.close, fd)
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=depth)) if depth > 1 else None
        stream = _PackedShard(fd, direct, buffers, pool)
        try:
            yield stream
        except Exception:
            # torch.save may replace a write error with a ZIP finalization
            # error. Preserve the underlying errno for the async results queue.
            if stream.write_error is not None:
                raise stream.write_error
            raise
        stream.finish()


def _write_chunk(fd, buffer, offset, size):
    with memoryview(buffer)[:size] as data:
        if os.pwrite(fd, data, offset) != size:
            # Retrying an arbitrary short suffix can violate O_DIRECT alignment.
            raise OSError(errno.EIO, f"Short checkpoint write at offset {offset}")


class _PackedShard:
    """Pack records across torch.save calls. DCP indexes use logical byte offsets."""

    def __init__(self, fd, direct, buffers, pool):
        self.fd = fd
        self.direct = direct
        self.pool = pool
        self.available = deque(buffers)
        self.pending = deque()
        self.chunk_size = len(buffers[0])
        self.offset = self.used = 0
        self.finished = False
        self.write_error = None

    def tell(self):
        return self.offset + self.used

    def _reclaim(self):
        future, buffer = self.pending.popleft()
        future.result()
        self.available.append(buffer)

    def write(self, data):
        if self.write_error is not None:
            raise self.write_error
        try:
            return self._append(data)
        except OSError as exc:
            self.write_error = exc
            raise

    def _append(self, data):
        if self.finished:
            raise ValueError("Cannot append to a finalized checkpoint shard")
        with memoryview(data).cast("B") as src:
            pos = 0
            while pos < len(src):
                if not self.available:
                    self._reclaim()
                buffer = self.available[0]
                n = min(self.chunk_size - self.used, len(src) - pos)
                buffer[self.used : self.used + n] = src[pos : pos + n]
                self.used += n
                pos += n
                if self.used == self.chunk_size:
                    args = self.fd, buffer, self.offset, self.chunk_size
                    if self.pool is None:
                        _write_chunk(*args)
                    else:
                        future = self.pool.submit(_write_chunk, *args)
                        self.pending.append((future, self.available.popleft()))
                    self.offset += self.chunk_size
                    self.used = 0
            return pos

    def flush(self):
        # torch.save ends each record with flush(). Records share a chunk.
        # The bucket owner calls finish() once before fsync or on context exit.
        pass

    def finish(self):
        if self.write_error is not None:
            raise self.write_error
        if self.finished:
            return
        while self.pending:
            self._reclaim()
        if self.used:
            size = self.used
            buffer = self.available[0]
            if self.direct:
                size += (-size) % mmap.PAGESIZE
                buffer[self.used : size] = bytes(size - self.used)
            _write_chunk(self.fd, buffer, self.offset, size)
            if size != self.used:
                os.ftruncate(self.fd, self.tell())
        self.finished = True

    def fileno(self):
        self.finish()
        return self.fd
