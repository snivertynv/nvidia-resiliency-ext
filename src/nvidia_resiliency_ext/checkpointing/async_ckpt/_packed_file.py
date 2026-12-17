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
    if mode not in ("packed", "direct", "direct_zero_copy"):
        raise ValueError("io_mode must be 'default', 'packed', 'direct' or 'direct_zero_copy'")
    if type(chunk_size) is not int or chunk_size <= 0 or chunk_size % mmap.PAGESIZE:
        raise ValueError("io_chunk_size must be a positive multiple of the system page size")
    direct = mode != "packed"
    borrow = mode == "direct_zero_copy"
    if borrow and not hasattr(os, "pwritev"):
        raise NotImplementedError("Zero-copy direct I/O requires os.pwritev")
    if direct and not hasattr(os, "O_DIRECT"):
        raise NotImplementedError("Direct checkpoint I/O requires os.O_DIRECT")
    if not hasattr(os, "pwrite"):
        raise NotImplementedError("Packed checkpoint I/O requires os.pwrite")
    if depth is None:
        depth = 4 if direct else 1
    if type(depth) is not int or depth < 1 or (not direct and depth != 1):
        raise ValueError("io_depth must be a positive integer and must be 1 for packed I/O")
    return partial(_open_shard, direct=direct, chunk_size=chunk_size, depth=depth, borrow=borrow)


@contextmanager
def _open_shard(path, mode, *, direct, chunk_size, depth, borrow):
    if mode != "wb":
        raise ValueError("Packed shards support only sequential binary writes")
    with ExitStack() as stack:
        # Close the pool before releasing mappings or the descriptor, even on errors.
        buffers = [stack.enter_context(mmap.mmap(-1, chunk_size)) for _ in range(depth)]
        flags = os.O_WRONLY | os.O_TRUNC | os.O_CREAT
        fd = os.open(path, flags | os.O_DIRECT if direct else flags, 0o666)
        stack.callback(os.close, fd)
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=depth)) if depth > 1 else None
        stream = _PackedShard(fd, direct, buffers, pool, borrow)
        try:
            yield stream
        except Exception:
            # torch.save may replace a write error with a ZIP finalization
            # error. Preserve the underlying errno for the async results queue.
            if stream.write_error is not None:
                raise stream.write_error
            raise
        stream.finish()


def _write_chunk(fd, buffer, offset, size, payloads):
    if payloads:
        # Every range starts and ends on a page boundary. Keep the staging
        # owners alive via the payload arrays until pwritev has returned.
        vectors = []
        pos = 0
        with ExitStack() as views:
            for start, payload in payloads:
                if pos < start:
                    vectors.append(views.enter_context(memoryview(buffer)[pos:start]))
                vectors.append(payload)
                pos = start + len(payload)
            if pos < size:
                vectors.append(views.enter_context(memoryview(buffer)[pos:size]))
            if os.pwritev(fd, vectors, offset) != size:
                raise OSError(errno.EIO, f"Short checkpoint vector write at offset {offset}")
        return
    with memoryview(buffer)[:size] as data:
        if os.pwrite(fd, data, offset) != size:
            # Retrying an arbitrary short suffix can violate O_DIRECT alignment.
            raise OSError(errno.EIO, f"Short checkpoint write at offset {offset}")


class _PackedShard:
    """Pack records across torch.save calls. DCP indexes use logical byte offsets."""

    def __init__(self, fd, direct, buffers, pool, borrow):
        self.borrow = borrow
        self.payloads = []
        self.borrowed_bytes = 0
        self.padding_bytes = 0
        self.max_payloads = (os.sysconf("SC_IOV_MAX") - 1) // 2 if borrow else 0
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

    def write(self, data, *, payload=None):
        if self.write_error is not None:
            raise self.write_error
        try:
            return self._append(data, payload)
        except OSError as exc:
            self.write_error = exc
            raise

    def _append(self, data, payload):
        if self.finished:
            raise ValueError("Cannot append to a finalized checkpoint shard")
        with memoryview(data).cast("B") as src:
            pos = 0
            while pos < len(src):
                if not self.available:
                    self._reclaim()
                buffer = self.available[0]
                n = min(self.chunk_size - self.used, len(src) - pos)
                if payload is not None and len(self.payloads) < self.max_payloads:
                    self.payloads.append((self.used, payload[pos : pos + n]))
                    self.borrowed_bytes += n
                else:
                    buffer[self.used : self.used + n] = src[pos : pos + n]
                self.used += n
                pos += n
                if self.used == self.chunk_size:
                    args = self.fd, buffer, self.offset, self.chunk_size, self.payloads
                    self.payloads = []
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
            _write_chunk(self.fd, buffer, self.offset, size, self.payloads)
            self.payloads = []
            if size != self.used:
                os.ftruncate(self.fd, self.tell())
        self.finished = True

    def fileno(self):
        self.finish()
        return self.fd


class TensorRecord:
    """Delay a bounded ZIP prefix so alignment padding stays outside the record."""

    def __init__(self, shard, tensor):
        self.shard = shard
        self.prefix = bytearray()
        self.padding = 0
        self.tensor = tensor

    def tell(self):
        return self.shard.tell() + len(self.prefix) - self.padding

    def flush(self):
        # torch.save may flush between writes. A DCP item is finalized by finish.
        pass

    def write(self, data):
        if self.tensor is None:
            return self.shard.write(data)

        import numpy as np
        import torch

        tensor = self.tensor
        size = tensor.nbytes
        with memoryview(data).cast("B") as src:
            if (
                len(src) == size
                and np.frombuffer(src, dtype=np.uint8).ctypes.data == tensor.data_ptr()
            ):
                # A serializer callback's memoryview can expire on return. Build
                # our own view backed by the staged tensor, including for bf16.
                payload = np.from_dlpack(tensor.detach().view(-1).view(torch.uint8))
                head = (-tensor.data_ptr()) % mmap.PAGESIZE
                end = size - (size - head) % mmap.PAGESIZE
                self.padding = (-(self.tell() + head)) % mmap.PAGESIZE
                self.shard.padding_bytes += self.padding
                self.shard.write(bytes(self.padding))
                self._emit_prefix()
                self.shard.write(src[:head])
                pages = payload[head:end]
                self.shard.write(pages, payload=pages)
                self.shard.write(src[end:])
                return size
            if len(self.prefix) + len(src) <= 65536:
                self.prefix.extend(src)
                return len(src)
            self._emit_prefix()
            return self.shard.write(src)

    def _emit_prefix(self):
        self.tensor = None
        self.shard.write(self.prefix)
        self.prefix.clear()

    def finish(self, result):
        if self.tensor is not None:
            self._emit_prefix()
        # DCP measured the logical archive length through tell(). The reader
        # starts after the external padding and sees a normal torch.save ZIP.
        result.storage_data.offset += self.padding
        return result


def tensor_record(stream, tensor):
    if (
        isinstance(stream, _PackedShard)
        and stream.borrow
        and tensor.is_contiguous()
        and not tensor.is_quantized
        and not tensor.is_conj()
        and not tensor.is_neg()
        and tensor.nbytes >= max(1 << 20, 2 * mmap.PAGESIZE)
    ):
        return TensorRecord(stream, tensor)
    return None
