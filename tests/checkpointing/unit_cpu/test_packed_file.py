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

import errno
import io
import mmap
import os
import pickle
import queue
import threading
import zipfile

import pytest
import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.planner import WriteItemType

from nvidia_resiliency_ext.checkpointing.async_ckpt.filesystem_async import FileSystemWriterAsync

PAGE = mmap.PAGESIZE


@pytest.mark.parametrize("mode", ["default", "packed", "direct", "direct_zero_copy"])
def test_checkpoint_round_trip(tmp_path, mode):
    """Actual filesystem writes, including a partial last page, read by stock DCP."""
    if mode.startswith("direct"):
        if not hasattr(os, "O_DIRECT"):
            pytest.skip("O_DIRECT unavailable")
        try:
            fd = os.open(tmp_path / "probe", os.O_CREAT | os.O_DIRECT | os.O_WRONLY, 0o600)
            try:
                with mmap.mmap(-1, PAGE) as page:
                    os.write(fd, page)
            finally:
                os.close(fd)
        except OSError as exc:
            if exc.errno in (errno.EINVAL, errno.EOPNOTSUPP):
                pytest.skip("test filesystem does not support page-aligned O_DIRECT")
            raise

    state = {"step": 13, "a": torch.arange(2 * PAGE), "b": torch.ones(3)}
    if mode == "direct_zero_copy":
        state["a"] = torch.arange(550001, dtype=torch.int32)
    planner = dcp.DefaultSavePlanner()
    planner.set_up_planner(state, is_coordinator=True)
    plans, metadata = planner.create_global_plan([planner.create_local_plan()])
    plan = planner.finish_plan(plans[0])
    byte_items, tensors = [], []
    for item in plan.items:
        group = byte_items if item.type == WriteItemType.BYTE_IO else tensors
        group.append((item, planner.resolve_data(item)))
    writer = FileSystemWriterAsync(
        tmp_path, io_mode=mode, **({} if mode == "default" else {"io_chunk_size": PAGE})
    )
    writer.set_up_storage_writer(True)
    opener = pickle.loads(pickle.dumps(writer.open_file))
    key = "data.distcp"
    transforms = [writer.transforms] if hasattr(writer, "transforms") else []
    results = writer._write_bucket_to_storage(
        transforms, opener, (str(tmp_path / key), key, (byte_items, tensors)), True, False
    )
    assert (tmp_path / key).stat().st_size == max(
        r.storage_data.offset + r.storage_data.length for r in results
    )
    if mode != "direct_zero_copy":
        assert (tmp_path / key).stat().st_size == sum(r.size_in_bytes for r in results)
    writer.finish(metadata, [results])
    restored = {"step": 0, "a": torch.zeros_like(state["a"]), "b": torch.zeros_like(state["b"])}
    dcp.load(restored, checkpoint_id=tmp_path)
    assert restored["step"] == state["step"]
    for name in ("a", "b"):
        assert torch.equal(state[name], restored[name])


@pytest.mark.parametrize("mode,depth", [("packed", 1), ("direct", 1), ("direct", 2)])
@pytest.mark.parametrize("tail", [0, 1, PAGE - 1, PAGE])
def test_records_and_tail(tmp_path, monkeypatch, mode, depth, tail):
    # Exercise direct packing even on filesystems without direct I/O.
    monkeypatch.setattr(os, "O_DIRECT", 0, raising=False)
    opener = FileSystemWriterAsync(
        tmp_path, io_mode=mode, io_depth=depth, io_chunk_size=PAGE
    ).open_file
    path = tmp_path / "shard"
    path.write_bytes(b"x" * (12 * PAGE))
    data = os.urandom(7 * PAGE + tail)
    with opener(path, "wb") as stream:
        assert stream.write(b"") == 0
        assert stream.write(data[:7]) == 7
        stream.flush()
        assert stream.tell() == 7
        assert stream.write(memoryview(data)[7:]) == len(data) - 7
        assert stream.tell() == len(data)
    assert path.read_bytes() == data
    with opener(path, "wb"):
        pass
    assert path.stat().st_size == 0


def test_concurrent_writes_join_before_fsync(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "O_DIRECT", 0, raising=False)
    barrier = threading.Barrier(2, timeout=5)
    pwrite = os.pwrite

    def write(fd, data, offset):
        barrier.wait()
        return pwrite(fd, data, offset)

    monkeypatch.setattr(os, "pwrite", write)
    opener = FileSystemWriterAsync(
        tmp_path, io_mode="direct", io_chunk_size=PAGE, io_depth=2
    ).open_file
    path = tmp_path / "file"
    data = os.urandom(2 * PAGE)
    with opener(path, "wb") as stream:
        stream.write(data)
        os.fsync(stream.fileno())
        assert path.read_bytes() == data


@pytest.mark.parametrize("short", [True, False])
def test_worker_failure_reaches_queue(tmp_path, monkeypatch, short):
    monkeypatch.setattr(os, "O_DIRECT", 0, raising=False)

    def fail(fd, data, offset):
        if short:
            return len(data) - 1
        raise OSError(errno.ENOSPC, "full")

    monkeypatch.setattr(os, "pwrite", fail)
    writer = FileSystemWriterAsync(tmp_path, io_mode="direct", io_chunk_size=PAGE)
    planner = dcp.DefaultSavePlanner()
    planner.set_up_planner({"a": torch.arange(2 * PAGE)}, is_coordinator=True)
    item = planner.create_local_plan().items[0]
    bucket = (str(tmp_path / "file"), "file", ([], [(item, planner.resolve_data(item))]))
    results = queue.Queue()
    transforms = [writer.transforms] if hasattr(writer, "transforms") else []
    writer.write_preloaded_data_multithread(
        transforms, False, writer.open_file, 0, [bucket], results
    )
    error = results.get_nowait()
    assert isinstance(error, OSError)
    assert error.errno == (errno.EIO if short else errno.ENOSPC)


@pytest.mark.parametrize(
    "options",
    [
        {"io_mode": "unknown"},
        {"io_mode": "packed", "io_chunk_size": 1},
        {"io_mode": "direct", "io_depth": 0},
        {"io_mode": "packed", "io_depth": 2},
        {"io_mode": "packed", "use_msc": True},
        {"io_mode": "direct", "open_file": open},
        {"io_depth": 1},
    ],
)
def test_invalid_options(tmp_path, options):
    with pytest.raises(ValueError):
        FileSystemWriterAsync(tmp_path, **options)


@pytest.mark.parametrize("depth", [1, 4])
def test_tensor_pages_are_borrowed(tmp_path, monkeypatch, depth):
    """Check the actual iovec addresses, mixed dtypes, external padding and ZIP CRC."""
    from contextlib import contextmanager

    import numpy as np

    monkeypatch.setattr(os, "O_DIRECT", 0, raising=False)
    pwritev = os.pwritev
    observations = []
    state = {
        "small": torch.arange(43),
        "a": torch.rand(700003).bfloat16().share_memory_(),
        "b": torch.rand(800001),
        "c": torch.arange(600005, dtype=torch.int32),
        "last": torch.ones(1),
    }

    def observe(fd, buffers, offset):
        assert offset % PAGE == 0
        for buf in buffers:
            a = np.frombuffer(buf, dtype=np.uint8)
            assert a.ctypes.data % PAGE == 0 and a.nbytes % PAGE == 0
            for key, tensor in state.items():
                start = tensor.data_ptr()
                if start <= a.ctypes.data < start + tensor.nbytes:
                    assert a.ctypes.data + a.nbytes <= start + tensor.nbytes
                    observations.append((key, a.nbytes))
        return pwritev(fd, buffers, offset)

    monkeypatch.setattr(os, "pwritev", observe)
    writer = FileSystemWriterAsync(
        tmp_path, io_mode="direct_zero_copy", io_depth=depth, io_chunk_size=1 << 20
    )
    path = tmp_path / "shard"
    planner = dcp.DefaultSavePlanner()
    planner.set_up_planner(state, is_coordinator=True)
    items = [(item, planner.resolve_data(item)) for item in planner.create_local_plan().items]
    stats = {}

    @contextmanager
    def opener(path, mode):
        with writer.open_file(path, mode) as shard:
            yield shard
            stats.update(borrowed=shard.borrowed_bytes, padding=shard.padding_bytes)

    transforms = [writer.transforms] if hasattr(writer, "transforms") else []
    results = writer._write_bucket_to_storage(
        transforms, opener, (str(path), "shard", ([], items)), True, False
    )
    assert stats["borrowed"] == sum(n for _, n in observations)
    for key in ("a", "b", "c"):
        assert sum(n for k, n in observations if k == key) > state[key].nbytes - 2 * PAGE
    assert path.stat().st_size == sum(r.size_in_bytes for r in results) + stats["padding"]
    with path.open("rb") as f:
        for r in results:
            gap = r.storage_data.offset - f.tell()
            assert 0 <= gap < PAGE
            assert f.read(gap) == bytes(gap)
            blob = io.BytesIO(f.read(r.storage_data.length))
            with zipfile.ZipFile(blob) as archive:
                assert archive.testzip() is None
            blob.seek(0)
            assert torch.equal(torch.load(blob, weights_only=True), state[r.index.fqn])


def test_zero_copy_mismatched_source_is_packed(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from nvidia_resiliency_ext.checkpointing.async_ckpt._packed_file import tensor_record

    monkeypatch.setattr(os, "O_DIRECT", 0, raising=False)
    writer = FileSystemWriterAsync(tmp_path, io_mode="direct_zero_copy")
    path = tmp_path / "shard"
    data = os.urandom(1 << 20)
    with writer.open_file(path, "wb") as stream:
        tensor = torch.zeros(len(data), dtype=torch.uint8)
        record = tensor_record(stream, tensor)
        record.write(b"zip")
        record.write(data)
        record.finish(SimpleNamespace(storage_data=SimpleNamespace(offset=0)))
        assert stream.borrowed_bytes == stream.padding_bytes == 0
    assert path.read_bytes() == b"zip" + data


def test_short_vector_write_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "O_DIRECT", 0, raising=False)
    monkeypatch.setattr(os, "pwritev", lambda fd, vectors, offset: 0)
    writer = FileSystemWriterAsync(tmp_path, io_mode="direct_zero_copy", io_chunk_size=1 << 20)
    planner = dcp.DefaultSavePlanner()
    planner.set_up_planner({"a": torch.rand(1000000)}, is_coordinator=True)
    item = planner.create_local_plan().items[0]
    transforms = [writer.transforms] if hasattr(writer, "transforms") else []
    with pytest.raises(OSError, match="Short checkpoint vector write"):
        writer._write_bucket_to_storage(
            transforms,
            writer.open_file,
            (str(tmp_path / "file"), "file", ([], [(item, planner.resolve_data(item))])),
            True,
            False,
        )


def test_zero_copy_skips_small_and_strided(tmp_path, monkeypatch):
    from nvidia_resiliency_ext.checkpointing.async_ckpt._packed_file import tensor_record

    monkeypatch.setattr(os, "O_DIRECT", 0, raising=False)
    writer = FileSystemWriterAsync(tmp_path, io_mode="direct_zero_copy")
    with writer.open_file(tmp_path / "test", "wb") as stream:
        assert tensor_record(stream, torch.ones(42)) is None
        assert tensor_record(stream, torch.ones(1024, 1024).t()) is None


def test_zero_copy_needs_vector_support(tmp_path, monkeypatch):
    monkeypatch.delattr(os, "pwritev", raising=False)
    with pytest.raises(NotImplementedError, match="pwritev"):
        FileSystemWriterAsync(tmp_path, io_mode="direct_zero_copy")
