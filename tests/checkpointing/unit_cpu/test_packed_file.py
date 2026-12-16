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
import mmap
import os
import pickle
import queue
import threading

import pytest
import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.planner import WriteItemType

from nvidia_resiliency_ext.checkpointing.async_ckpt.filesystem_async import FileSystemWriterAsync

PAGE = mmap.PAGESIZE


@pytest.mark.parametrize("mode", ["default", "packed", "direct"])
def test_checkpoint_round_trip(tmp_path, mode):
    """Actual filesystem writes, including a partial last page, read by stock DCP."""
    if mode == "direct":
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
