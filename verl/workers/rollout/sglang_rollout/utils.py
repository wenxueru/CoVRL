# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pickle
from typing import Any, Iterator, Optional

import numpy as np
import torch
import torch.distributed as dist

from verl.utils.device import get_device_name


def broadcast_pyobj(
    data: list[Any],
    rank: int,
    dist_group: Optional[torch.distributed.ProcessGroup] = None,
    src: int = 0,
    force_cpu_device: bool = False,
    chunk_size_mb: int = 64,  # 新增参数：每块大小，默认64MB
):
    """from https://github.com/sgl-project/sglang/blob/844e2f227ab0cce6ef818a719170ce37b9eb1e1b/python/sglang/srt/utils.py#L905

    Broadcast inputs from src rank to all other ranks with torch.dist backend.
    The `rank` here refer to the source rank on global process group (regardless
    of dist_group argument).
    """
    device = torch.device(get_device_name() if not force_cpu_device else "cpu")
    chunk_size_bytes = chunk_size_mb * 1024 * 1024  # 转换为字节

    if rank == src:
        if len(data) == 0:
            # 广播空数据标志：[0, 0, 0] 表示 [总大小, chunk数量, 是否为空]
            tensor_info = torch.tensor([0, 0, 1], dtype=torch.long, device=device)
            dist.broadcast(tensor_info, src=src, group=dist_group)
        else:
            serialized_data = pickle.dumps(data)
            total_size = len(serialized_data)

            # 计算需要多少个chunks
            num_chunks = (total_size + chunk_size_bytes - 1) // chunk_size_bytes

            # 广播总信息：[总大小, chunk数量, 是否为空]
            tensor_info = torch.tensor([total_size, num_chunks, 0], dtype=torch.long, device=device)
            dist.broadcast(tensor_info, src=src, group=dist_group)

            # 分块广播
            for i in range(num_chunks):
                start_idx = i * chunk_size_bytes
                end_idx = min((i + 1) * chunk_size_bytes, total_size)
                chunk_data = serialized_data[start_idx:end_idx]

                # 广播当前chunk的大小
                chunk_size_tensor = torch.tensor([len(chunk_data)], dtype=torch.long, device=device)
                dist.broadcast(chunk_size_tensor, src=src, group=dist_group)

                # 广播chunk数据
                tensor_chunk = torch.ByteTensor(np.frombuffer(chunk_data, dtype=np.uint8)).to(device)
                dist.broadcast(tensor_chunk, src=src, group=dist_group)

                # 立即清理这个chunk的GPU内存
                del tensor_chunk
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        return data
    else:
        # 接收总信息
        tensor_info = torch.tensor([0, 0, 0], dtype=torch.long, device=device)
        dist.broadcast(tensor_info, src=src, group=dist_group)
        total_size, num_chunks, is_empty = tensor_info.tolist()

        if is_empty:
            return []

        if num_chunks == 0:
            return []

        # 接收所有chunks
        received_data = bytearray()

        for i in range(num_chunks):
            # 接收chunk大小
            chunk_size_tensor = torch.tensor([0], dtype=torch.long, device=device)
            dist.broadcast(chunk_size_tensor, src=src, group=dist_group)
            chunk_size = chunk_size_tensor.item()

            # 接收chunk数据
            tensor_chunk = torch.empty(chunk_size, dtype=torch.uint8, device=device)
            dist.broadcast(tensor_chunk, src=src, group=dist_group)

            # 立即移到CPU并添加到结果
            chunk_bytes = bytes(tensor_chunk.cpu().numpy())
            received_data.extend(chunk_bytes)

            # 清理GPU内存
            del tensor_chunk
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # 反序列化
        data = pickle.loads(bytes(received_data))
        return data


def get_named_tensor_buckets(
    iterable: Iterator[tuple[str, torch.Tensor]], bucket_bytes: int
) -> Iterator[list[tuple[str, torch.Tensor]]]:
    """
    Group tensors into buckets based on a specified size in megabytes.

    Args:
        iterable: An iterator of tuples containing tensor names and tensors.
        bucket_bytes: The maximum size of each bucket in bytes.

    Yields:
        Lists of tuples, where each tuple contains a tensor name and its corresponding tensor.

    Example:
        >>> tensors = [('tensor1', torch.randn(1000, 1000)), ('tensor2', torch.randn(2000, 2000))]
        >>> for bucket in get_named_tensor_buckets(tensors, bucket_size_mb=10):
        ...     print(bucket)
        [('tensor1', tensor(...)), ('tensor2', tensor(...))]

    """
    if bucket_bytes <= 0:
        raise ValueError(f"bucket_bytes must be greater than 0, got {bucket_bytes}")

    current_bucket = []
    current_size = 0
    for name, tensor in iterable:
        tensor_size = tensor.element_size() * tensor.numel()
        if current_size + tensor_size > bucket_bytes:
            if current_bucket:
                yield current_bucket
            current_bucket = [(name, tensor)]
            current_size = tensor_size
        else:
            current_bucket.append((name, tensor))
            current_size += tensor_size

    if current_bucket:
        yield current_bucket
