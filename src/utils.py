import glob
import hashlib
import json
import os
import random
import re
import shutil
import uuid
from collections.abc import Iterable
from functools import reduce
from typing import Generator, Optional

import numpy as np
import pandas as pd
import ray
import torch
from colorama import Back, Fore, Style
from ray.data import FileShuffleConfig
from ray.data.block import Block
from ray.util.multiprocessing import Pool


def print_msg(message: str, level: str = "INFO") -> str:
    """简化版本的彩色日志函数"""
    color_mapping = {
        "DEBUG": Fore.LIGHTBLACK_EX,
        "INFO": Fore.GREEN,
        "WARNING": Fore.YELLOW,
        "WARN": Fore.YELLOW,
        "ERROR": Fore.RED,
        "CRITICAL": Fore.WHITE + Back.RED,
        "FATAL": Fore.WHITE + Back.RED,
    }

    level = level.upper()
    color = color_mapping.get(level, Fore.GREEN)
    colored_msg = f"{color}[{level}]{Style.RESET_ALL} {message}"
    print(colored_msg)
    return colored_msg


class SpecialTokens:
    THINK_TOKEN_START = "<think>"
    THINK_TOKEN_END = "</think>"
    ANSWER_TOKEN_START = "<answer>"
    ANSWER_TOKEN_END = "</answer>"


class SystemPrompts:
    PRIOR = f"""A conversation between User and Assistant. The user asks a question, and the Assistant solves it. The assistant first thinks about the reasoning process in the mind and then provides the user with the answer. The reasoning process and answer are enclosed within {SpecialTokens.THINK_TOKEN_START} {SpecialTokens.THINK_TOKEN_END} and {SpecialTokens.ANSWER_TOKEN_START} {SpecialTokens.ANSWER_TOKEN_END} tags, respectively, i.e., {SpecialTokens.THINK_TOKEN_START}reasoning process here{SpecialTokens.THINK_TOKEN_END}{SpecialTokens.ANSWER_TOKEN_START}answer here{SpecialTokens.ANSWER_TOKEN_END}."""  # noqa: E501
    POSTERIOR = f"""A conversation between User and Assistant. The user asks a question, and the Assistant solves it. The assistant provides the final answer first, then follows up with a comprehensive reasoning process. The answer and reasoning process are enclosed within {SpecialTokens.ANSWER_TOKEN_START} {SpecialTokens.ANSWER_TOKEN_END} and {SpecialTokens.THINK_TOKEN_START} {SpecialTokens.THINK_TOKEN_END} tags, respectively, i.e., {SpecialTokens.ANSWER_TOKEN_START}answer here{SpecialTokens.ANSWER_TOKEN_END}{SpecialTokens.THINK_TOKEN_START}reasoning process here{SpecialTokens.THINK_TOKEN_END}."""  # noqa: E501


class ChatSystemPrompts:
    PRIOR = f"""You are helpful Assistant. Given the following question, you should first think about the reasoning process in your mind and then provide the answer. The reasoning process and answer are enclosed within {SpecialTokens.THINK_TOKEN_START} {SpecialTokens.THINK_TOKEN_END} and {SpecialTokens.ANSWER_TOKEN_START} {SpecialTokens.ANSWER_TOKEN_END} tags, respectively, i.e., {SpecialTokens.THINK_TOKEN_START}reasoning process here{SpecialTokens.THINK_TOKEN_END}{SpecialTokens.ANSWER_TOKEN_START}answer here{SpecialTokens.ANSWER_TOKEN_END}."""  # noqa: E501
    POSTERIOR = f"""You are helpful Assistant. Given the following question, you should provide the final answer first, then follow up with a comprehensive reasoning process. The answer and reasoning process are enclosed within {SpecialTokens.ANSWER_TOKEN_START} {SpecialTokens.ANSWER_TOKEN_END} and {SpecialTokens.THINK_TOKEN_START} {SpecialTokens.THINK_TOKEN_END} tags, respectively, i.e., {SpecialTokens.ANSWER_TOKEN_START}answer here{SpecialTokens.ANSWER_TOKEN_END}{SpecialTokens.THINK_TOKEN_START}reasoning process here{SpecialTokens.THINK_TOKEN_END}."""  # noqa: E501


if os.environ.get("SPECIAL_TOKENS_MODEL_PATH") is not None:  # Default set by MODEL_PATH
    if (
        "qwen3" in os.environ.get("SPECIAL_TOKENS_MODEL_PATH").lower()
        and "base" in os.environ.get("SPECIAL_TOKENS_MODEL_PATH").lower()
    ):  # NOTE: https://www.zhihu.com/question/1977009547341227467
        for name, value in [("THINK_TOKEN_START", "<thinking>"), ("THINK_TOKEN_END", "</thinking>")]:
            old_value = getattr(SpecialTokens, name)
            SystemPrompts.PRIOR = SystemPrompts.PRIOR.replace(old_value, value)
            SystemPrompts.POSTERIOR = SystemPrompts.POSTERIOR.replace(old_value, value)
            ChatSystemPrompts.PRIOR = ChatSystemPrompts.PRIOR.replace(old_value, value)
            ChatSystemPrompts.POSTERIOR = ChatSystemPrompts.POSTERIOR.replace(old_value, value)
            setattr(SpecialTokens, name, value)


class DataType:
    PRIOR = 0
    PRIOR_NAME = "prior"
    POSTERIOR = 1
    POSTERIOR_NAME = "posterior"
    INVALID = -1

    @classmethod
    def name2id(cls, name: str) -> int:
        """Convert a string name to its corresponding DataType ID."""
        if name == cls.PRIOR_NAME:
            return cls.PRIOR
        elif name == cls.POSTERIOR_NAME:
            return cls.POSTERIOR
        else:
            raise ValueError(f"Unknown data type name: {name}")

    @classmethod
    def id2name(cls, id: int) -> str:
        """Convert a DataType ID to its corresponding string name."""
        if id == cls.PRIOR:
            return cls.PRIOR_NAME
        elif id == cls.POSTERIOR:
            return cls.POSTERIOR_NAME
        else:
            raise ValueError(f"Unknown data type ID: {id}")


def custom_tokenize(text: str, tokenizer) -> list[int]:
    """自定义tokenize函数，确保special tokens被单独处理"""

    # 动态获取所有special tokens
    special_tokens = [
        getattr(SpecialTokens, attr)
        for attr in dir(SpecialTokens)
        if not attr.startswith("_") and isinstance(getattr(SpecialTokens, attr), str)
    ]

    # 创建正则表达式模式进行分割
    pattern = "(" + "|".join(re.escape(token) for token in special_tokens) + ")"
    parts = re.split(pattern, text)  # 分割文本

    all_tokens = []  # 处理每个部分
    for part in parts:
        if part:  # 跳过空字符串
            all_tokens.extend(tokenizer.encode(part, add_special_tokens=False))
    return all_tokens


def enable_reproducibility(seed: int = 0) -> None:
    """Limits sources of nondeterministic behavior.

    This function:

        * Seeds PyTorch, Python, and NumPy.
        * Disables CUDA convolution benchmarking.
        * Configures PyTorch to use determinstic algorithms.
        * Seeds workers spawned for multi-process data loading.

    Args:
        seed: The number to seed libraries and data workers with.

    .. warning:: ``train.torch.enable_reproducibility()`` can't guarantee
        completely reproducible results across executions. To learn more, read
        the `PyTorch notes on randomness
        <https://pytorch.org/docs/stable/notes/randomness.html>`_.
    """
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False

    # If you want to use deterministic algorithms with CUDA, then you need to set
    # the CUBLAS_WORKSPACE_CONFIG environment variable; otherwise, Torch errors.
    # See https://docs.nvidia.com/cuda/cublas/index.html#cublasApi_reproducibility.
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"


def rng_from_text(text: str, seed: int = 0) -> random.Random:
    """Create a random number generator seeded by the text."""
    # Use a hash of the text to create a seed for the RNG.
    hash_value = int(hashlib.md5(text.encode()).hexdigest(), 16) & 0xFFFFFFFF
    rng = random.Random((hash_value + seed) % (2**32 - 1))
    return rng


def uuid_from_tokens(tokens: list[int], namespace=None, seed: int = 0, sample_size: int = 32) -> str:
    """基于整数列表生成确定性UUID"""
    if namespace is None:
        namespace = uuid.NAMESPACE_OID

    # 采样逻辑与 generator_from_list 完全一致
    rng = random.Random(seed)
    if len(tokens) > sample_size:
        tokens = rng.sample(tokens, sample_size)

    # 使用相同的哈希算法
    hash_val = reduce(lambda h, v: (h * 31 + v) & 0xFFFFFFFF, tokens, seed)

    # 基于哈希值生成UUID
    return str(uuid.uuid5(namespace, str(hash_val)))


def generator_from_tokens(
    tokens: list[int], device: str | torch.device = "cpu", seed: int = 0, sample_size: int = 32
) -> torch.Generator:
    rng = random.Random(seed)
    if len(tokens) > sample_size:
        tokens = rng.sample(tokens, sample_size)
    hash_val = reduce(lambda h, v: (h * 31 + v) & 0xFFFFFFFF, tokens, seed)
    generator = torch.Generator(device=device)
    generator.manual_seed(hash_val)
    return generator


class DataFileReader:
    @classmethod
    def _convert_arrays_to_lists(cls, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: cls._convert_arrays_to_lists(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [cls._convert_arrays_to_lists(item) for item in obj]
        elif isinstance(obj, tuple):
            return tuple(cls._convert_arrays_to_lists(item) for item in obj)
        else:
            return obj

    @classmethod
    def read_parquet(cls, file_path: str) -> list[dict]:
        records = pd.read_parquet(file_path, engine="pyarrow").to_dict(orient="records")
        return [cls._convert_arrays_to_lists(record) for record in records]

    @classmethod
    def read_csv(cls, file_path: str) -> list[dict]:
        return pd.read_csv(file_path).to_dict(orient="records")

    @classmethod
    def read_jsonl(cls, file_path: str) -> list[dict]:
        with open(file_path, encoding="utf-8") as f:
            return [json.loads(line) for line in f]

    @classmethod
    def read_file_paths(cls, path: str | Iterable, data_suffix: str) -> list[str]:
        """递归读取文件路径"""
        files = []
        if isinstance(path, Iterable) and not isinstance(path, str):
            for p in path:
                files.extend(cls.read_file_paths(p, data_suffix=data_suffix))
        elif os.path.isdir(path):
            for p in glob.glob(os.path.join(path, "*")):
                if os.path.isdir(p):
                    files.extend(cls.read_file_paths(p, data_suffix=data_suffix))
                elif p.endswith(f".{data_suffix}"):
                    files.append(p)
        elif os.path.isfile(path) and path.endswith(f".{data_suffix}"):
            files.append(path)
        return files

    @classmethod
    def iter_data_files(
        cls, data_path: str | list[str], data_suffix: str, n_workers: int = None, seed: int = 0
    ) -> Generator[dict, None, None]:
        """迭代数据文件内容"""
        processors = {
            "parquet": cls.read_parquet,
            "csv": cls.read_csv,
            "jsonl": cls.read_jsonl,
            "json": cls.read_jsonl,
        }
        if data_suffix not in processors:
            raise ValueError(f"Unsupported data suffix: {data_suffix}")
        processor = processors[data_suffix]

        data_path = cls.read_file_paths(data_path, data_suffix=data_suffix)
        if n_workers is None:
            for file_results in map(processor, data_path):
                random.Random(seed).shuffle(file_results)
                yield from file_results
        else:
            # 使用 Ray 的分布式 multiprocessing.Pool，接口完全相同！
            with Pool(processes=n_workers) as pool:
                results = pool.imap(processor, data_path)
                for file_results in results:
                    random.Random(seed).shuffle(file_results)
                    yield from file_results


def init_ray_data_context(
    preserve_order: Optional[bool] = None,
    enable_progress_bars: Optional[bool] = None,
    use_push_based_shuffle: Optional[bool] = None,
    target_max_block_size: Optional[int] = None,
    target_shuffle_max_block_size: Optional[int] = None,
):
    ctx = ray.data.DataContext.get_current()
    if preserve_order is not None:
        ctx.execution_options.preserve_order = preserve_order
    if enable_progress_bars is not None:
        ctx.enable_progress_bars = enable_progress_bars
    if use_push_based_shuffle is not None:
        ctx.use_push_based_shuffle = use_push_based_shuffle
    if target_max_block_size is not None:
        ctx.target_max_block_size = target_max_block_size
    if target_shuffle_max_block_size is not None:
        ctx.target_shuffle_max_block_size = target_shuffle_max_block_size


def ray_init(*args, debug: bool = False, env_vars: dict = None, context_kwargs=None, **kwargs):
    if env_vars is None:
        env_vars = {}
    if debug:
        env_vars["RAY_DEBUG"] = "1"
        env_vars["RAY_DEBUG_POST_MORTEM"] = "1"

    ray.init(*args, runtime_env={"env_vars": env_vars}, **kwargs)
    if context_kwargs is not None:
        init_ray_data_context(**context_kwargs)


class FilenameProvider(ray.data.datasource.FilenameProvider):
    def __init__(self, data_suffix: str = "jsonl"):
        """
        Initialize the FilenameProvider with the data suffix.

        Args:
            data_suffix (str): The suffix of the data files (e.g., 'jsonl', 'parquet').
        """
        self.data_suffix = data_suffix

    def get_filename_for_block(self, block: Block, write_uuid: str, task_index: int, block_index: int) -> str:
        return f"block_{write_uuid}_{task_index}_{block_index}.{self.data_suffix}"


def ray_data_read(data_path: str | list[str], data_suffix: str, do_shuffle: bool = False, **kwargs):
    # Normalize data_path to always be a list for unified processing
    if isinstance(data_path, str):
        data_path = [data_path]

    # Get all directories/files from all input paths
    data_paths = []
    for path in data_path:
        if os.path.isdir(path):
            data_paths.extend([
                p for p in glob.glob(os.path.join(path, "*")) if p.endswith(f".{data_suffix}") or os.path.isdir(p)
            ])
        elif os.path.isfile(path) and path.endswith(f".{data_suffix}"):
            data_paths.append(path)

    print_msg(f"Found {len(data_paths)} directories/files across {data_path=}")

    shuffle = FileShuffleConfig(seed=42) if do_shuffle else None
    if data_suffix == "jsonl" or data_suffix == "json":
        return ray.data.read_json(data_paths, shuffle=shuffle, **kwargs)
    elif data_suffix == "parquet":
        return ray.data.read_parquet(data_paths, shuffle=shuffle, **kwargs)
    elif data_suffix == "csv":
        return ray.data.read_csv(data_paths, shuffle=shuffle, **kwargs)
    else:
        raise ValueError(f"Unsupported data suffix: {data_suffix}. Supported suffixes are: jsonl, json, parquet, csv.")


def ray_data_write(
    dataset,
    output_path: str,
    data_suffix: str = "parquet",
    chunk_size: int = 1024 * 2,
    overwrite: bool = False,
    **kwargs,
):
    if os.path.exists(output_path):
        if overwrite:
            print_msg(f"Deleting existing output data at {output_path}", level="warning")
            shutil.rmtree(output_path)
        else:
            print_msg(f"Output path {output_path} already exists. Use overwrite=True to replace it.", level="error")

    filename_provider = FilenameProvider(data_suffix=data_suffix)
    if data_suffix == "jsonl" or data_suffix == "json":
        dataset.write_json(output_path, min_rows_per_file=chunk_size, filename_provider=filename_provider, **kwargs)
    elif data_suffix == "parquet":
        dataset.write_parquet(output_path, min_rows_per_file=chunk_size, filename_provider=filename_provider, **kwargs)
    elif data_suffix == "csv":
        dataset.write_csv(output_path, min_rows_per_file=chunk_size, filename_provider=filename_provider, **kwargs)
    else:
        raise ValueError(f"Unsupported data suffix: {data_suffix}. Supported suffixes are: jsonl, json, parquet, csv.")
