import itertools
import random
import uuid
from collections import Counter, defaultdict
from typing import Any

import numpy as np
import pandas as pd
import ray
import torch
from omegaconf import DictConfig
from ray.util import ActorPool
from torch.utils import data
from transformers.tokenization_utils import PreTrainedTokenizer

import verl.utils.torch_functional as verl_F
from runs.eval import construct_think_prompt
from src.utils import (
    ChatSystemPrompts,
    DataFileReader,
    SpecialTokens,
    SystemPrompts,
    custom_tokenize,
    print_msg,
    uuid_from_tokens,
)
from verl.utils.model import compute_position_id_with_mask


class IterableDataset(data.IterableDataset):
    def __init__(self, data_files: str | list[str], tokenizer, config, batch_size: int):
        self.config = config
        self.batch_size = batch_size
        self.seed = self.config.get("seed", 0)

        self.data_files = sorted(DataFileReader.read_file_paths(data_files, data_suffix="parquet"))
        num_actors = int(min(len(self.data_files), max(ray.available_resources().get("CPU") - 8, 1)))
        print_msg(f"Found {len(self.data_files)} data files, using {num_actors} Ray actors.")
        actors = [FileProcessor.remote(tokenizer, config) for _ in range(num_actors)]
        self.actor_pool = ActorPool(actors)

        self._state_dict = {"batched_yielded": 0, "epoch": 0}

    def state_dict(self):
        return self._state_dict

    def load_state_dict(self, state_dict: dict):
        self._state_dict.update(state_dict)

    def reset_state_dict(self):
        self._state_dict["batched_yielded"] = 0
        self._state_dict["epoch"] += 1

    def __iter__(self):
        old_batched_yielded = self._state_dict.get("batched_yielded", 0)
        data_files = self.data_files.copy()
        seed = self.seed + self._state_dict["epoch"]
        random.Random(seed).shuffle(data_files)
        file_args = [(file_path, seed) for file_path in data_files]
        self.reset_state_dict()

        batch = []
        for file_samples in self.actor_pool.map(lambda actor, args: actor.process_file.remote(*args), file_args):
            for sample in file_samples:
                batch.append(sample)

                if len(batch) == self.batch_size:
                    self._state_dict["batched_yielded"] += 1

                    # 只有当前batch数超过旧状态时才yield
                    if self._state_dict["batched_yielded"] > old_batched_yielded:
                        assert all(len(item) > 0 for item in batch)
                        yield self.collate_fn(batch)

                    batch = []

                if self._state_dict["batched_yielded"] >= len(self):
                    return

    def __len__(self):
        if not hasattr(self, "_total_rows"):
            self._total_rows = sum(len(pd.read_parquet(f, columns=[])) for f in self.data_files)
        return self._total_rows // self.batch_size

    @staticmethod
    def collate_fn(batch: list[dict]) -> dict:
        result = {}
        for key in batch[0].keys():
            if key in ["input_ids", "attention_mask", "position_ids"]:
                result[key] = torch.stack([torch.as_tensor(item[key], dtype=torch.long) for item in batch])
            else:
                result[key] = np.array([item[key] for item in batch], dtype=object)
        return result


@ray.remote
class FileProcessor:
    def __init__(self, tokenizer, config: dict):
        self.tokenizer = tokenizer
        self.config = config

        self.seed = self.config.get("seed", 42)
        self.retry_times = self.config.get("retry_times", 64)

        self.max_prompt_length = self.config.max_prompt_length
        self.max_response_length = self.config.max_response_length

        self.answer_start = self.tokenizer.encode(SpecialTokens.ANSWER_TOKEN_START, add_special_tokens=False)
        self.answer_end = self.tokenizer.encode(SpecialTokens.ANSWER_TOKEN_END, add_special_tokens=False)
        self.think_start = self.tokenizer.encode(SpecialTokens.THINK_TOKEN_START, add_special_tokens=False)
        self.think_end = self.tokenizer.encode(SpecialTokens.THINK_TOKEN_END, add_special_tokens=False)
        self.num_extra_tokens = (
            len(self.answer_start) + len(self.answer_end) + len(self.think_start) + len(self.think_end)
        )
        self.max_allow_length = self.max_prompt_length + self.max_response_length - self.num_extra_tokens

    def process_file(self, file_path: str, seed: int = 0) -> list[dict[str, Any]]:
        samples = []
        df = pd.read_parquet(file_path, engine="pyarrow")
        for _, row in df.iterrows():
            sample = self._process(row.to_dict())
            if sample is not None:
                samples.append(sample)
        random.Random(seed).shuffle(samples)
        return samples

    def _process(self, item: dict):
        suffix_tokens = self.tokenizer.encode(item["answer"], add_special_tokens=False)
        system_prompts = (
            ChatSystemPrompts
            if "instruct" in self.tokenizer.name_or_path.lower() or "it" in self.tokenizer.name_or_path.lower()
            else SystemPrompts
        )
        prior_think_prompt = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": system_prompts.PRIOR}, {"role": "user", "content": item["question"]}],
            add_generation_prompt=True,
            tokenize=False,
        )
        prior_think_tokens = custom_tokenize(prior_think_prompt, self.tokenizer) + self.think_start
        posterior_think_prompt = self.tokenizer.apply_chat_template(
            [
                {"role": "system", "content": system_prompts.POSTERIOR},
                {"role": "user", "content": item["question"]},
            ],
            add_generation_prompt=True,
            tokenize=False,
        )
        posterior_think_tokens = (
            custom_tokenize(posterior_think_prompt, self.tokenizer)
            + self.answer_start
            + suffix_tokens
            + self.answer_end
            + self.think_start
        )

        if (
            len(posterior_think_tokens) >= self.max_prompt_length
            or len(prior_think_tokens)
            + len(self.answer_start)
            + len(self.answer_end)
            + len(suffix_tokens)
            + len(self.think_start)
            >= self.max_prompt_length
        ):
            return None
        else:
            sample = {
                "prior_think_tokens": prior_think_tokens,
                "posterior_think_tokens": posterior_think_tokens,
                "suffix_tokens": suffix_tokens,
                "uid": uuid_from_tokens(posterior_think_tokens),
            }
            sample = self._build_sample(sample)
        return sample

    def _build_sample(self, sample: dict) -> dict:
        input_ids = torch.as_tensor(sample["posterior_think_tokens"], dtype=torch.long).unsqueeze(0)
        attention_mask = torch.ones_like(input_ids)
        input_ids, attention_mask = verl_F.postprocess_data(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=self.max_prompt_length,
            pad_token_id=self.tokenizer.pad_token_id,  # type: ignore
            left_pad=True,
        )
        position_ids = compute_position_id_with_mask(attention_mask)
        return {
            "input_ids": input_ids[0],
            "attention_mask": attention_mask[0],
            "position_ids": position_ids[0],
            **sample,
        }


class EvalDataset:
    def __init__(self, data_files: str | list[str], tokenizer: PreTrainedTokenizer, config: DictConfig):
        self.config = config

        self.valid_num_shots = config.get("valid_num_shots")
        self.max_valid_samples = config.get("max_valid_samples")

        self.tokenizer = tokenizer

        self.data = [
            {"uid": str(uuid.uuid4()), **item}
            for item in DataFileReader.iter_data_files(data_files, data_suffix="parquet")
        ]

        origin_counts = Counter(item["data_source"] for item in self.data)
        self.data = sorted(self.data, key=lambda x: x.get("uid", ""))

        if self.max_valid_samples is not None and len(self.data) > self.max_valid_samples:
            rng = random.Random(self.config.get("seed", 0))
            data_dict = defaultdict(list)
            for item in self.data:
                data_dict[item["data_source"]].append(item)

            for source_data in data_dict.values():
                rng.shuffle(source_data)

            self.data = []
            for source in itertools.cycle(data_dict.keys()):
                if len(self.data) == self.max_valid_samples:
                    break
                if data_dict[source]:
                    self.data.append(data_dict[source].pop(0))

            source_counts = dict(Counter(item["data_source"] for item in self.data))
            source_ratios = {k: v / origin_counts[k] for k, v in source_counts.items()}
            print_msg(f"Sampled data counts: {source_counts}")
            print_msg(f"Sampled data ratios: {source_ratios}")
        else:
            repeat_data = []
            for item in self.data:
                if item["data_source"] in ["aime24", "sat_math"]:  # @32
                    repeat_data.extend([item] * 31)
                elif item["data_source"] in ["gpqa", "aqua", "minerva_math", "math500"]:  # @4
                    repeat_data.extend([item] * 3)
                elif item["data_source"] != "mmlu_pro":  # @2
                    repeat_data.append(item)
            self.data.extend(repeat_data)

            print_msg(f"Total data samples before sampling: {len(self.data)}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row_dict: dict = self.data[idx]
        data_source = row_dict["data_source"]
        num_shots = self.valid_num_shots
        if isinstance(self.valid_num_shots, dict):
            num_shots = num_shots[data_source]

        raw_prompt = construct_think_prompt(row_dict, tokenizer=self.tokenizer)
        think_token_start = self.tokenizer.encode(SpecialTokens.THINK_TOKEN_START, add_special_tokens=False)
        input_ids = custom_tokenize(raw_prompt, self.tokenizer) + think_token_start
        input_ids = torch.as_tensor(input_ids, dtype=torch.long).unsqueeze(0)
        attention_mask = torch.ones_like(input_ids)

        input_ids, attention_mask = verl_F.postprocess_data(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=1024 * 128,
            pad_token_id=self.tokenizer.pad_token_id,
            truncation="error",
        )
        position_ids = compute_position_id_with_mask(attention_mask)
        row_dict["input_ids"] = input_ids[0]
        row_dict["attention_mask"] = attention_mask[0]
        row_dict["position_ids"] = position_ids[0]

        raw_prompt_ids = input_ids[0]
        row_dict["raw_prompt_ids"] = raw_prompt_ids

        return row_dict

    def __getstate__(self):
        state = self.__dict__.copy()
        if "data" in state:
            del state["data"]
        return state
