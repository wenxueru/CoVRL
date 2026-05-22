import random
from abc import abstractmethod
from collections import defaultdict
from typing import Optional

import ray
import torch
from math_verify import StringExtractionConfig, parse, verify
from tqdm import tqdm
from transformers.tokenization_utils import PreTrainedTokenizer

from src.functional import apply_pooling
from src.utils import DataType, SpecialTokens
from verl.protocol import DataProto
from verl.workers.reward_manager import NaiveRewardManager


def extract_and_decode_text(data_item, reward_fn_key, tokenizer):
    prompt_ids = data_item.batch["prompts"]
    prompt_length = prompt_ids.shape[-1]
    data_source = data_item.non_tensor_batch.get(reward_fn_key, "default")

    valid_prompt_length = data_item.batch["attention_mask"][:prompt_length].sum().long().item()
    valid_prompt_ids = prompt_ids[-valid_prompt_length:]

    response_ids = data_item.batch["responses"]
    valid_response_length = data_item.batch["attention_mask"][prompt_length:].sum().long().item()
    valid_response_ids = response_ids[:valid_response_length]

    # decode
    prompt_str = tokenizer.decode(valid_prompt_ids, skip_special_tokens=True)
    response_str = tokenizer.decode(valid_response_ids, skip_special_tokens=True)

    return {
        "prompt_str": prompt_str,
        "response_str": response_str,
        "valid_response_length": valid_response_length,
        "data_source": data_source,
    }


class DataItemProcessor:
    def __init__(self, tokenizer: PreTrainedTokenizer, reward_fn_key: str):
        self.tokenizer = tokenizer
        self.reward_fn_key = reward_fn_key

    @abstractmethod
    def __call__(self, index, data_item):
        pass


class BaseRewardManager(NaiveRewardManager):
    def __init__(self, *args, print_extra_info: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.print_extra_info = print_extra_info

    def _merge_results(self, data, all_results: list, return_dict: bool = False):
        """合并结果"""
        all_results.sort(key=lambda x: x["index"])
        reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
        reward_extra_info = defaultdict(list)

        # 处理所有结果
        for i, result in enumerate(all_results):
            idx = result["index"]
            reward_tensor[idx, result["valid_response_length"] - 1] = result["reward"]

            assert idx == i, f"Index mismatch: expected {i}, got {idx}"
            for key, value in result["score_dict"].items():
                reward_extra_info[key].append(value)

        # 打印样例
        if self.num_examine > 0:
            sample_results = random.sample(all_results, min(self.num_examine, len(all_results)))
            for result in sample_results:
                print("[prompt]", result["prompt_str"])
                print("[response]", result["response_str"])
                if self.print_extra_info:
                    for key, value in result["extra_info"].items():
                        print(f"[{key}] {value}")

        return {"reward_tensor": reward_tensor, "reward_extra_info": reward_extra_info} if return_dict else reward_tensor

    def __call__(self, data, return_dict=False):
        if "rm_scores" in data.batch:
            return {"reward_tensor": data.batch["rm_scores"]} if return_dict else data.batch["rm_scores"]
        all_results = []
        for idx in range(len(data)):
            result = self.processor(idx, data[idx])
            all_results.append(result)
        return self._merge_results(data, all_results, return_dict=return_dict)


class RewardManager(BaseRewardManager):
    def __init__(
        self,
        *args,
        score_strategy: str = "advantage",
        format_penalty: Optional[float] = None,
        baseline_name: Optional[float] = None,
        **kwargs,
    ):
        self.score_strategy = score_strategy
        self.format_penalty = format_penalty
        self.baseline_name = baseline_name
        super().__init__(*args, **kwargs)
        self.processor = self.create_processor()

    def create_processor(self):
        tokenizer = self.tokenizer
        reward_fn_key = self.reward_fn_key
        score_strategy = self.score_strategy
        format_penalty = self.format_penalty

        class RewardProcessor(DataItemProcessor):
            def __init__(self):
                super().__init__(tokenizer, reward_fn_key)
                self.score_strategy = score_strategy
                self.format_penalty = format_penalty

                if self.format_penalty is not None and "format" not in self.score_strategy:
                    assert self.format_penalty > 0

            def _compute_logprob_reward(self, data_item: DataProto):
                # 提取prior和baseline的log概率
                prior_suffix_old_log_probs = (
                    data_item.batch[f"{DataType.PRIOR_NAME}_suffix_old_log_probs"]
                    .masked_select(data_item.batch[f"{DataType.PRIOR_NAME}_suffix_masks"].bool())
                    .double()
                )

                baseline_name = DataType.POSTERIOR_NAME
                baseline_suffix_old_log_probs = (
                    data_item.batch[f"{baseline_name}_suffix_old_log_probs"]
                    .masked_select(data_item.batch[f"{baseline_name}_suffix_masks"].bool())
                    .double()
                )

                # 计算差异和基础统计信息
                suffix_old_log_probs_diff = prior_suffix_old_log_probs - baseline_suffix_old_log_probs
                score_dict = {"suffix_old_log_probs_diff": apply_pooling(suffix_old_log_probs_diff).item()}
                baseline_win_rate = suffix_old_log_probs_diff.gt(0).float()
                score_dict["baseline_win_rate"] = apply_pooling(baseline_win_rate).item()
                score_dict["baseline_win_rate/overall"] = suffix_old_log_probs_diff.sum().gt(0).float().item()

                if "logprob" in self.score_strategy:
                    pooling = "mean" if "sum" not in self.score_strategy else "sum"
                    logprob_score = apply_pooling(prior_suffix_old_log_probs, pooling=pooling).item()
                elif "prob" in self.score_strategy:
                    if "sum" in self.score_strategy:
                        logprob_score = torch.exp(apply_pooling(prior_suffix_old_log_probs, pooling="sum")).item()
                    else:
                        logprob_score = apply_pooling(torch.exp(prior_suffix_old_log_probs), pooling="mean").item()
                else:
                    raise NotImplementedError(f"Unknown score_strategy: {self.score_strategy}")

                score_dict["logprob_score"] = logprob_score
                score_dict["reward"] = logprob_score

                return score_dict

            def __call__(self, index, data_item):
                score_dict = self._compute_logprob_reward(data_item)
                reward = score_dict["reward"]
                extra_info = {"logprob_score": score_dict["logprob_score"]}

                text_info = extract_and_decode_text(data_item, self.reward_fn_key, self.tokenizer)

                # 处理format penalty
                if self.format_penalty is not None:
                    format_penalty = 0
                    if data_item.batch["format_error"]:
                        if "format" in self.score_strategy:
                            reward = self.format_penalty
                            format_penalty = self.format_penalty
                        else:
                            reward -= self.format_penalty
                            format_penalty = -self.format_penalty
                    score_dict["format_penalty"] = format_penalty
                    extra_info["format_penalty"] = format_penalty

                # 处理data type
                data_type = data_item.batch["data_type"]
                if data_type.eq(DataType.PRIOR):
                    score_dict = {f"{DataType.PRIOR_NAME}/{k}": v for k, v in score_dict.items()}
                    extra_info["data_type"] = DataType.PRIOR_NAME
                elif data_type.eq(DataType.POSTERIOR):
                    score_dict = {f"{DataType.POSTERIOR_NAME}/{k}": v for k, v in score_dict.items()}
                    extra_info["data_type"] = DataType.POSTERIOR_NAME
                else:
                    raise ValueError(f"Invalid data_type: {data_type}")

                extra_info["reward"] = reward
                return {
                    "reward": reward,
                    "score_dict": score_dict,
                    "extra_info": extra_info,
                    "index": index,
                    **text_info,
                }

        return RewardProcessor()


@ray.remote
class VerifyWorker:
    def __init__(self):
        self.mcp_config = StringExtractionConfig(strings=tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"))

    def verify_batch(self, batch_args):
        results = []
        for args in tqdm(batch_args, desc="Verifying", disable=False):
            idx, prompt_str, response_str, ground_truth, is_mcq, data_source, valid_response_length = args

            assert isinstance(ground_truth, list)

            if not is_mcq:
                assert len(ground_truth) == 1
                gold = parse(ground_truth[0])
                assert len(gold) > 0
            else:
                assert len(ground_truth) <= 2
                gold = parse(ground_truth[0], extraction_config=[self.mcp_config])
                assert len(gold) > 0
                if len(ground_truth) > 1:
                    assert len(ground_truth) == 2
                    if ground_truth[1].startswith("$") and ground_truth[1].endswith("$"):
                        content_gold = parse(ground_truth[1])
                        assert len(content_gold) > 0
                        gold.extend(content_gold)
                    else:
                        gold.append(ground_truth[1])

            # 格式检查和答案提取
            format = False
            answer = response_str
            if SpecialTokens.ANSWER_TOKEN_START in response_str and SpecialTokens.ANSWER_TOKEN_END in response_str:
                answer = response_str[
                    response_str.rfind(SpecialTokens.ANSWER_TOKEN_START)
                    + len(SpecialTokens.ANSWER_TOKEN_START) : response_str.rfind(SpecialTokens.ANSWER_TOKEN_END)
                ]
                format = True

            # 验证答案
            try:
                parsed = parse(answer)
                if is_mcq:
                    find_option = False
                    for option in "abcdefghijklmnopqrstuvwxyz":
                        if answer.lower().strip().startswith(f"({option})") or answer.lower().strip() == option:
                            parsed.append(option.lower())
                            find_option = True
                            break
                    if not find_option and format:
                        parsed.extend(parse(answer, extraction_config=[self.mcp_config]))
                    if len(parsed) == 0 and format:
                        if not (answer.startswith("$") and answer.endswith("$")):
                            parsed.extend(parse(f"${answer}$"))
                    if len(parsed) == 0:
                        parsed.append(answer)
                elif format:
                    if not (answer.startswith("$") and answer.endswith("$")):
                        parsed.extend(parse(f"${answer}$"))
                    if len(parsed) == 0:
                        parsed.append(answer)
                score = float(verify(gold, parsed))
                pred = str(parsed[0]) if parsed else "None"
            except:  # noqa: E722
                score, pred = 0.0, "None"

            score_dict = {
                "data_source": data_source,
                "acc": score,
                "format": format,
                "gold": [str(g) for g in gold],
                "pred": pred,
                "parsed": [str(p) for p in parsed],
            }
            result = {
                "reward": score,
                "score_dict": score_dict,
                "extra_info": score_dict,
                "index": idx,
                "prompt_str": prompt_str,
                "response_str": response_str,
                "valid_response_length": valid_response_length,
            }
            results.append(result)

        return results


class VerifyManager(BaseRewardManager):
    def __init__(self, *args, **kwargs):
        self.num_workers = max(int(ray.available_resources().get("CPU", 1) * 3 // 4), 1)
        self.chunk_size = 256
        super().__init__(*args, **kwargs)
        self.workers = [VerifyWorker.remote() for _ in range(self.num_workers)]

    def __call__(self, data, return_dict=False):
        if "rm_scores" in data.batch:
            return {"reward_tensor": data.batch["rm_scores"]} if return_dict else data.batch["rm_scores"]

        # 准备所有参数
        all_args = []
        for idx in range(len(data)):
            data_item = data[idx]
            text_info = extract_and_decode_text(data_item, self.reward_fn_key, self.tokenizer)

            all_args.append((
                idx,
                text_info["prompt_str"],
                text_info["response_str"],
                data_item.non_tensor_batch["ground_truth"],
                data_item.non_tensor_batch["is_mcq"],
                text_info["data_source"],
                text_info["valid_response_length"],
            ))

        chunks = [all_args[i : i + self.chunk_size] for i in range(0, len(all_args), self.chunk_size)]

        # 使用worker pool处理
        futures = []
        for i, chunk in enumerate(chunks):
            worker = self.workers[i % len(self.workers)]
            future = worker.verify_batch.remote(chunk)
            futures.append(future)

        # 获取结果
        all_results = []
        batch_results = ray.get(futures)
        for batch_result in batch_results:
            all_results.extend(batch_result)

        return self._merge_results(data, all_results, return_dict=return_dict)
