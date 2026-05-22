from collections import defaultdict
from typing import Callable, Optional

import torch
from torch.nn.utils.rnn import pad_sequence

from src.functional import numpy2tensors, pad2width
from src.utils import DataType, SpecialTokens
from verl.protocol import DataProto
from verl.utils.model import compute_position_id_with_mask


def build_sample(batch: DataProto, tokenizer, pad_width: int) -> dict:
    device = batch.batch.device
    pad_token_id = tokenizer.pad_token_id

    answer_token_start = torch.as_tensor(
        tokenizer.encode(SpecialTokens.ANSWER_TOKEN_START, add_special_tokens=False), dtype=torch.long, device=device
    )
    answer_token_end = torch.as_tensor(
        tokenizer.encode(SpecialTokens.ANSWER_TOKEN_END, add_special_tokens=False), dtype=torch.long, device=device
    )
    think_token_start = torch.as_tensor(
        tokenizer.encode(SpecialTokens.THINK_TOKEN_START, add_special_tokens=False), dtype=torch.long, device=device
    )
    response_mask = batch.batch["response_mask"]
    thought_tokens = [
        resp.masked_select(mask.bool()) for resp, mask in zip(batch.batch["responses"], response_mask, strict=True)
    ]
    suffix_tokens = numpy2tensors(batch.non_tensor_batch["suffix_tokens"], dtype=torch.long, device=device)  # answer
    prior_think_tokens = numpy2tensors(batch.non_tensor_batch["prior_think_tokens"], dtype=torch.long, device=device)
    posterior_think_tokens = numpy2tensors(
        batch.non_tensor_batch["posterior_think_tokens"], dtype=torch.long, device=device
    )

    samples = defaultdict(list)
    for prior, posterior, thought, answer in zip(
        prior_think_tokens, posterior_think_tokens, thought_tokens, suffix_tokens, strict=True
    ):
        assert len(thought) > 0
        # data_type == DataType.PRIOR
        input_ids = torch.cat([prior, thought, answer_token_start, answer, answer_token_end], dim=0)
        samples[f"{DataType.PRIOR_NAME}_input_ids"].append(input_ids)

        thought_start_idx = len(prior)  # 应该指向<think>
        samples[f"{DataType.PRIOR_NAME}_thought_start_idx"].append(thought_start_idx)
        thought_end_idx = thought_start_idx + len(thought)  # 应该指向</think>后一个token
        samples[f"{DataType.PRIOR_NAME}_thought_end_idx"].append(thought_end_idx)
        suffix_start_idx = thought_end_idx
        samples[f"{DataType.PRIOR_NAME}_suffix_start_idx"].append(suffix_start_idx)
        suffix_end_idx = (
            thought_end_idx + len(answer_token_start) + len(answer) + len(answer_token_end)
        )  # 应该指向</answer>后一个token
        samples[f"{DataType.PRIOR_NAME}_suffix_end_idx"].append(suffix_end_idx)

        # data_type == DataType.POSTERIOR
        input_ids = torch.cat([posterior, thought], dim=0)
        samples[f"{DataType.POSTERIOR_NAME}_input_ids"].append(input_ids)
        thought_start_idx = len(posterior)  # 应该指向<think>后一个token
        samples[f"{DataType.POSTERIOR_NAME}_thought_start_idx"].append(thought_start_idx)
        thought_end_idx = thought_start_idx + len(thought)  # 应该指向</think>后一个token
        samples[f"{DataType.POSTERIOR_NAME}_thought_end_idx"].append(thought_end_idx)
        suffix_end_idx = thought_start_idx - len(think_token_start)  # 应该指向</answer>后一个token
        samples[f"{DataType.POSTERIOR_NAME}_suffix_end_idx"].append(suffix_end_idx)
        suffix_start_idx = (
            suffix_end_idx - len(answer_token_end) - len(answer) - len(answer_token_start)
        )  # 应该指向<answer>，我们需要连<answer>一起生成
        samples[f"{DataType.POSTERIOR_NAME}_suffix_start_idx"].append(suffix_start_idx)

    for name in [DataType.PRIOR_NAME, DataType.POSTERIOR_NAME]:
        attention_masks = [
            torch.ones_like(ids, dtype=torch.long, device=device) for ids in samples[f"{name}_input_ids"]
        ]
        input_ids = pad_sequence(samples[f"{name}_input_ids"], batch_first=True, padding_value=pad_token_id)
        attention_masks = pad_sequence(attention_masks, batch_first=True, padding_value=0)
        assert input_ids.shape[-1] <= pad_width, f"{name}_input_ids: {input_ids.shape[-1]=} > {pad_width=}"
        samples[f"{name}_input_ids"] = pad2width(input_ids, width=pad_width, padding_value=pad_token_id)
        samples[f"{name}_attention_mask"] = pad2width(
            attention_masks, width=pad_width, padding_value=0, padding_side="right"
        )
        samples[f"{name}_position_ids"] = compute_position_id_with_mask(samples[f"{name}_attention_mask"])
    for k, v in samples.items():
        if isinstance(v, list):
            samples[k] = torch.as_tensor(v, dtype=torch.long, device=device)
    return samples


def compute_log_prob(
    compute_log_prob_fn: Callable,
    batch: dict,
    temperature: float = 1.0,
    calculate_entropy: bool = False,
    pad_width: Optional[int] = None,
):
    batch_inputs = defaultdict(list)
    for name in [DataType.PRIOR_NAME, DataType.POSTERIOR_NAME]:
        for key, value in batch.items():
            if key.startswith(name):
                batch_inputs[key.replace(f"{name}_", "")].append(value)
        batch_inputs["sample_type"].append(torch.full((len(value),), DataType.name2id(name), device=value.device))
    batch_inputs = {k: torch.cat(v, dim=0) for k, v in batch_inputs.items()}

    entropys, log_probs = compute_log_prob_fn(
        batch_inputs, calculate_entropy=calculate_entropy, temperature=temperature
    )
    assert log_probs.shape[-1] == batch_inputs["input_ids"].shape[-1] - 1, "Should not include last token"

    batch_outputs = defaultdict(list)
    for i, log_prob in enumerate(log_probs):
        thought_start_idx = batch_inputs["thought_start_idx"][i]
        thought_end_idx = batch_inputs["thought_end_idx"][i]
        suffix_start_idx = batch_inputs["suffix_start_idx"][i]
        suffix_end_idx = batch_inputs["suffix_end_idx"][i]
        masks = batch_inputs["attention_mask"][i][1:]

        sample_type = batch_inputs["sample_type"][i].item()
        name = DataType.id2name(sample_type)
        for key, value in batch_inputs.items():
            if key != "sample_type":
                batch_outputs[f"{name}_{key}"].append(value[i])

        if calculate_entropy:
            batch_outputs[f"{name}_thought_entropys"].append(entropys[i, thought_start_idx - 1 : thought_end_idx - 1])

        batch_outputs[f"{name}_thought_log_probs"].append(
            log_prob[thought_start_idx - 1 : thought_end_idx - 1]
        )  # 包含<think>预测下一个token以及以及不包含</think>预测下一个token
        batch_outputs[f"{name}_thought_masks"].append(masks[thought_start_idx - 1 : thought_end_idx - 1])
        assert log_prob[thought_start_idx - 1 : thought_end_idx - 1].shape[-1] > 0, (
            f"{thought_start_idx=} {thought_end_idx=} {sample_type=}"
        )
        assert masks[thought_start_idx - 1 : thought_end_idx - 1].sum() > 0

        batch_outputs[f"{name}_suffix_log_probs"].append(
            log_prob[suffix_start_idx - 1 : suffix_end_idx - 1]
        )  # 包括<answer>预测下一个token到不包含</answer>预测下一个token
        batch_outputs[f"{name}_suffix_masks"].append(masks[suffix_start_idx - 1 : suffix_end_idx - 1])

    batch_results = {}
    for key, value in batch_outputs.items():
        if "idx" in key:
            batch_results[key] = torch.stack(value)
        else:
            value = pad_sequence(value, batch_first=True, padding_side="right", padding_value=0)
            if pad_width is not None and "thought" in key:
                value = pad2width(value, width=pad_width)
            batch_results[key] = value
    return batch_results


@torch.compile
def compute_mix_log_probs(prior_log_probs: torch.Tensor, posterior_log_probs: torch.Tensor):
    """计算混合分布log概率: log(0.5*exp(p) + 0.5*exp(q))"""
    log_probs = torch.stack([prior_log_probs, posterior_log_probs], dim=-1)
    return torch.logsumexp(log_probs, dim=-1) - 0.69314718056  # ln(2)


@torch.compile
def distill_kl_penalty(
    mix_logprob: torch.FloatTensor,  # log p'(z) = log (p_φ(z|x) / 2 + q_ψ(z|x,y) / 2)
    prior_logprob: torch.FloatTensor,  # log p_φ(z|x)
    old_logprob: torch.FloatTensor,  # log p_φ_old(z|x) & log q_ψ_old(z|x,y)
    # 已经根据data_type select过了
    data_type: torch.Tensor,  # (batch_size,) 取值为DataType.PRIOR或DataType.POSTERIOR
    threshold: float = 20,  # 防止exp上溢的阈值
) -> torch.FloatTensor:
    """
    计算 KL(mix || prior) 其中 mix = 0.5*prior + 0.5*posterior
    使用Bregman控制变量修正提高数值稳定性
    支持使用累积概率表示序列依赖关系
    """
    # 计算old ratio，应用soft clip防止exp上溢
    old_log_ratio = mix_logprob - old_logprob
    if threshold is not None:
        # 只对上界做soft clip，防止exp(old_log_ratio)溢出
        excess = torch.relu(old_log_ratio - threshold)
        old_log_ratio = torch.where(old_log_ratio > threshold, threshold + torch.log1p(excess), old_log_ratio)

    old_ratio = torch.exp(old_log_ratio.float())
    prior_log_ratio = mix_logprob - prior_logprob  # 计算mix和prior的log ratio

    # 从先验采样: E_{p_φ_old}[p'(z) / p_φ_old * log(p'(z) / p_φ_old) - 无偏估计量] -> base_kl_term - bregman_correction
    # 从后验采样: E_{q_ψ_old}[p'/q_ψ_old * log(p'/p_φ) + 无偏估计量] -> base_kl_term + bregman_correction
    # 根据数据类型选择符号：prior用-1，posterior用+1
    sign = (1.0 - 2.0 * data_type.eq(DataType.PRIOR).float()).unsqueeze(-1)  # True->-1, False->+1
    return old_ratio * prior_log_ratio + sign * (old_ratio - 1)
