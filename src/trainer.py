import itertools
import queue
import threading
import uuid
from collections import defaultdict
from pprint import pprint
from typing import Any, Optional

import numpy as np
import tensordict
import torch
from omegaconf import OmegaConf, open_dict
from torchdata.stateful_dataloader import StatefulDataLoader
from tqdm import tqdm

from src.algos import build_sample, compute_log_prob
from src.dataset import EvalDataset, IterableDataset
from src.functional import select_tensors
from src.utils import DataType, SpecialTokens, print_msg
from verl import DataProto
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.trainer.ppo import ray_trainer
from verl.trainer.ppo.core_algos import agg_loss
from verl.trainer.ppo.metric_utils import (
    _compute_response_info,
    compute_data_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
    process_validation_metrics,
)
from verl.trainer.ppo.ray_trainer import compute_advantage, marked_timer
from verl.trainer.ppo.reward import compute_reward
from verl.utils.dataset.rl_dataset import collate_fn as default_collate_fn
from verl.utils.debug.metrics import calculate_debug_metrics
from verl.utils.metric import reduce_metrics
from verl.utils.tracking import Tracking


def compute_training_metrics(batch: DataProto, metrics: dict):
    if "critic/vf_explained_var" in metrics:
        metrics["critic/vf_explain"] = 1 - metrics["critic/vf_explained_var"]

    num_suffix_tokens = [len(tokens) for tokens in batch.non_tensor_batch["suffix_tokens"]]
    for suffix, func in [("mean", np.mean), ("max", np.max), ("min", np.min)]:
        metrics[f"prompt_length/num_suffix_tokens/{suffix}"] = func(num_suffix_tokens)

    response_info = _compute_response_info(batch)
    is_empty_response = batch.batch["is_empty_response"]
    not_originally_end = batch.batch["not_originally_end"]
    format_error = batch.batch["format_error"]
    response_length = response_info["response_length"]

    def compute_metrics(
        is_empty_response: torch.Tensor,
        not_originally_end: torch.Tensor,
        format_error: torch.Tensor,
        response_length: torch.Tensor,
    ):
        metrics = {
            "response_length/clip_ratio": torch.mean(not_originally_end.float()).detach().item(),
            "response_length/empty_ratio": torch.mean(is_empty_response.float()).detach().item(),
            "response_length/format_error_ratio": torch.mean(format_error.float()).detach().item(),
        }

        valid_response_length = response_length.masked_select(~(is_empty_response | not_originally_end))
        if valid_response_length.numel() > 0:
            metrics.update({
                "response_length/valid/mean": torch.mean(valid_response_length).detach().item(),
                "response_length/valid/min": torch.min(valid_response_length).detach().item(),
                "response_length/valid/max": torch.max(valid_response_length).detach().item(),
            })
        return metrics

    metrics.update(
        compute_metrics(
            is_empty_response=is_empty_response,
            not_originally_end=not_originally_end,
            response_length=response_length,
            format_error=format_error,
        )
    )

    for name in [DataType.PRIOR_NAME, DataType.POSTERIOR_NAME]:
        masks = batch.batch["data_type"].eq(DataType.name2id(name))
        if masks.any() and not masks.all():
            sub_metrics = compute_metrics(
                response_length=response_length.masked_select(masks),
                is_empty_response=is_empty_response.masked_select(masks),
                not_originally_end=not_originally_end.masked_select(masks),
                format_error=format_error.masked_select(masks),
            )
            metrics[f"critic/score/{name}"] = (
                batch.batch["token_level_scores"].sum(-1).masked_select(masks).mean().detach().item()
            )
            metrics.update({f"{k}/{name}": v for k, v in sub_metrics.items()})

    return metrics


class AsyncTracking(Tracking):
    def __init__(self, *args, max_queue_size: int = 64, **kwargs):
        super().__init__(*args, **kwargs)
        self.log_queue = queue.Queue(maxsize=max_queue_size)  # 限制队列大小
        self._running = True
        self._worker = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker.start()

    def log(self, data: dict[str, Any], step: int, backend: Optional[list[str]] = None):
        self.log_queue.put((data.copy(), step, backend))  # 当队列满时会阻塞等待

    def _worker_loop(self):
        while self._running:
            try:
                item = self.log_queue.get(timeout=1)
                if item is None:  # 退出信号
                    break
                data, step, backend = item
                super().log(data, step, backend)
                self.log_queue.task_done()
            except queue.Empty:
                continue

    def flush(self):
        if self.log_queue:
            self.log_queue.join()

    def __del__(self):
        self._running = False
        self.log_queue.put(None)
        self._worker.join(timeout=5)
        super().__del__()


class RayPPOTrainer(ray_trainer.RayPPOTrainer):
    def __init__(self, config, tokenizer, *args, **kwargs):
        stop = []  # Initialize all special tokens from SpecialTokens
        with open_dict(config.actor_rollout_ref.actor):
            attr_tokens = [
                (attr_name, special_token)
                for attr_name, special_token in SpecialTokens.__dict__.items()
                if not attr_name.startswith("_") and isinstance(special_token, str)
            ]
            for attr_name, special_token in attr_tokens:
                special_token = getattr(SpecialTokens, attr_name)
                attr_name = f"{attr_name}_IDS"
                encoded_tokens = tokenizer.encode(special_token, add_special_tokens=False)
                setattr(SpecialTokens, attr_name, encoded_tokens)
                print_msg(f"{special_token} is be set to {encoded_tokens}.")
                stop.append(special_token)

        with open_dict(config.actor_rollout_ref.rollout):
            print_msg(f"Rollout {stop=}")
            config.actor_rollout_ref.rollout.stop = stop
        super().__init__(config, tokenizer, *args, **kwargs)

    def _validate(self):
        data_source_lst = []
        reward_extra_infos_dict: dict[str, list] = defaultdict(list)

        # Lists to collect samples for the table
        sample_inputs = []
        sample_outputs = []
        sample_gts = []
        sample_scores = []
        sample_turns = []
        sample_uids = []

        for test_data in self.val_dataloader:
            test_batch = DataProto.from_single_dict(test_data)

            if "uid" not in test_batch.non_tensor_batch:
                test_batch.non_tensor_batch["uid"] = np.array(
                    [str(uuid.uuid4()) for _ in range(len(test_batch.batch))], dtype=object
                )

            # repeat test batch
            test_batch = test_batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.val_kwargs.n, interleave=True)

            # we only do validation on rule-based rm
            if self.config.reward_model.enable and test_batch[0].non_tensor_batch["reward_model"]["style"] == "model":
                return {}

            # Store original inputs
            input_ids = test_batch.batch["input_ids"]
            # TODO: Can we keep special tokens except for padding tokens?
            input_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in input_ids]
            sample_inputs.extend(input_texts)
            sample_uids.extend(test_batch.non_tensor_batch["uid"])

            ground_truths = [item.non_tensor_batch.get("ground_truth", None) for item in test_batch]
            sample_gts.extend(ground_truths)

            test_gen_batch = self._get_gen_batch(test_batch)
            test_gen_batch.meta_info = {
                "eos_token_id": self.tokenizer.eos_token_id,
                "pad_token_id": self.tokenizer.pad_token_id,
                "recompute_log_prob": False,
                "do_sample": self.config.actor_rollout_ref.rollout.val_kwargs.do_sample,
                "validate": True,
                "global_steps": self.global_steps,
            }
            print(f"test_gen_batch meta info: {test_gen_batch.meta_info}")

            # pad to be divisible by dp_size
            size_divisor = (
                self.actor_rollout_wg.world_size
                if not self.async_rollout_mode
                else self.config.actor_rollout_ref.rollout.agent.num_workers
            )
            test_gen_batch_padded, pad_size = pad_dataproto_to_divisor(test_gen_batch, size_divisor)
            if not self.async_rollout_mode:
                test_output_gen_batch_padded = self.actor_rollout_wg.generate_sequences(test_gen_batch_padded)
            else:
                test_output_gen_batch_padded = self.async_rollout_manager.generate_sequences(test_gen_batch_padded)

            # unpad
            test_output_gen_batch = unpad_dataproto(test_output_gen_batch_padded, pad_size=pad_size)

            print("validation generation end")

            # Store generated outputs
            output_ids = test_output_gen_batch.batch["responses"]
            output_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in output_ids]
            sample_outputs.extend(output_texts)

            test_batch = test_batch.union(test_output_gen_batch)
            test_batch.meta_info["validate"] = True

            # evaluate using reward_function
            if self.val_reward_fn is None:
                raise ValueError("val_reward_fn must be provided for validation.")
            result = self.val_reward_fn(test_batch, return_dict=True)
            reward_tensor = result["reward_tensor"]
            scores = reward_tensor.sum(-1).cpu().tolist()
            sample_scores.extend(scores)

            reward_extra_infos_dict["reward"].extend(scores)
            print(f"len reward_extra_infos_dict['reward']: {len(reward_extra_infos_dict['reward'])}")
            if "reward_extra_info" in result:
                for key, lst in result["reward_extra_info"].items():
                    reward_extra_infos_dict[key].extend(lst)
                    print(f"len reward_extra_infos_dict['{key}']: {len(reward_extra_infos_dict[key])}")

            # collect num_turns of each prompt
            if "__num_turns__" in test_batch.non_tensor_batch:
                sample_turns.append(test_batch.non_tensor_batch["__num_turns__"])

            data_source_lst.append(test_batch.non_tensor_batch.get("data_source", ["unknown"] * reward_tensor.shape[0]))

        self._maybe_log_val_generations(inputs=sample_inputs, outputs=sample_outputs, scores=sample_scores)

        # dump generations
        val_data_dir = self.config.trainer.get("validation_data_dir", None)
        if val_data_dir:
            self._dump_generations(
                inputs=sample_inputs,
                outputs=sample_outputs,
                gts=sample_gts,
                scores=sample_scores,
                reward_extra_infos_dict=reward_extra_infos_dict,
                dump_path=val_data_dir,
            )

        for key_info, lst in reward_extra_infos_dict.items():
            assert len(lst) == 0 or len(lst) == len(sample_scores), f"{key_info}: {len(lst)=}, {len(sample_scores)=}"

        data_sources = np.concatenate(data_source_lst, axis=0)
        data_src2var2metric2val = process_validation_metrics(
            data_sources,
            sample_uids,
            infos_dict={
                k: v for k, v in reward_extra_infos_dict.items() if not (isinstance(v[0], str) or isinstance(v[0], list))
            },
        )
        metric_dict = {}
        # 收集每个数据源的最大 acc/mean@N 值，用于计算 overall 平均
        acc_mean_max_values = []
        for data_source, var2metric2val in data_src2var2metric2val.items():
            # 跳过 overall，我们稍后单独处理
            if data_source == "overall":
                continue
            core_var = "acc" if "acc" in var2metric2val else "reward"
            for var_name, metric2val in var2metric2val.items():
                n_max = max([int(name.split("@")[-1].split("/")[0]) for name in metric2val.keys()])
                # 收集当前数据源的 acc/mean@N_max 值
                if var_name == "acc" and f"mean@{n_max}" in metric2val:
                    acc_mean_max_values.append(metric2val[f"mean@{n_max}"])
                for metric_name, metric_val in metric2val.items():
                    if (
                        (var_name == core_var)
                        and any(metric_name.startswith(pfx) for pfx in ["mean", "maj", "best"])
                        and (f"@{n_max}" in metric_name)
                    ):
                        metric_sec = "val-core"
                    else:
                        metric_sec = "val-aux"
                    pfx = f"{metric_sec}/{data_source}/{var_name}/{metric_name}"
                    metric_dict[pfx] = metric_val
        # 计算 overall/acc/mean 作为所有数据源最大 acc/mean@N 的平均值
        if acc_mean_max_values:
            overall_acc_mean = np.mean(acc_mean_max_values)
            metric_dict["val-core/overall/acc/mean"] = overall_acc_mean
        return metric_dict

    def _create_dataloader(self, train_dataset, val_dataset, collate_fn, train_sampler):
        """
        Creates the train and validation dataloaders.
        """
        assert train_sampler is None, "should not use train_sampler as we use iterable dataset"
        batch_size = self.config.data.get("gen_batch_size", self.config.data.train_batch_size)  # Prefer config value if set

        dataset_kwargs = {"config": self.config.data, "tokenizer": self.tokenizer}

        assert train_dataset is None
        self.train_dataset = IterableDataset(data_files=self.config.data.train_files, batch_size=batch_size, **dataset_kwargs)

        total_epochs = self.config.trainer.total_epochs
        self.total_training_steps = len(self.train_dataset) * total_epochs
        config_training_steps = self.config.trainer.total_training_steps
        if config_training_steps is not None:
            if config_training_steps > self.total_training_steps:
                print_msg(f"Set {config_training_steps=} and {total_epochs=}. But data insufficient.", level="WARN")
            else:
                self.total_training_steps = config_training_steps
        self.train_dataloader = StatefulDataLoader(dataset=self.train_dataset, collate_fn=None, batch_size=None, num_workers=0)
        print_msg(f"Total training steps: {self.total_training_steps}")

        assert val_dataset is None
        self.val_dataset = EvalDataset(data_files=self.config.data.val_files, **dataset_kwargs)
        self.val_dataloader = StatefulDataLoader(
            dataset=self.val_dataset,
            batch_size=len(self.val_dataset),
            shuffle=False,
            drop_last=False,
            collate_fn=default_collate_fn,
        )

        try:
            OmegaConf.set_struct(self.config, True)
            with open_dict(self.config):
                if OmegaConf.select(self.config, "actor_rollout_ref.actor.optim"):
                    self.config.actor_rollout_ref.actor.optim.total_training_steps = self.total_training_steps
                if OmegaConf.select(self.config, "critic.optim"):
                    self.config.critic.optim.total_training_steps = self.total_training_steps
        except Exception as e:
            print_msg(f"Could not set total_training_steps in config. Structure missing? Error: {e}", "error")

    def _dump_rollout(self, batch: DataProto, rollout_data_dir: str, reward_extra_infos_dict: dict, timing_raw: dict):
        # Log rollout generations if enabled
        with marked_timer("dump_rollout_generations", timing_raw):
            dump_contents = {
                "inputs": self.tokenizer.batch_decode(batch.batch["prompts"], skip_special_tokens=True),
                "outputs": self.tokenizer.batch_decode(batch.batch["responses"], skip_special_tokens=True),
                "scores": batch.batch["token_level_scores"].sum(-1).cpu().tolist(),
            }
            max_dump_rollout = self.config.trainer.get("max_dump_rollout", None)
            if max_dump_rollout is not None and len(batch.batch) > max_dump_rollout:
                print_msg(f"Dumping only the first {max_dump_rollout} rollout.")
                dump_contents = {k: v[:max_dump_rollout] for k, v in dump_contents.items()}
                reward_extra_infos_dict = {k: v[:max_dump_rollout] for k, v in reward_extra_infos_dict.items()}

            self._dump_generations(
                **dump_contents,
                reward_extra_infos_dict=reward_extra_infos_dict,
                dump_path=rollout_data_dir,
            )
        print_msg(f"Dump rollout generations take {timing_raw['dump_rollout_generations']:.2f} seconds")

    def compute_log_prob_wrapper(
        self, batch: tensordict.TensorDict, calculate_entropy: bool = True, temperature: Optional[float] = None
    ):
        temperature = temperature or self.config.actor_rollout_ref.rollout.temperature
        if "responses" not in batch and "input_ids" in batch:
            batch = {"responses": batch["input_ids"], **batch}
        batch = DataProto.from_single_dict(
            batch, meta_info={"temperature": temperature, "calculate_entropy": calculate_entropy}
        )
        outputs = self.actor_rollout_wg.compute_log_prob(batch)
        return outputs.batch["entropys"], outputs.batch["old_log_probs"]

    def compute_logprob_reward(self, batch: DataProto, timing_raw: dict):
        with marked_timer("old_log_prob", timing_raw):
            batch.batch.update(
                build_sample(
                    batch=batch,
                    tokenizer=self.tokenizer,
                    pad_width=self.config.actor_rollout_ref.rollout.prompt_length
                    + self.config.actor_rollout_ref.rollout.response_length,
                )
            )
            outputs = compute_log_prob(
                compute_log_prob_fn=self.compute_log_prob_wrapper,
                batch=batch.batch,
                temperature=self.config.actor_rollout_ref.rollout.temperature,
                calculate_entropy=True,
                pad_width=self.config.actor_rollout_ref.rollout.response_length,
            )
            batch.meta_info["temperature"] = self.config.actor_rollout_ref.rollout.temperature
            loss_agg_mode = self.config.actor_rollout_ref.actor.loss_agg_mode
            old_log_probs = outputs[f"{DataType.POSTERIOR_NAME}_thought_log_probs"]
            entropys = outputs[f"{DataType.POSTERIOR_NAME}_thought_entropys"]
            thought_masks = outputs[f"{DataType.POSTERIOR_NAME}_thought_masks"]

            data_type = batch.batch["data_type"]
            old_log_probs = select_tensors(
                outputs[f"{DataType.PRIOR_NAME}_thought_log_probs"], old_log_probs, selector=data_type
            )
            entropys = select_tensors(outputs[f"{DataType.PRIOR_NAME}_thought_entropys"], entropys, selector=data_type)
            thought_masks = outputs[f"{DataType.PRIOR_NAME}_thought_masks"] & thought_masks

            batch.batch["old_log_probs"] = old_log_probs

            for name in [DataType.PRIOR_NAME, DataType.POSTERIOR_NAME]:
                if f"{name}_thought_log_probs" in outputs:
                    batch.batch[f"{name}_suffix_old_log_probs"] = outputs[f"{name}_suffix_log_probs"]
                    batch.batch[f"{name}_suffix_masks"] = outputs[f"{name}_suffix_masks"]

            response_mask = batch.batch["response_mask"]
            assert torch.equal(thought_masks, response_mask), (
                f"{thought_masks.sum(-1)=}\n"
                f"{response_mask.sum(-1)=}\n"
                f"{(thought_masks.sum(-1) - response_mask.sum(-1))=}\n"
                f"{thought_masks.ne(response_mask).nonzero()=}"
            )
            entropy_agg = agg_loss(loss_mat=entropys, loss_mask=thought_masks, loss_agg_mode=loss_agg_mode)
            metrics = {"actor/entropy": entropy_agg.detach().item()}

            for id in [DataType.POSTERIOR, DataType.PRIOR]:
                mask = thought_masks & data_type.eq(id).unsqueeze(-1)
                if mask.any():
                    metrics[f"actor/entropy/{DataType.id2name(id)}"] = (
                        agg_loss(loss_mat=entropys, loss_mask=mask, loss_agg_mode=loss_agg_mode).detach().item()
                    )

            if "rollout_log_probs" in batch.batch.keys():
                metrics.update(calculate_debug_metrics(batch))
        print_msg(f"Compute union old log prob take {timing_raw['old_log_prob']:.2f} seconds")

        with marked_timer("reward", timing_raw):
            reward_tensor, reward_extra_infos_dict = compute_reward(batch, self.reward_fn)
            if reward_extra_infos_dict:
                for k, v in reward_extra_infos_dict.items():
                    for suffix, func in [("mean", np.mean), ("max", np.max), ("min", np.min)]:
                        if isinstance(v[0], list):
                            v = list(itertools.chain(*v))
                        metrics[f"reward/{k}/{suffix}"] = func(v).item()
            batch.batch["token_level_scores"] = reward_tensor
            batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]
            for name in [DataType.PRIOR_NAME, DataType.POSTERIOR_NAME]:
                if f"{name}_thought_log_probs" in outputs:
                    batch.batch.pop(f"{name}_suffix_old_log_probs")
                    batch.batch.pop(f"{name}_suffix_masks")
        print_msg(f"Compute reward take {timing_raw['reward']:.2f} seconds")

        return batch, reward_extra_infos_dict, metrics, timing_raw

    def fit(self):
        """
        The training loop of PPO.
        The driver process only need to call the compute functions of the worker group through RPC
        to construct the PPO dataflow.
        The light-weight advantage computation is done on the driver process.
        """

        logger = AsyncTracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0

        # load checkpoint before doing anything
        self._load_checkpoint()

        # perform validation before training
        # currently, we only support validation using the reward_function.
        if self.val_reward_fn is not None and (self.config.trainer.get("val_before_train", True)):
            val_metrics = self._validate()
            assert val_metrics, f"{val_metrics=}"
            pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        # add tqdm
        progress_bar = tqdm(
            total=self.total_training_steps,
            initial=self.global_steps,
            desc=f"Epoch 0/{self.config.trainer.total_epochs}",
        )

        # we start from step 1
        self.global_steps += 1
        last_val_metrics = None

        for epoch in range(self.config.trainer.total_epochs):
            progress_bar.set_description(f"Epoch {epoch + 1}/{self.config.trainer.total_epochs}")
            for batch_dict in self.train_dataloader:
                metrics, timing_raw = {}, {}
                batch: DataProto = DataProto.from_single_dict(batch_dict)

                with marked_timer("step", timing_raw):
                    # generate a batch
                    with marked_timer("gen", timing_raw):
                        pop_keys = {
                            "batch_keys": ["input_ids", "attention_mask", "position_ids"],
                            "non_tensor_batch_keys": [
                                f"{DataType.PRIOR_NAME}_think_tokens",
                                f"{DataType.POSTERIOR_NAME}_think_tokens",
                            ],
                        }

                        gen_batch = batch.pop(**pop_keys)
                        gen_batch = gen_batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)
                        gen_batch_output = self.actor_rollout_wg.generate_sequences(gen_batch)
                        timing_raw.update(gen_batch_output.meta_info["timing"])
                        gen_batch_output.meta_info.pop("timing", None)
                    print_msg(f"Generated batch take {timing_raw['gen']:.2f} seconds")

                    # repeat to align with repeated responses in rollout
                    batch = batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)
                    batch = batch.union(gen_batch_output)

                    # Balance the number of valid tokens across DP ranks.
                    # NOTE: This usually changes the order of data in the `batch`,
                    # which won't affect the advantage calculation (since it's based on uid),
                    # but might affect the loss calculation (due to the change of mini-batching).
                    # TODO: Decouple the DP balancing and mini-batching.
                    if self.config.trainer.balance_batch:
                        self._balance_batch(batch, metrics=metrics)

                    batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()

                    outputs, reward_extra_infos_dict, output_metrics, output_timing = self.compute_logprob_reward(
                        batch, timing_raw=timing_raw
                    )
                    metrics.update(output_metrics)
                    timing_raw.update(output_timing)
                    batch = batch.union(outputs)

                    with marked_timer("adv", timing_raw):
                        # compute advantages, executed on the driver process
                        norm_adv_by_std_in_grpo = self.config.algorithm.get(
                            "norm_adv_by_std_in_grpo", True
                        )  # GRPO adv normalization factor
                        batch = compute_advantage(
                            batch,
                            adv_estimator=self.config.algorithm.adv_estimator,
                            gamma=self.config.algorithm.gamma,
                            lam=self.config.algorithm.lam,
                            num_repeat=self.config.actor_rollout_ref.rollout.n,
                            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                            config=self.config.algorithm,
                        )
                    print_msg(f"Compute advantage take {timing_raw['adv']:.2f} seconds")

                    # validate
                    is_last_step = self.global_steps >= self.total_training_steps

                    # implement critic warmup
                    if self.config.trainer.critic_warmup < self.global_steps:
                        # update actor
                        with marked_timer("update_actor", timing_raw):
                            actor_output = self.actor_rollout_wg.update_actor(batch)
                        print_msg(f"Update actor take {timing_raw['update_actor']:.2f} seconds")
                        actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                        metrics.update(actor_output_metrics)

                        rollout_data_dir = self.config.trainer.get("rollout_data_dir", None)
                        if rollout_data_dir:
                            self._dump_rollout(
                                batch=batch,
                                rollout_data_dir=rollout_data_dir,
                                reward_extra_infos_dict=reward_extra_infos_dict,
                                timing_raw=timing_raw,
                            )

                        if (
                            self.val_reward_fn is not None
                            and self.config.trainer.test_freq > 0
                            and (is_last_step or self.global_steps % self.config.trainer.test_freq == 0)
                        ):
                            with marked_timer("testing", timing_raw):
                                val_metrics: dict = self._validate()
                                if is_last_step:
                                    last_val_metrics = val_metrics
                            print_msg(f"Testing take {timing_raw['testing']:.2f} seconds")
                            metrics.update(val_metrics)

                    if self.config.trainer.save_freq > 0 and (
                        is_last_step or self.global_steps % self.config.trainer.save_freq == 0
                    ):
                        with marked_timer("save_checkpoint", timing_raw):
                            self._save_checkpoint()
                        print_msg(f"Save checkpoint take {timing_raw['save_checkpoint']:.2f} seconds")
                print_msg(f"One step take {timing_raw['step']:.2f} seconds")

                # training metrics
                metrics.update({"training/global_step": self.global_steps, "training/epoch": epoch})
                # collect metrics
                metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                metrics.update(compute_training_metrics(batch=batch, metrics=metrics))
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                # TODO: implement actual tflpo and theoretical tflpo
                n_gpus = self.resource_pool_manager.get_n_gpus()
                metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))

                # TODO: make a canonical logger that supports various backend
                for k, v in metrics.items():
                    if (isinstance(v, torch.Tensor) and v.numel() == 1) or (isinstance(v, np.ndarray) and v.size == 1):
                        metrics[k] = v.item()
                logger.log(data=metrics, step=self.global_steps)

                if is_last_step:
                    pprint(f"Final validation metrics: {last_val_metrics}")
                    progress_bar.close()
                    return

                progress_bar.update(1)
                self.global_steps += 1

        if last_val_metrics is None:
            with marked_timer("testing", timing_raw):
                last_val_metrics = self._validate()
            metrics.update(last_val_metrics)
            print_msg(f"Testing take {timing_raw['testing']:.2f} seconds")

            for k, v in metrics.items():
                if (isinstance(v, torch.Tensor) and v.numel() == 1) or (isinstance(v, np.ndarray) and v.size == 1):
                    metrics[k] = v.item()
            logger.log(data=metrics, step=self.global_steps)

            with marked_timer("save_checkpoint", timing_raw):
                self._save_checkpoint()
            print_msg(f"Save checkpoint take {timing_raw['save_checkpoint']:.2f} seconds")

            pprint(f"Final validation metrics: {last_val_metrics}")
            progress_bar.close()
