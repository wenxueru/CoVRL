import asyncio
import logging
import os
from collections import defaultdict

import torch
from omegaconf import OmegaConf, open_dict
from tensordict import TensorDict

from src.algos import compute_log_prob, compute_mix_log_probs, distill_kl_penalty
from src.functional import numpy2tensor, numpy2tensors, select_tensors
from src.utils import DataType, SpecialTokens, generator_from_tokens
from verl import DataProto
from verl.single_controller.base.decorator import Dispatch, make_nd_compute_dataproto_dispatch_fn, register
from verl.trainer.ppo.core_algos import agg_loss, get_policy_loss_fn
from verl.utils.checkpoint.fsdp_checkpoint_manager import FSDPCheckpointManager
from verl.utils.config import omega_conf_to_dataclass
from verl.utils.debug import GPUMemoryLogger, log_gpu_memory_usage
from verl.utils.device import get_device_id, get_torch_device
from verl.utils.flops_counter import FlopsCounter
from verl.utils.fs import copy_to_local
from verl.utils.fsdp_utils import fsdp_version, offload_fsdp_model_to_cpu, offload_fsdp_optimizer
from verl.utils.import_utils import import_external_libs
from verl.utils.model import compute_position_id_with_mask
from verl.utils.profiler import DistProfiler, simple_timer
from verl.utils.profiler.performance import reduce_timing, topk_reduce_ratio_min_max
from verl.utils.seqlen_balancing import rearrange_micro_batches
from verl.workers import actor, fsdp_workers
from verl.workers.config.engine import FSDPEngineConfig

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


class ActorRolloutRefWorker(fsdp_workers.ActorRolloutRefWorker):
    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        # This is used to import external_lib into the huggingface systems
        import_external_libs(self.config.model.get("external_lib", None))

        override_model_config = OmegaConf.to_container(OmegaConf.create(self.config.model.get("override_config", {})))
        use_remove_padding = self.config.model.get("use_remove_padding", False)
        use_shm = self.config.model.get("use_shm", False)
        use_fused_kernels = self.config.model.get("use_fused_kernels", False)

        if self._is_actor or self._is_rollout:
            # we need the model for actor and rollout
            if self._is_actor:
                optim_config = self.config.actor.optim
                fsdp_config = omega_conf_to_dataclass(self.config.actor.fsdp_config)
            else:
                optim_config = None
                fsdp_config = FSDPEngineConfig()

            local_path = copy_to_local(self.config.model.path, use_shm=use_shm)
            (
                self.actor_module_fsdp,
                self.actor_optimizer,
                self.actor_lr_scheduler,
                self.actor_model_config,
            ) = self._build_model_optimizer(
                model_path=local_path,
                fsdp_config=fsdp_config,
                optim_config=optim_config,
                override_model_config=override_model_config,
                use_remove_padding=use_remove_padding,
                use_fused_kernels=use_fused_kernels,
                enable_gradient_checkpointing=self.config.model.get("enable_gradient_checkpointing", False),
                trust_remote_code=self.config.model.get("trust_remote_code", False),
                use_liger=self.config.model.get("use_liger", False),
                role="actor",
                enable_activation_offload=self.config.model.get("enable_activation_offload", False),
            )

            # get the original unwrapped module
            if fsdp_version(self.actor_module_fsdp) == 1:
                self.actor_module = self.actor_module_fsdp._fsdp_wrapped_module

            if self._is_offload_param:
                offload_fsdp_model_to_cpu(self.actor_module_fsdp)
                log_gpu_memory_usage("After offload actor model during init", logger=logger)

            if self._is_offload_optimizer:
                offload_fsdp_optimizer(optimizer=self.actor_optimizer)
                log_gpu_memory_usage("After offload actor optimizer during init", logger=logger)

        if self._is_actor:
            actor_cfg = omega_conf_to_dataclass(self.config.actor)
            self.actor = DataParallelPPOActor(
                config=actor_cfg, actor_module=self.actor_module_fsdp, actor_optimizer=self.actor_optimizer
            )

        if self._is_rollout:
            self._build_rollout(trust_remote_code=self.config.model.get("trust_remote_code", False))

        if self._is_ref:
            ref_model_path = self.config.model.path
            ref_model = self.config.ref.get("model", None)
            if ref_model is not None:
                ref_model_path = ref_model.get("path", self.config.model.path)

            if self.rank == 0:
                print("reference model:", ref_model_path)
            local_path = copy_to_local(ref_model_path, use_shm=use_shm)
            self.ref_module_fsdp = self._build_model_optimizer(
                model_path=local_path,
                fsdp_config=omega_conf_to_dataclass(self.config.ref.fsdp_config),
                optim_config=None,
                override_model_config=override_model_config,
                use_remove_padding=use_remove_padding,
                use_fused_kernels=use_fused_kernels,
                trust_remote_code=self.config.model.get("trust_remote_code", False),
                use_liger=self.config.model.get("use_liger", False),
                role="ref",
            )[0]
            OmegaConf.set_struct(self.config.ref, True)
            with open_dict(self.config.ref):
                self.config.ref.use_remove_padding = use_remove_padding
                self.config.ref.use_fused_kernels = use_fused_kernels
            self.ref_policy = DataParallelPPOActor(config=self.config.ref, actor_module=self.ref_module_fsdp)

        if self._is_actor:
            self.flops_counter = FlopsCounter(self.actor_model_config)
            self.checkpoint_manager = FSDPCheckpointManager(
                model=self.actor_module_fsdp,
                optimizer=self.actor.actor_optimizer,
                lr_scheduler=self.actor_lr_scheduler,
                processing_class=self.processor if self.processor is not None else self.tokenizer,
                checkpoint_config=self.config.actor.checkpoint,
            )

        if not self._is_actor and self._is_rollout:
            # If ActorRolloutRefWorker is initialized as a standalone rollout,
            # create a checkpoint manager for FSDP model to allow loading FSDP checkpoints for rollout.

            checkpoint_contents = OmegaConf.create({"load_contents": ["model"], "save_contents": []})
            self.checkpoint_manager = FSDPCheckpointManager(
                model=self.actor_module_fsdp,
                optimizer=None,
                lr_scheduler=None,
                processing_class=self.processor if self.processor is not None else self.tokenizer,
                checkpoint_config=checkpoint_contents,
            )

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="rollout"))
    @DistProfiler.annotate(color="red", role="rollout_generate")
    def generate_sequences(self, prompts: DataProto):
        # Support all hardwares
        assert self._is_rollout
        prompts = prompts.to(get_device_id())

        meta_info = {
            "eos_token_id": self.model_config.generation_config.eos_token_id
            if self.model_config.generation_config.eos_token_id is not None
            else self.model_config.tokenizer.eos_token_id,
            "pad_token_id": self.model_config.generation_config.pad_token_id
            if self.model_config.generation_config.pad_token_id is not None
            else self.model_config.tokenizer.pad_token_id,
        }
        if isinstance(meta_info["eos_token_id"], list):
            assert self.tokenizer.eos_token_id in meta_info["eos_token_id"]
        else:
            assert self.tokenizer.eos_token_id == meta_info["eos_token_id"]
        assert self.tokenizer.pad_token_id == meta_info["pad_token_id"]
        prompts.meta_info.update(meta_info)

        timing_generate = {}
        if self._is_actor:  # For rollout only, we do not switch context.
            loop = asyncio.get_event_loop()
            loop.run_until_complete(self.rollout_mode())
            log_gpu_memory_usage("After switch to rollout mode", logger=logger)

        with simple_timer("generate_sequences", timing_generate):
            # 根据validate字段决定使用哪种生成方式
            if not prompts.meta_info.get("validate", False):
                output = self._hybrid_generate(prompts)  # 使用hybrid生成方式
            else:  # 专门设置stop
                output = self._validate_generate(prompts)

        if self._is_actor:
            loop.run_until_complete(self.trainer_mode())
            log_gpu_memory_usage("After switch to trainer mode", logger=logger)

        # We calculate the average timing across all ranks
        # to make sure meta_info["timing"] is the same
        timing_generate_topk_ratio, timing_generate_min, timing_generate_max = topk_reduce_ratio_min_max(
            timing_generate["generate_sequences"]
        )
        timing_generate = reduce_timing(timing_generate)
        timing_generate.update({
            "generation_timing/max": timing_generate_max,
            "generation_timing/min": timing_generate_min,
            "generation_timing/topk_ratio": timing_generate_topk_ratio,
        })
        output.meta_info["timing"] = timing_generate
        output = output.to("cpu")

        # clear kv cache
        get_torch_device().empty_cache()
        return output

    def _hybrid_generate(self, prompts: DataProto) -> DataProto:
        device = prompts.batch["input_ids"].device
        prior_posterior_ratio = self.config.rollout.get("prior_posterior_ratio", 0.5)
        pad_token_id = prompts.meta_info["pad_token_id"]
        batch_size = len(prompts.batch["input_ids"])
        meta_info = prompts.meta_info

        generator = generator_from_tokens(prompts.batch["input_ids"].flatten().tolist(), meta_info.get("seed", 42))
        prior_tokens = numpy2tensors(prompts.non_tensor_batch["prior_think_tokens"], dtype=torch.long, device=device)
        posterior_tokens = numpy2tensors(prompts.non_tensor_batch["posterior_think_tokens"], dtype=torch.long, device=device)
        random_values = torch.rand(batch_size, generator=generator, device=device)

        data_type = torch.where(random_values < prior_posterior_ratio, DataType.PRIOR, DataType.POSTERIOR).to(device)
        gen_input_ids = [
            prior if dt == DataType.PRIOR else posterior
            for dt, prior, posterior in zip(data_type, prior_tokens, posterior_tokens, strict=True)
        ]
        gen_input_ids = numpy2tensor(
            gen_input_ids,
            padding_width=self.config.rollout.prompt_length,
            padding_value=pad_token_id,
            batch_first=True,
            padding_side="left",
        )

        gen_attention_mask = (gen_input_ids != pad_token_id).long()
        gen_prompts = DataProto.from_dict(
            tensors={
                "input_ids": gen_input_ids,
                "attention_mask": gen_attention_mask,
                "position_ids": compute_position_id_with_mask(gen_attention_mask),
            },
            meta_info=meta_info,
        )

        output = self.rollout.generate_sequences(prompts=gen_prompts)
        batch = output.batch
        responses = batch["responses"]

        think_token_end = SpecialTokens.THINK_TOKEN_END
        think_token_end_ids = self.tokenizer.encode(think_token_end, add_special_tokens=False)
        num_end_tokens = len(think_token_end_ids)
        padding_width = responses.shape[-1]

        response_mask = batch["attention_mask"][:, batch["prompts"].shape[1] :]
        responses_unpad = [resp.masked_select(mask.bool()) for resp, mask in zip(responses, response_mask, strict=True)]
        response_strs = [self.tokenizer.decode(resp, skip_special_tokens=True) for resp in responses_unpad]

        not_originally_end, is_empty_response, response_tokens = [], [], []
        for response, response_str in zip(responses_unpad, response_strs, strict=True):
            think_end_idx = response_str.rfind(think_token_end)
            if think_end_idx == -1:
                not_originally_end.append(True)
                res_tokens = response.cpu().tolist()
                is_empty = len(res_tokens) <= 0 or response_str.strip() == ""
                if len(res_tokens) == 0:
                    res_tokens = think_token_end_ids
            else:
                not_originally_end.append(False)
                res_tokens = self.tokenizer.encode(response_str[:think_end_idx], add_special_tokens=False)
                is_empty = len(res_tokens) <= 0 or self.tokenizer.decode(res_tokens).strip() == ""
                max_allowed = padding_width - num_end_tokens
                if len(res_tokens) > max_allowed:
                    res_tokens = res_tokens[:max_allowed]
                res_tokens += think_token_end_ids

            is_empty_response.append(is_empty)
            response_tokens.append(res_tokens)

        responses = numpy2tensor(
            response_tokens,
            dtype=torch.long,
            device=device,
            padding_value=pad_token_id,
            padding_width=padding_width,
            padding_side="right",
        )
        response_mask = [[1 for _ in token] for token in response_tokens]
        response_mask = numpy2tensor(
            response_mask,
            dtype=torch.long,
            device=device,
            padding_width=padding_width,
            padding_value=0,
            padding_side="right",
        )
        assert response_mask.sum(dim=-1).gt(0).all(), f"{response_mask.sum(dim=-1)=}"
        batch["responses"] = responses
        batch["response_mask"] = response_mask

        not_originally_end = torch.tensor(not_originally_end, dtype=torch.bool, device=device)
        is_empty_response = torch.tensor(is_empty_response, dtype=torch.bool, device=device)

        batch["not_originally_end"] = not_originally_end
        batch["is_empty_response"] = is_empty_response
        batch["format_error"] = not_originally_end | is_empty_response

        batch["input_ids"] = torch.cat([batch["prompts"].to(responses.device), responses], dim=1)
        prompt_masks = batch["attention_mask"][:, : batch["prompts"].shape[1]]
        batch["attention_mask"] = torch.cat([prompt_masks.to(response_mask.device), response_mask], dim=-1)
        batch["position_ids"] = compute_position_id_with_mask(batch["attention_mask"])

        batch["data_type"] = data_type
        output.batch = batch
        output.non_tensor_batch = prompts.non_tensor_batch
        output.meta_info = meta_info
        return output

    def _validate_generate(self, prompts: DataProto) -> DataProto:
        gen_kwargs = {k: v for k, v in self.config.rollout.val_kwargs.items() if k not in {"do_sample", "_target_"}}
        gen_kwargs["stop"] = SpecialTokens.ANSWER_TOKEN_END
        # NOTE: 以下设置使得gen_kwargs生效
        prompts.meta_info["validate"] = False
        prompts.meta_info["do_sample"] = True
        return self.rollout.generate_sequences(prompts=prompts, **gen_kwargs)


class DataParallelPPOActor(actor.DataParallelPPOActor):
    def _compute_nll_loss(self, micro_batch: TensorDict, loss_agg_mode: str, compact_filtering: bool = True):
        metrics, nll_losses = {}, []
        format_error = micro_batch["format_error"]
        log_probs = micro_batch[f"{DataType.PRIOR_NAME}_suffix_log_probs"]
        masks = micro_batch[f"{DataType.PRIOR_NAME}_suffix_masks"]
        assert log_probs.shape == masks.shape
        masks = masks & micro_batch["advantages"].sum(-1, keepdim=True).gt(0)
        if compact_filtering:
            masks = masks.bool() & ~format_error.bool().unsqueeze(-1)

        if masks.any():
            loss = -agg_loss(loss_mat=log_probs, loss_mask=masks, loss_agg_mode=loss_agg_mode)
            metrics["actor/nll_loss"] = loss.detach().item()
            nll_losses.append(loss)

        nll_loss = torch.tensor(0.0, device=log_probs.device) if len(nll_losses) == 0 else sum(nll_losses)
        metrics["actor/nll_loss"] = 0 if len(nll_losses) == 0 else (nll_loss / len(nll_losses)).detach().item()
        return nll_loss, metrics

    def _compute_distill_kl_loss(
        self,
        mix_log_probs: torch.Tensor,
        prior_thought_log_probs: torch.Tensor,
        posterior_thought_log_probs: torch.Tensor,
        thought_masks: torch.Tensor,
        data_type: torch.Tensor,
        loss_agg_mode: str,
    ):
        old_log_probs = select_tensors(prior_thought_log_probs, posterior_thought_log_probs, selector=data_type)
        distill_kld = distill_kl_penalty(
            mix_logprob=mix_log_probs,
            prior_logprob=prior_thought_log_probs,
            old_logprob=old_log_probs,
            data_type=data_type,
        )

        metrics = {}
        distill_kl_loss = agg_loss(loss_mat=distill_kld, loss_mask=thought_masks, loss_agg_mode=loss_agg_mode)
        metrics["actor/distill_kl_loss"] = distill_kl_loss.detach().item()
        return distill_kl_loss, metrics

    def _forward_micro_batch_wrapper(self, micro_batch, temperature, calculate_entropy=False):
        micro_batch["responses"] = micro_batch["input_ids"]
        return self._forward_micro_batch(micro_batch, temperature=temperature, calculate_entropy=calculate_entropy)

    @GPUMemoryLogger(role="dp actor", logger=logger)
    def update_policy(self, data: DataProto):
        # make sure we are in training mode
        self.actor_module.train()

        loss_agg_mode = self.config.loss_agg_mode
        distill_kl_loss_coef = self.config.distill_kl_loss_coef
        nll_loss_coef = self.config.nll_loss_coef
        compact_filtering = self.config.compact_filtering

        device = get_device_id()
        metrics = defaultdict(list)
        dataloader = data.chunk(len(data) // self.config.ppo_mini_batch_size)
        for _ in range(self.config.ppo_epochs):
            for _, mini_data in enumerate(dataloader):
                mini_batch = mini_data.batch

                # split batch into micro_batches
                if self.config.use_dynamic_bsz:
                    max_token_len = self.config.ppo_max_token_len_per_gpu * self.ulysses_sequence_parallel_size
                    micro_batches, _ = rearrange_micro_batches(batch=mini_batch, max_token_len=max_token_len)
                else:
                    self.gradient_accumulation = self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu
                    micro_batches = mini_batch.split(self.config.ppo_micro_batch_size_per_gpu)

                self.actor_optimizer.zero_grad()
                for _, micro_batch in enumerate(micro_batches):
                    micro_batch = micro_batch.to(device)

                    outputs = compute_log_prob(
                        compute_log_prob_fn=self._forward_micro_batch_wrapper,
                        batch=micro_batch,
                        temperature=data.meta_info["temperature"],
                        calculate_entropy=False,
                        pad_width=micro_batch["advantages"].shape[-1],
                    )
                    micro_batch.update(outputs)

                    prior_thought_log_probs = micro_batch[f"{DataType.PRIOR_NAME}_thought_log_probs"]
                    posterior_thought_log_probs = micro_batch[f"{DataType.POSTERIOR_NAME}_thought_log_probs"]
                    thought_masks = (
                        micro_batch[f"{DataType.PRIOR_NAME}_thought_masks"]
                        & micro_batch[f"{DataType.POSTERIOR_NAME}_thought_masks"]
                    )

                    # Compute all losses
                    total_loss = 0

                    mix_log_probs = compute_mix_log_probs(prior_thought_log_probs, posterior_thought_log_probs)
                    old_log_probs = micro_batch["old_log_probs"]
                    advantages = micro_batch["advantages"]
                    data_type = micro_batch["data_type"]
                    loss_mode = self.config.policy_loss.get("loss_mode", "vanilla")
                    policy_loss_fn = get_policy_loss_fn(loss_mode)
                    pg_loss, pg_clipfrac, ppo_kl, pg_clipfrac_lower = policy_loss_fn(
                        old_log_prob=old_log_probs,
                        log_prob=mix_log_probs,
                        advantages=advantages,
                        response_mask=thought_masks,
                        loss_agg_mode=loss_agg_mode,
                        config=self.config,
                        rollout_log_probs=None,
                    )
                    total_loss += pg_loss
                    for k, v in [
                        ("actor/pg_loss", pg_loss.detach().item()),
                        ("actor/ppo_kl", ppo_kl.detach().item()),
                        ("actor/pg_clipfrac", pg_clipfrac.detach().item()),
                        ("actor/pg_clipfrac_lower", pg_clipfrac_lower.detach().item()),
                    ]:
                        metrics[k].append(v)

                    if distill_kl_loss_coef != 0:
                        if compact_filtering:
                            thought_masks = (thought_masks.bool() & ~micro_batch["format_error"].unsqueeze(-1)).long()
                        if thought_masks.any():  # 如果全被compact_filtering了，不用算了
                            distill_kl_loss, distill_kl_metrics = self._compute_distill_kl_loss(
                                mix_log_probs=mix_log_probs,
                                prior_thought_log_probs=prior_thought_log_probs,
                                posterior_thought_log_probs=posterior_thought_log_probs,
                                thought_masks=thought_masks,
                                data_type=data_type,
                                loss_agg_mode=loss_agg_mode,
                            )
                            total_loss += distill_kl_loss_coef * distill_kl_loss
                            for k, v in distill_kl_metrics.items():
                                metrics[k].append(v)

                    if nll_loss_coef is not None:
                        nll_loss, nll_metrics = self._compute_nll_loss(
                            micro_batch, loss_agg_mode=loss_agg_mode, compact_filtering=compact_filtering
                        )
                        total_loss += nll_loss_coef * nll_loss
                        for k, v in nll_metrics.items():
                            metrics[k].append(v)

                    # Scale loss for gradient accumulation
                    if self.config.use_dynamic_bsz:
                        total_loss = total_loss * (len(micro_batch) / self.config.ppo_mini_batch_size)
                    else:
                        total_loss = total_loss / self.gradient_accumulation
                    total_loss.backward()

                grad_norm = self._optimizer_step()
                metrics["actor/grad_norm"].append(grad_norm.detach().item())

        self.actor_optimizer.zero_grad()
        return metrics
