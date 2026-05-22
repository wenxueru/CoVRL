#!/usr/bin/env bash
set -xeuo pipefail

export N_GPUS_PER_NODE=${KUBERNETES_CONTAINER_RESOURCE_GPU:-$(nvidia-smi --query-gpu=gpu_name --format=csv,noheader | wc -l)}

export MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-1024}
export MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-$((1024 * 2))}
export MAX_LEN=${MAX_LEN:-$((MAX_PROMPT_LENGTH + 2 * MAX_RESPONSE_LENGTH))}

cd "${WORKSPACE:-"$(dirname "$0")/.."}"

export MODEL_PATH="${MODEL_PATH:-"Qwen/Qwen2.5-7B"}"
bash scripts/convert.sh $MODEL_PATH || exit
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-"test"}"
export PYTHON_BIN=${PYTHON_BIN:-python}

mkdir -p "logs/${EXPERIMENT_NAME}"
LOG_FILE="logs/${EXPERIMENT_NAME}/$(date +%Y%m%d_%H%M%S).log"

${PYTHON_BIN} -m runs.train \
   --config-path=./config hydra.output_subdir=null hydra/job_logging=disabled \
   ${DEBUG:+'+ray_kwargs.ray_init.runtime_env.env_vars={RAY_DEBUG:"1",RAY_DEBUG_POST_MORTEM:"1"}'} \
   data.train_files="${TRAIN_FILES:-"data/rl"}" \
   data.val_files="${VAL_FILES:-"data/val"}" \
   data.train_batch_size="${TRAIN_BATCH_SIZE:-"192"}" \
   data.max_prompt_length="$MAX_PROMPT_LENGTH" \
   data.max_response_length="$MAX_RESPONSE_LENGTH" \
   data.truncation="${TRUNCATION:-"right"}" \
   ${MAX_VALID_SAMPLES:+"+data.max_valid_samples=$MAX_VALID_SAMPLES"} \
   +reward_model.reward_kwargs.score_strategy="${SCORE_STRATEGY:-"adv"}" \
   ${FORMAT_PENALTY:+"+reward_model.reward_kwargs.format_penalty=$FORMAT_PENALTY"} \
   ${BASELINE_NAME:+"+reward_model.reward_kwargs.baseline_name=$BASELINE_NAME"} \
   actor_rollout_ref.model.path="${ACTOR_MODEL_PATH:-"$MODEL_PATH"}" \
   actor_rollout_ref.model.use_remove_padding="${USE_REMOVE_PADDING:-"True"}" \
   actor_rollout_ref.model.use_liger="${USE_LIGER:-"True"}" \
   actor_rollout_ref.actor.optim.lr="${ACTOR_LR:-"1e-6"}" \
   ${ACTOR_LR_WARMUP_STEPS:+"actor_rollout_ref.actor.optim.lr_warmup_steps=$ACTOR_LR_WARMUP_STEPS"} \
   ${ACTOR_LR_WARMUP_STYLE:+"actor_rollout_ref.actor.optim.warmup_style=$ACTOR_LR_WARMUP_STYLE"} \
   actor_rollout_ref.actor.loss_agg_mode="${LOSS_AGG_MODE:-"token-mean"}" \
   actor_rollout_ref.actor.ppo_mini_batch_size="${TRAIN_BATCH_SIZE:-"192"}" \
   actor_rollout_ref.actor.use_dynamic_bsz="${USE_DYNAMIC_BSZ:-"True"}" \
   actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${ACTOR_MAX_TOKEN_LEN:-"$((1024 * 16))"} \
   actor_rollout_ref.actor.strategy="${FSDP_STRATEGY:-"fsdp2"}" \
   actor_rollout_ref.actor.fsdp_config.fsdp_size="${FSDP_SIZE:-"-1"}" \
   ${CLIP_RATIO:+"actor_rollout_ref.actor.clip_ratio=$CLIP_RATIO"} \
   ${COMPACT_FILTERING:+"actor_rollout_ref.actor.compact_filtering=$COMPACT_FILTERING"} \
   actor_rollout_ref.actor.distill_kl_loss_coef="${DISTILL_KL_COEF:-"1"}" \
   actor_rollout_ref.actor.nll_loss_coef="${NLL_LOSS_COEF:-"1"}" \
   actor_rollout_ref.rollout.max_num_seqs=${MAX_NUM_SEQS:-"512"} \
   actor_rollout_ref.rollout.n="${ROLLOUT_N:-"8"}" \
   ${ROLLOUT_TEMPERATURE:+"actor_rollout_ref.rollout.temperature=$ROLLOUT_TEMPERATURE"} \
   ${ROLLOUT_TOP_P:+"actor_rollout_ref.rollout.top_p=$ROLLOUT_TOP_P"} \
   ${PRIOR_POSTERIOR_RATIO:+"actor_rollout_ref.rollout.prior_posterior_ratio=$PRIOR_POSTERIOR_RATIO"} \
   actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${LOG_PROB_MAX_TOKEN_LEN:-"$((1024 * 48))"} \
   actor_rollout_ref.rollout.name=${ROLLOUT_NAME:-"sglang"} \
   actor_rollout_ref.rollout.tensor_model_parallel_size="${TENSOR_PARALLEL_SIZE:-"1"}" \
   actor_rollout_ref.rollout.gpu_memory_utilization="${GPU_MEMORY_UTILIZATION:-"0.8"}" \
   actor_rollout_ref.rollout.val_kwargs.temperature="${VAL_TEMPERATURE:-"1"}" \
   actor_rollout_ref.rollout.val_kwargs.n="${VAL_N:-"1"}" \
   actor_rollout_ref.ref.strategy="${FSDP_STRATEGY:-"fsdp2"}" \
   algorithm.adv_estimator="${ADV_ESTIMATOR:-"grpo"}" \
   trainer.total_epochs="${TOTAL_EPOCHS:-"1"}" \
   ${TOTAL_TRAINING_STEPS:+"trainer.total_training_steps=$TOTAL_TRAINING_STEPS"} \
   trainer.logger="${LOGGER:-"['console','wandb']"}" \
   trainer.project_name="${PROJECT_NAME:-"agi-variational-rl"}" \
   trainer.experiment_name=$EXPERIMENT_NAME \
   trainer.default_local_dir="${SAVE_PATH:-"models/rl/$EXPERIMENT_NAME"}" \
   ${DUMP_ROLLOUT:+"trainer.rollout_data_dir=models/rl/$EXPERIMENT_NAME/rollout"} \
   ${DUMP_VALIDATION:+"trainer.validation_data_dir=models/rl/$EXPERIMENT_NAME/validation"} \
   +trainer.max_dump_rollout=${MAX_DUMP_ROLLOUT:-"16"} \
   trainer.val_before_train="${VAL_BEFORE_TRAIN:-"False"}" \
   trainer.val_only="${VAL_ONLY:-"False"}" \
   trainer.log_val_generations="${LOG_VAL_GENERATIONS:-"4"}" \
   trainer.n_gpus_per_node=$N_GPUS_PER_NODE \
   trainer.nnodes="${N_NODES:-"$WORLD_SIZE"}" \
   trainer.save_freq="${SAVE_FREQ:-"-1"}" \
   trainer.test_freq="${TEST_FREQ:-"-1"}" \
   trainer.max_actor_ckpt_to_keep="${MAX_CKPT_TO_KEEP:-"-1"}" \
   2>&1 | tee -a "$LOG_FILE"
