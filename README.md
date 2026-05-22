# CoVRL: Coupled Variational Reinforcement Learning for Language Model General Reasoning

[![ICML 2026](https://img.shields.io/badge/ICML-2026-blue.svg)](https://icml.cc)
[![arXiv](https://img.shields.io/badge/arXiv-2512.12576-b31b1b.svg)](https://arxiv.org/abs/2512.12576)


This repository contains the official implementation of our paper [Coupled Variational Reinforcement Learning for Language Model General Reasoning](https://arxiv.org/abs/2512.12576).

## Overview

CoVRL improves verifier-free RL for language model reasoning by coupling prior and posterior distributions through a hybrid sampling strategy, balancing exploration with thought-answer coherence.

![CoVRL](assets/main.png)

## Usage

The following script is an example for training **Qwen2.5-7B** with CoVRL:

```bash
# --- Data ---
export MODEL_PATH="Qwen/Qwen2.5-7B"        # model path or HuggingFace ID
export TRAIN_FILES="data/WebInstruct-verified/non-math"
export VAL_FILES='["data/val/aime24","data/val/aqua","data/val/carp_en","data/val/gpqa","data/val/math500","data/val/minerva_math","data/val/mmlu_pro","data/val/sat_math","data/val/theorem_qa"]'
export TRAIN_BATCH_SIZE="192"
export MAX_PROMPT_LENGTH="1024"
export MAX_RESPONSE_LENGTH="2048"
# export MAX_VALID_SAMPLES="1024"           # cap validation samples per dataset
# export TRUNCATION="right"                 # prompt truncation side: left / right

# --- Reward ---
export SCORE_STRATEGY="logprob"             # adv | logprob | prob
export CLIP_RATIO="0.3"                     # PPO clip ratio
# export FORMAT_PENALTY="5"                 # penalty weight for format violations
# export BASELINE_NAME="..."               # reward baseline

# --- Actor / Policy ---
export ACTOR_LR="1e-6"
export ACTOR_LR_WARMUP_STEPS="64"
export ACTOR_LR_WARMUP_STYLE="cosine"       # linear | cosine
export DISTILL_KL_COEF="1"                  # distillation KL loss weight
export NLL_LOSS_COEF="1"                    # NLL loss weight
# export LOSS_AGG_MODE="token-mean"         # token-mean | seq-mean
# export FSDP_STRATEGY="fsdp2"             # fsdp | fsdp2
export FSDP_SIZE="8"                        # GPUs per FSDP shard group (-1 = all)
# export ACTOR_MAX_TOKEN_LEN="16384"        # max tokens per GPU for actor forward

# --- Rollout ---
export ROLLOUT_NAME="sglang"                # vllm | sglang
export ROLLOUT_N="8"                        # rollout samples per prompt
# export ROLLOUT_TEMPERATURE="1.0"
# export TENSOR_PARALLEL_SIZE="1"
# export GPU_MEMORY_UTILIZATION="0.8"
# export MAX_NUM_SEQS="512"

# --- Trainer / Checkpointing ---
export EXPERIMENT_NAME="rl-WebInstruct-non-math_Qwen2.5-7B_logprob"
# export SAVE_PATH="models/rl/$EXPERIMENT_NAME"
export SAVE_FREQ="-1"                       # steps between checkpoints (-1 = end only)
export MAX_CKPT_TO_KEEP="1"
# export TEST_FREQ="-1"                     # steps between evals (-1 = end only)
# export TOTAL_EPOCHS="1"
# export LOGGER="['console','wandb']"
# export ADV_ESTIMATOR="grpo"

bash scripts/train.sh
```

You can customize the training process by modifying these environment variables according to your requirements.

## Citation

If you find our work useful, please cite our paper:

```bibtex
@misc{wen2025coupledvariationalreinforcementlearning,
      title={Coupled Variational Reinforcement Learning for Language Model General Reasoning}, 
      author={Xueru Wen and Jie Lou and Yanjiang Liu and Hongyu Lin and Ben He and Xianpei Han and Le Sun and Yaojie Lu and Debing Zhang},
      year={2025},
      eprint={2512.12576},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2512.12576}, 
}
```

## Contact

If you have any questions, please contact:
- Email: `wenxueru2022@iscas.ac.cn`
