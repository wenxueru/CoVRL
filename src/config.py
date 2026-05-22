from dataclasses import dataclass
from typing import Optional

from verl.workers import config


@dataclass
class CoVRLActorConfig(config.FSDPActorConfig):
    compact_filtering: bool = True
    clip_ratio: float = 0.3
    distill_kl_loss_coef: float = 1
    nll_loss_coef: float = 1.0


@dataclass
class CoVRLRolloutConfig(config.RolloutConfig):
    prior_posterior_ratio: float = 0.5
    stop_token_ids: Optional[list[int]] = None
    min_new_tokens: int = 1
    stop: Optional[str | list[str]] = None
    no_stop_trim: bool = True
    detokenize: bool = True
