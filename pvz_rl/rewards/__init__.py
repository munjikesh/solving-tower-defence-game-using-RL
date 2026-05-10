"""Reward shaping module for PvZ-RL.

Provides configurable reward function wrappers implementing:
- Sparse (win/loss only)
- Kill/Penalty (stepwise kills, losses, and damage)
- Time Penalty (compatibility alias of kill_penalty)
"""

from .reward_shaping import (
	RewardNormalizer,
	NormalizedRewardEnv,
	RewardShaperWrapper,
	make_shaped_env,
)

__all__ = [
	"RewardNormalizer",
	"NormalizedRewardEnv",
	"RewardShaperWrapper",
	"make_shaped_env",
]
