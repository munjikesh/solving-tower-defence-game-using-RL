"""Configurable reward shaping wrappers for PvZ-RL.

Reward design summary (SHAPED scheme):
    ┌────────────────────────────────────────────────────┬─────────────┐
    │ Signal                                             │ Value       │
    ├────────────────────────────────────────────────────┼─────────────┤
    │ Win (terminal)                                     │ +100        │
    │ Loss (terminal)                                    │ -120        │
    │ Zombie killed                                      │  +3         │
    │ Plant destroyed                                    │  -8         │
    │ Sun collected                                      │ +0.2        │
    │ Sun-producing plant placed (once/plant)            │  +2         │
    │ Wave cleared without plant loss                    │ +5×progress │
    │ Plant placed in a zombie-threatened row            │  +row_bonus │
    │ Damage dealt                                       │ +0.05       │
    └────────────────────────────────────────────────────┴─────────────┘

Design goals:
    - Dense enough for stable gradient signal from episode step 1.
    - Slight loss/win asymmetry discourages reckless play.
    - Economy signals (sun) steer the agent toward early-game planning.
    - Survival bonus is capped so passive agents are not rewarded.
    - Wave-clear bonus creates natural curriculum sub-goals.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Set, Dict

import gymnasium as gym
import numpy as np
from pvz_rl.sim.constants import PLANT_STATS, PlantType

class RewardNormalizer:
    """Running normalization for stabilizing reward scale during training.

    Uses a momentum-smoothed estimate of the reward standard deviation.
    Reset this object when switching curriculum difficulty levels, since
    the reward distribution shifts.
    """

    def __init__(self, clip_range: float = 10.0, momentum: float = 0.99):
        self.clip_range = clip_range
        self.momentum = momentum
        self.running_mean: float = 0.0
        self.running_std: float = 1.0
        self.count: int = 0

    def reset_statistics(self) -> None:
        """Reset running statistics — call when changing difficulty/curriculum."""
        self.running_mean = 0.0
        self.running_std = 1.0
        self.count = 0

    def normalize(self, reward: float) -> float:
        self.count += 1
        delta = reward - self.running_mean
        self.running_mean += delta / self.count
        self.running_std = (
            self.momentum * self.running_std + (1.0 - self.momentum) * abs(delta)
        )

        if self.running_std > 0:
            normalized = (reward - self.running_mean) / (self.running_std + 1e-8)
        else:
            normalized = reward

        return float(np.clip(normalized, -self.clip_range, self.clip_range))


class NormalizedRewardEnv(gym.Wrapper):
    """Gymnasium wrapper that normalizes scalar rewards step-by-step."""

    def __init__(
        self,
        env: gym.Env,
        clip_range: float = 10.0,
        momentum: float = 0.99,
    ):
        super().__init__(env)
        self.normalizer = RewardNormalizer(clip_range=clip_range, momentum=momentum)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        normalized_reward = self.normalizer.normalize(float(reward))
        return obs, normalized_reward, terminated, truncated, info

class RewardScheme(str, Enum):
    SPARSE = "sparse"
    """Win/loss terminal signals only.  Useful as a baseline comparison."""

    SHAPED = "shaped"
    """Full dense shaping: combat + economy + survival + wave-clear."""


@dataclass
class RewardConfig:
    """Hyperparameters for reward shaping.

    All values are chosen so that each signal contributes a comparable
    magnitude to the episode total.  See module-level docstring for the
    full design table.

    Notes
    -----
    survival_step_cap
        The per-step survival bonus is only paid for the first
        ``survival_step_cap`` steps of an episode.  This prevents purely
        passive agents from being rewarded for stalling indefinitely.
        Set to 0 to disable the bonus entirely.

    sun_producer_types
        A set of plant-type identifiers (strings or ints, whatever your env
        uses) that are considered sun producers (e.g. Sunflower, Sun-shroom).
        When a plant of one of these types is placed, a one-time bonus of
        ``sun_producer_bonus`` is added.  Leave empty to skip this signal.
    """
    scheme: RewardScheme = RewardScheme.SHAPED

    win_reward: float = 100.0
    loss_penalty: float = 120.0

    alpha: float = 3.0          # +alpha per zombie killed
    lost_cost_weight: float = 0.08  # -weight * plant_cost per plant destroyed
    damage_reward: float = 0.05  # +damage_reward per unit of projectile damage

    sun_reward: float = 0.2         # +sun_reward per sun unit collected
    sun_producer_bonus: float = 2.0 # one-time bonus for placing a sun producer
    sun_producer_types: Set = field(default_factory=set)

    survival_step_reward: float = 0.001
    survival_step_cap: int = 500    # tiny nudge; only first 500 steps

    wave_clear_bonus: float = 5.0   # base value; scales up with wave progress

    row_placement_bonus: float = 1.5  # bonus for planting in a zombie-threatened row
    exempt_from_loss_penalty: Set = field(default_factory=set) # plant types that don't trigger penalty
    same_row_duplicate_penalty: float = 0.5  # penalty per existing duplicate of same type in same row
    duplicate_penalty_exempt: Set = field(default_factory=set)  # types exempt from duplicate penalty
    custom_lost_cost_multipliers: Dict = field(default_factory=dict) # custom penalty multipliers per type

class RewardShaperWrapper(gym.Wrapper):
    """Applies configurable reward shaping on top of any PvZ-style Gymnasium env.

    Tracking state
    --------------
    All per-episode counters are reset in ``reset()``.  To be safe in
    vectorised environments, they are also reset automatically whenever
    ``terminated`` or ``truncated`` is True inside ``step()``.

    Expected info keys (all optional — missing keys default to 0/False)
    -------------------------------------------------------------------
    zombies_killed      : int   – cumulative kills this episode
    plants_lost         : int   – cumulative plant destructions this episode
    sun_collected       : int   – cumulative sun units collected this episode
    plant_placed_type   : any   – type id of the plant just placed (or None)
    plant_placed_id     : any   – unique id of the plant just placed (or None)
    wave_complete       : bool  – True on the step a wave finishes
    plants_lost_this_wave: int  – plants lost in the current wave (for clean-clear check)
    game_over           : bool  – True when the episode is a loss
    victory             : bool  – True when the episode is a win
    """

    def __init__(self, env: gym.Env, config: Optional[RewardConfig] = None):
        super().__init__(env)
        self.config = config or RewardConfig()

        self._prev_zombies_killed: int = 0
        self._prev_plants_lost: int = 0
        self._prev_projectile_damage: int = 0
        self._prev_sun_collected: int = 0
        self._prev_sun_from_plants: int = 0

        self._step_count: int = 0

        self._sun_producer_bonus_paid: Set = set()

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self._reset_episode_state()
        return obs, info

    def step(self, action):
        obs, _original_reward, terminated, truncated, info = self.env.step(action)
        self._step_count += 1
        reward = self._compute_shaped_reward(info, terminated)

        if terminated or truncated:
            self._reset_episode_state()

        return obs, reward, terminated, truncated, info

    def _reset_episode_state(self) -> None:
        self._prev_zombies_killed = 0
        self._prev_plants_lost = 0
        self._prev_projectile_damage = 0
        self._prev_sun_collected = 0
        self._prev_sun_from_plants = 0
        self._step_count = 0
        self._sun_producer_bonus_paid = set()

    def _compute_shaped_reward(self, info: dict, terminated: bool) -> float:
        cfg = self.config

        game_state = self._get_game_state()

        cur_killed = info.get("zombies_killed", 0)
        cur_plants_lost = info.get("plants_lost", 0)
        cur_sun_collected = info.get("sun_collected", 0)
        cur_sun_from_plants = info.get("sun_from_plants", 0)
        cur_projectile_damage = (
            getattr(game_state, "projectile_damage", 0) if game_state else 0
        )

        is_game_over = info.get("game_over", False)
        is_victory = info.get("victory", False)

        new_kills = max(0, cur_killed - self._prev_zombies_killed)
        new_losses = max(0, cur_plants_lost - self._prev_plants_lost)
        new_sun = max(0, cur_sun_collected - self._prev_sun_collected)
        new_sun_from_plants = max(0, cur_sun_from_plants - self._prev_sun_from_plants)
        new_projectile_damage = max(
            0, cur_projectile_damage - self._prev_projectile_damage
        )

        self._prev_zombies_killed = cur_killed
        self._prev_plants_lost = cur_plants_lost
        self._prev_sun_collected = cur_sun_collected
        self._prev_sun_from_plants = cur_sun_from_plants
        self._prev_projectile_damage = cur_projectile_damage

        if cfg.scheme == RewardScheme.SPARSE:
            return self._sparse_reward(is_game_over, is_victory)

        return self._shaped_reward(
            new_kills=new_kills,
            new_losses=new_losses,
            new_sun=new_sun_from_plants,  # Only reward sun from plants
            new_projectile_damage=new_projectile_damage,
            is_game_over=is_game_over,
            is_victory=is_victory,
            info=info,
        )

    def _sparse_reward(self, is_game_over: bool, is_victory: bool) -> float:
        cfg = self.config
        if is_victory:
            return cfg.win_reward
        if is_game_over:
            return -cfg.loss_penalty
        return 0.0

    def _shaped_reward(
        self,
        new_kills: int,
        new_losses: int,
        new_sun: int,
        new_projectile_damage: int,
        is_game_over: bool,
        is_victory: bool,
        info: dict,
    ) -> float:
        cfg = self.config
        reward = 0.0

        # --- Terminal rewards ---
        if is_victory:
            reward += cfg.win_reward
        elif is_game_over:
            reward -= cfg.loss_penalty

        # --- Combat rewards ---
        reward += cfg.alpha * new_kills
        reward += cfg.damage_reward * new_projectile_damage

        # --- Cost-aware plant loss penalty ---
        lost_plants = info.get("last_lost_plants", [])
        for ptype in lost_plants:
            # Check if this plant type is exempt (e.g. wall-nuts, cherry bombs)
            if ptype in cfg.exempt_from_loss_penalty:
                continue
            cost = PLANT_STATS.get(ptype, {}).get("cost", 100)
            multiplier = cfg.custom_lost_cost_multipliers.get(ptype, 1.0)
            reward -= cfg.lost_cost_weight * cost * multiplier

        # --- Economy reward ---
        reward += cfg.sun_reward * new_sun

        if cfg.sun_producer_types:
            placed_type = info.get("plant_placed_type", None)
            placed_id = info.get("plant_placed_id", None)
            if (
                placed_type in cfg.sun_producer_types
                and placed_id is not None
                and placed_id not in self._sun_producer_bonus_paid
            ):
                reward += cfg.sun_producer_bonus
                self._sun_producer_bonus_paid.add(placed_id)

        # --- Row-strategic placement bonus ---
        # Reward agent for placing offensive plants in rows that zombies are actively threatening.
        zombie_rows = info.get("zombie_rows", set())
        placed_row = info.get("plant_placed_row", None)
        placed_type = info.get("plant_placed_type", None)
        
        if placed_row is not None and zombie_rows and placed_row in zombie_rows and placed_type is not None:
            # Only reward if it's a damage-dealing plant
            if PLANT_STATS.get(placed_type, {}).get("damage", 0) > 0:
                reward += cfg.row_placement_bonus

        # --- Same-row duplicate penalty ---
        # Discourage stacking the same plant type in one row to promote diversity.
        # Penalty = weight × existing_count_of_same_type_in_same_row
        # So: 1st placement → 0 penalty, 2nd → 0.5, 3rd → 1.0, etc.
        if (
            placed_row is not None
            and placed_type is not None
            and placed_type not in cfg.duplicate_penalty_exempt
            and cfg.same_row_duplicate_penalty > 0.0
        ):
            game_state = self._get_game_state()
            if game_state is not None:
                # Count plants of same type already in the same row (excluding just-placed)
                existing = sum(
                    1 for p in game_state.plants
                    if p.hp > 0 and p.row == placed_row and p.ptype == placed_type
                ) - 1  # subtract 1 because the newly placed plant is already in state
                existing = max(0, existing)
                if existing > 0:
                    reward -= cfg.same_row_duplicate_penalty * existing

        # --- Wave-clear bonus (scales with wave progress) ---
        # Later waves are harder, so clearing them without plant loss earns more.
        if info.get("wave_complete", False):
            plants_lost_this_wave = info.get("plants_lost_this_wave", 0)
            if plants_lost_this_wave == 0:
                wave_idx = info.get("wave_index", 0)
                total_waves = info.get("total_waves", 1)
                # Scale from 1.0x (first wave) to 3.0x (last wave)
                scale = 1.0 + 2.0 * (wave_idx / max(total_waves - 1, 1))
                reward += cfg.wave_clear_bonus * scale

        # --- Survival step signal (time pressure) ---
        # Negative value = time penalty to discourage stalling.
        if cfg.survival_step_reward != 0.0:
            if cfg.survival_step_cap <= 0 or self._step_count <= cfg.survival_step_cap:
                reward += cfg.survival_step_reward

        return reward

    def _get_game_state(self):
        unwrapped = self.env.unwrapped
        if hasattr(unwrapped, "engine"):
            return unwrapped.engine.state
        return None

def make_shaped_env(
    scheme: str = "shaped",
    difficulty: int = 1,
    render_mode: str | None = None,
    use_action_mask: bool = True,
    reward_kwargs: dict | None = None,
    normalize_reward: bool = False,
    reward_clip_range: float = 10.0,
    reward_norm_momentum: float = 0.99,
) -> gym.Env:
    """Create a fully wrapped PvZ environment with reward shaping.

    Parameters
    ----------
    scheme:
        One of ``"sparse"`` or ``"shaped"`` (default).
    difficulty:
        Passed through to ``PvZSimEnv``.
    render_mode:
        Passed through to ``PvZSimEnv``.
    use_action_mask:
        Wrap with ``ActionMaskWrapper`` (recommended for legal-action masking).
    reward_kwargs:
        Extra keyword arguments forwarded to ``RewardConfig``.  Example::

            reward_kwargs={
                "sun_producer_types": {"sunflower", "sun_shroom"},
                "survival_step_cap": 300,
            }

    normalize_reward:
        Wrap with ``NormalizedRewardEnv`` after shaping.  Useful for PPO/SAC.
        Reset ``env.normalizer.reset_statistics()`` when changing difficulty.
    reward_clip_range:
        Clip range for the normalizer (ignored if ``normalize_reward=False``).
    reward_norm_momentum:
        Momentum for the running std estimator in the normalizer.
    """
    from pvz_rl.sim.env import PvZSimEnv
    from pvz_rl.agents.wrappers import FlattenDictObs, ActionMaskWrapper

    env = PvZSimEnv(difficulty=difficulty, render_mode=render_mode, reward_shaping=False)

    kwargs = reward_kwargs or {}
    config = RewardConfig(scheme=RewardScheme(scheme), **kwargs)
    env = RewardShaperWrapper(env, config)

    if normalize_reward:
        env = NormalizedRewardEnv(
            env,
            clip_range=reward_clip_range,
            momentum=reward_norm_momentum,
        )

    env = FlattenDictObs(env)
    if use_action_mask:
        env = ActionMaskWrapper(env)

    return env