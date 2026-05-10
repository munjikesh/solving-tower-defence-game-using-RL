"""Hybrid MCTS + Double DQN trainer for PvZ-RL.

Combines Monte Carlo Tree Search planning with Double DQN learning:

Training Loop (AlphaZero-inspired):
    1. Self-play: Use MCTS (guided by policy-value network) to generate episodes.
       At each step, MCTS produces an improved policy π_MCTS from visit counts.
    2. Store transitions in replay buffer with MCTS-enhanced targets.
    3. Train DDQN online network:
       - Q-learning loss using MCTS value as auxiliary target
       - Policy distillation loss: cross-entropy with MCTS policy
    4. Periodically sync target network (Double DQN).
    5. Evaluate and checkpoint.

The MCTS acts as a "policy improvement operator": it uses the current
network to look ahead and produce better action selections, which then
serve as training signal to improve the network itself.

References:
    Silver et al. (2017) - AlphaGo Zero
    Silver et al. (2018) - AlphaZero
    van Hasselt et al. (2016) - Double DQN
"""

from __future__ import annotations

import os
import sys
import time
import json
import cv2
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from pvz_rl.sim.env import PvZSimEnv
from pvz_rl.sim.constants import COLS, FLAT_OBS_DIM, NUM_PLANT_TYPES, ROWS
from pvz_rl.agents.wrappers import FlattenDictObs
from pvz_rl.rewards.reward_shaping import (
    RewardShaperWrapper,
    RewardConfig,
    RewardScheme,
    NormalizedRewardEnv,
)

from .networks import PvZDualNet, DuelingDDQN, FactoredDDQN
from .mcts import MCTS
from .simulator_wrapper import SimulatorWrapper
from .replay_buffer import ReplayBuffer, PrioritizedReplayBuffer, Transition


class HybridMCTSDDQNTrainer:
    """Hybrid MCTS + DDQN training pipeline.

    Args:
        difficulty: Game difficulty (1-10).
        reward_scheme: Reward shaping variant to use.
        reward_kwargs: Extra reward config overrides.
        hidden_dim: Hidden dim for networks.
        num_res_blocks: Residual blocks for policy-value net.
        num_simulations: MCTS simulations per move.
        c_puct: MCTS exploration constant.
        temperature: MCTS temperature for action selection.
        temperature_decay: Decay temperature over training.
        lr: Learning rate for optimizer.
        gamma: Discount factor.
        batch_size: Training batch size.
        buffer_size: Replay buffer capacity.
        target_update_freq: Steps between target network syncs.
        epsilon_start: Initial exploration rate.
        epsilon_end: Final exploration rate.
        epsilon_decay_steps: Steps to decay epsilon.
        epsilon_decay_type: 'linear' (default) or 'exponential' decay schedule.
        boltzmann_tau_start: Initial Boltzmann temperature (high = explore broadly).
        boltzmann_tau_end: Final Boltzmann temperature (low = near-greedy).
        boltzmann_tau_decay_steps: Steps to anneal τ from start to end.
        boltzmann_tau_decay_type: 'exponential' (recommended) or 'linear'.
        ucb_c: UCB bonus coefficient; 0 disables. Higher = more variety in plant choice.
        mcts_policy_weight: Weight for MCTS policy distillation loss.
        eval_freq: Evaluate every N episodes.
        eval_episodes: Number of eval episodes.
        gradient_steps_per_episode: Number of optimizer updates after each episode.
        live_log_interval: Print in-episode progress every N steps.
        use_amp: Enable mixed precision on CUDA for faster training.
        checkpoint_freq: Save periodic checkpoints every N episodes.
        checkpoint_dir: Where to save checkpoints.
        log_dir: TensorBoard log directory.
        seed: Random seed.
        device: 'cpu' or 'cuda'.
        curriculum: Optional list of stage dicts, each with keys:
            - 'episodes'    : how many episodes this stage lasts
            - 'difficulty'  : game difficulty (1-10) for this stage
            - 'num_sims'    : MCTS simulations per step for this stage
            If None, difficulty and num_simulations are fixed for the whole run.
    """

    def __init__(
        self,
        difficulty: int = 1,
        reward_scheme: str = "shaped",
        reward_kwargs: Optional[dict] = None,
        normalize_reward: bool = False,
        reward_clip_range: float = 10.0,
        reward_norm_momentum: float = 0.99,
        hidden_dim: int = 256,
        num_res_blocks: int = 4,
        q_arch: str = "factored",    # "factored" (recommended) or "dueling"
        num_simulations: int = 50,
        c_puct: float = 1.5,
        temperature: float = 1.0,
        temperature_decay: float = 0.995,
        lr: float = 1e-4,
        gamma: float = 0.99,
        batch_size: int = 256,
        buffer_size: int = 100_000,
        target_update_freq: int = 1000,
        # --- Boltzmann + UCB exploration (replaces ε-greedy) ---
        # Boltzmann temperature: controls how "peaked" the softmax is over Q-values.
        # High τ → near-uniform sampling (explore). Low τ → near-greedy (exploit).
        boltzmann_tau_start: float = 2.0,    # initial softmax temperature
        boltzmann_tau_end: float = 0.1,      # final softmax temperature (near-greedy)
        boltzmann_tau_decay_steps: int = 50_000,  # steps to anneal τ (legacy, kept for compat)
        boltzmann_tau_decay_episodes: int = 100,  # episodes to anneal τ per stage (preferred)
        boltzmann_tau_decay_type: str = "exponential",  # 'linear' or 'exponential'
        # UCB action bonus: c / sqrt(N(a)+1) added to Q-values before softmax.
        # Encourages visiting under-tried actions (e.g. neglected plant types).
        ucb_c: float = 0.5,                  # UCB bonus coefficient (0 = disabled)
        mcts_policy_weight: float = 1.0,
        eval_freq: int = 50,
        eval_episodes: int = 10,
        gradient_steps_per_episode: int = 8,
        live_log_interval: int = 50,
        use_amp: Optional[bool] = None,
        checkpoint_freq: int = 10,
        checkpoint_dir: str = "checkpoints/mcts_ddqn",
        log_dir: str = "runs/mcts_ddqn",
        seed: int = 42,
        device: str = "cpu",
        curriculum: Optional[list] = None,
        max_stage_episodes: int = 150,       # hard cap: force stage advance after N episodes
        stage_sim_multipliers: Optional[list] = None,  # per-stage MCTS sim multipliers
        stage_tau_starts: Optional[list] = None,       # per-stage tau restart values
    ):
        self.difficulty = difficulty
        self.reward_scheme = reward_scheme
        self.reward_kwargs = reward_kwargs or {}
        self.normalize_reward = normalize_reward
        self.reward_clip_range = reward_clip_range
        self.reward_norm_momentum = reward_norm_momentum
        self.hidden_dim = hidden_dim
        self.q_arch = q_arch.lower()
        self.num_simulations = num_simulations

        self.c_puct = c_puct
        self.temperature = temperature
        self.temperature_decay = temperature_decay
        self.lr = lr
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        # Boltzmann exploration parameters
        self.boltzmann_tau_start = boltzmann_tau_start
        self.boltzmann_tau_end = boltzmann_tau_end
        self.boltzmann_tau_decay_steps = boltzmann_tau_decay_steps
        self.boltzmann_tau_decay_episodes = boltzmann_tau_decay_episodes
        self.boltzmann_tau_decay_type = boltzmann_tau_decay_type
        self.ucb_c = ucb_c
        # Per-action visit counts: shape (action_dim,), reset each episode.
        # Used to compute UCB bonus = ucb_c / sqrt(N(a) + 1).
        self._action_visit_counts: np.ndarray | None = None
        # Episode-based tau tracking (Fix 2 & 5)
        self._epsilon_stage_start_episodes: int = 0
        # Stage-progression parameters (Fix 1 & 5)
        self._base_num_simulations: int = num_simulations
        self.max_stage_episodes: int = max_stage_episodes
        self._stage_sim_multipliers: list = list(stage_sim_multipliers) if stage_sim_multipliers else [1.0, 1.5, 2.0, 2.5]
        self._stage_tau_starts: list = list(stage_tau_starts) if stage_tau_starts else [2.0, 1.2, 0.8, 0.5]
        self.mcts_policy_weight = mcts_policy_weight
        self.eval_freq = eval_freq
        self.eval_episodes = eval_episodes
        self.gradient_steps_per_episode = max(1, int(gradient_steps_per_episode))
        self.live_log_interval = max(1, int(live_log_interval))
        self.checkpoint_freq = max(1, int(checkpoint_freq))
        self.checkpoint_dir = checkpoint_dir
        self.log_dir = log_dir
        self.seed = seed
        self.device = device
        self.use_amp = (
            self.device.startswith("cuda") and torch.cuda.is_available()
            if use_amp is None
            else bool(use_amp)
        )

        # Curriculum learning
        self.curriculum = curriculum  # list of {episodes, difficulty, num_sims}
        self._cur_stage_idx = 0       # which stage we are currently in
        self._cur_stage_ep = 0        # episodes completed in this stage
        self._epsilon_stage_start_steps = 0
        # Apply first stage immediately if curriculum is enabled
        if self.curriculum:
            first = self.curriculum[0]
            self.difficulty = first["difficulty"]
            self.num_simulations = first["num_sims"]

        # Dimensions
        # Create dummy env to get dynamic dimensions
        dummy_env, _ = self._make_env()
        self.obs_dim = dummy_env.observation_space.shape[0]
        self.action_dim = dummy_env.action_space.n

        # Networks
        self.policy_value_net = PvZDualNet(
            obs_dim=self.obs_dim,
            action_dim=self.action_dim,
            hidden_dim=hidden_dim,
            num_res_blocks=num_res_blocks,
        ).to(self.device)

        if self.q_arch == "factored":
            self.online_q_net = FactoredDDQN(
                obs_dim=self.obs_dim,
                n_plants=NUM_PLANT_TYPES,
                n_cells=ROWS * COLS,
                hidden_dim=hidden_dim,
            ).to(self.device)
            self.target_q_net = FactoredDDQN(
                obs_dim=self.obs_dim,
                n_plants=NUM_PLANT_TYPES,
                n_cells=ROWS * COLS,
                hidden_dim=hidden_dim,
            ).to(self.device)
        else:
            self.online_q_net = DuelingDDQN(
                obs_dim=self.obs_dim,
                action_dim=self.action_dim,
                hidden_dim=hidden_dim,
            ).to(self.device)
            self.target_q_net = DuelingDDQN(
                obs_dim=self.obs_dim,
                action_dim=self.action_dim,
                hidden_dim=hidden_dim,
            ).to(self.device)
        self.target_q_net.load_state_dict(self.online_q_net.state_dict())

        # Optimizers
        def _build_adam(params):
            if self.device.startswith("cuda") and torch.cuda.is_available():
                try:
                    return optim.Adam(params, lr=lr, fused=True)
                except TypeError:
                    pass
            return optim.Adam(params, lr=lr)

        self.pv_optimizer = _build_adam(self.policy_value_net.parameters())
        self.q_optimizer = _build_adam(self.online_q_net.parameters())

        # Independent AMP scalers keep Q and PV optimizer steps decoupled.
        self.q_scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.pv_scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        # Replay buffer
        self.replay_buffer = PrioritizedReplayBuffer(capacity=buffer_size, seed=seed)

        # MCTS
        self.mcts = MCTS(
            network=self.policy_value_net,
            num_simulations=num_simulations,
            c_puct=c_puct,
            temperature=temperature,
            action_dim=self.action_dim,
        )

        # Logging
        self.total_steps = 0
        self.total_episodes = 0
        self.total_wins = 0
        self.training_log: list[dict] = []
        self.eval_log: list[dict] = []

        if self.curriculum:
            self._reset_epsilon_schedule()

        # Create dirs
        os.makedirs(checkpoint_dir, exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)

        # Set seeds
        np.random.seed(seed)
        torch.manual_seed(seed)

        # Use faster CUDA kernels when input shapes are stable.
        if self.device.startswith("cuda") and torch.cuda.is_available():
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.set_float32_matmul_precision("high")
            # RTX 4060 Ti: Ada Lovelace — SM 8.9, 16 GB GDDR6X.
            # Persistent threads + CUDA graphs minimise kernel-launch overhead.
            torch.cuda.set_per_process_memory_fraction(0.90)  # leave headroom

    def _make_env(self, render_mode=None, difficulty=None) -> tuple:
        """Create environment with reward shaping."""
        base_env = PvZSimEnv(
            difficulty=difficulty if difficulty is not None else self.difficulty,
            render_mode=render_mode,
            reward_shaping=False,
        )
        config = RewardConfig(
            scheme=RewardScheme(self.reward_scheme),
            **self.reward_kwargs,
        )
        env = RewardShaperWrapper(base_env, config)
        if self.normalize_reward:
            env = NormalizedRewardEnv(
                env,
                clip_range=self.reward_clip_range,
                momentum=self.reward_norm_momentum,
            )
        flat_env = FlattenDictObs(env)
        return flat_env, base_env

    def _get_boltzmann_tau(self) -> float:
        """Compute current Boltzmann temperature τ using episode count (Fix 2).

        Decays based on episodes completed in current stage, not total steps.
        Episode-based decay is more stable because episode lengths vary wildly
        (2000-5000 steps), which made step-based decay highly inconsistent.

        τ controls the "peakedness" of the softmax over Q-values:
          - High τ (stage start) → near-uniform distribution → broad exploration.
          - Low  τ (stage end)   → near-greedy distribution  → exploitation.
        """
        import math
        stage_eps = max(0, self.total_episodes - self._epsilon_stage_start_episodes)
        decay_eps = max(self.boltzmann_tau_decay_episodes, 1)
        if self.boltzmann_tau_decay_type == "exponential":
            tau_decay = max(decay_eps / 5.0, 1.0)
            return self.boltzmann_tau_end + (
                (self.boltzmann_tau_start - self.boltzmann_tau_end)
                * math.exp(-stage_eps / tau_decay)
            )
        else:  # linear
            progress = min(1.0, stage_eps / decay_eps)
            return self.boltzmann_tau_start + (
                (self.boltzmann_tau_end - self.boltzmann_tau_start) * progress
            )

    def _boltzmann_action(self, obs: np.ndarray, action_mask: np.ndarray) -> int:
        """Select an action using Boltzmann (softmax) exploration + UCB bonus.

        Pipeline:
          1. Forward-pass the Q-network to get raw Q-values q(s, a).
          2. Mask invalid actions (set to -∞).
          3. Add UCB bonus  = ucb_c / sqrt(N(a) + 1)  to each valid action.
             This nudges the distribution toward under-visited actions (e.g. plant
             types the agent hasn't tried much this episode).
          4. Apply softmax with temperature τ:
               P(a) ∝ exp( (q(s,a) + UCB(a)) / τ )
          5. Sample from P — guaranteed to respect the action mask.

        Args:
            obs:         Flat observation vector.
            action_mask: Boolean mask; True = action is legal.

        Returns:
            Sampled action index.
        """
        # --- Get Q-values from online network ---
        obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
        mask_t = torch.BoolTensor(action_mask).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q_values = self.online_q_net(obs_t, mask_t).squeeze(0).cpu().numpy()

        # --- Apply action mask: set illegal actions to -inf ---
        masked_q = np.where(action_mask, q_values, -np.inf)

        # --- UCB bonus: c / sqrt(N(a) + 1) ---
        if self.ucb_c > 0.0 and self._action_visit_counts is not None:
            ucb_bonus = self.ucb_c / np.sqrt(self._action_visit_counts + 1.0)
            masked_q = np.where(action_mask, masked_q + ucb_bonus, -np.inf)

        # --- Boltzmann (softmax) sampling ---
        tau = self._get_boltzmann_tau()
        # Subtract max for numerical stability before exponentiation
        valid_mask = np.isfinite(masked_q)
        logits = np.full_like(masked_q, -np.inf)
        logits[valid_mask] = masked_q[valid_mask] / max(tau, 1e-6)
        logits -= logits[valid_mask].max()

        exp_q = np.where(valid_mask, np.exp(logits), 0.0)
        total = exp_q.sum()
        if total <= 0.0:
            # Fallback: uniform over valid actions (shouldn't happen normally)
            probs = np.where(valid_mask, 1.0 / valid_mask.sum(), 0.0)
        else:
            probs = exp_q / total

        action = int(np.random.choice(len(probs), p=probs))
        return action

    def _reset_epsilon_schedule(self):
        """Restart tau decay from current step AND episode (Fix 5).

        Uses a progressive tau restart value per stage instead of always
        resetting to tau_start=2.0. This prevents full random exploration
        in late stages where the agent should already know the basics.
        """
        self._epsilon_stage_start_steps = self.total_steps
        self._epsilon_stage_start_episodes = self.total_episodes
        # Progressive tau restart: later stages start with lower tau (Fix 5)
        stage_idx = min(self._cur_stage_idx, len(self._stage_tau_starts) - 1)
        self.boltzmann_tau_start = self._stage_tau_starts[stage_idx]

    def _update_curriculum(self) -> bool:
        """Advance curriculum stage if quota or hard cap is exhausted (Fix 4 & 5).

        Two advancement triggers:
          1. Normal: _cur_stage_ep > stage["episodes"] (soft quota)
          2. Hard cap: _cur_stage_ep >= max_stage_episodes (forces advancement
             even if win rate is low — prevents getting stuck on easy stages)

        Returns:
            True if a stage transition just occurred, False otherwise.
        """
        if not self.curriculum:
            return False

        stage = self.curriculum[self._cur_stage_idx]
        self._cur_stage_ep += 1

        # Two conditions trigger stage advancement:
        soft_quota_hit = self._cur_stage_ep > stage["episodes"]
        hard_cap_hit = self._cur_stage_ep >= self.max_stage_episodes

        if (soft_quota_hit or hard_cap_hit) and self._cur_stage_idx < len(self.curriculum) - 1:
            reason = "quota" if soft_quota_hit else f"hard cap ({self.max_stage_episodes} eps)"
            self._cur_stage_idx += 1
            self._cur_stage_ep = 1
            new_stage = self.curriculum[self._cur_stage_idx]
            self.difficulty = new_stage["difficulty"]
            self._base_num_simulations = new_stage["num_sims"]
            # Update live effective sim count with stage multiplier (Fix 1)
            eff_sims = self._effective_num_simulations
            self.num_simulations = eff_sims
            self.mcts.num_simulations = eff_sims
            self._reset_epsilon_schedule()
            print(
                f"\n{'='*60}"
                f"\n  [CURRICULUM] Stage {self._cur_stage_idx + 1}/{len(self.curriculum)}"
                f"  ->  Difficulty={self.difficulty}  |  MCTS sims={eff_sims}  |  Reason={reason}"
                f"  |  τ_start={self.boltzmann_tau_start:.2f}"
                f"\n{'='*60}\n"
            )
            return True
        return False

    @property
    def _curriculum_stage(self) -> int:
        """Current 1-based curriculum stage index."""
        return self._cur_stage_idx + 1

    @property
    def _effective_num_simulations(self) -> int:
        """Live MCTS sim count = base_sims × stage_multiplier (Fix 1).

        Multipliers scale up with curriculum stage so the agent thinks
        harder as the difficulty increases:
          Stage 0 (easy):   1.0× → same as base
          Stage 1 (medium): 1.5× → 50% more sims
          Stage 2 (hard):   2.0× → double sims
          Stage 3 (expert): 2.5× → 2.5× sims
        """
        idx = min(self._cur_stage_idx, len(self._stage_sim_multipliers) - 1)
        return max(1, int(self._base_num_simulations * self._stage_sim_multipliers[idx]))

    def train(self, num_episodes: int = 5000, max_steps_per_episode: int = 10000):
        """Main training loop.

        Args:
            num_episodes: Total episodes of self-play training.
            max_steps_per_episode: Maximum steps per episode.
        """
        print("=" * 70)
        print("  HYBRID MCTS + DDQN TRAINING")
        print("=" * 70)
        print(f"  Episodes:       {num_episodes}")
        print(f"  Reward scheme:  {self.reward_scheme}")
        print(f"  Device:         {self.device}")
        if self.curriculum:
            print(f"  Curriculum:     {len(self.curriculum)} stages")
            for i, s in enumerate(self.curriculum, 1):
                mult = self._stage_sim_multipliers[min(i - 1, len(self._stage_sim_multipliers) - 1)]
                eff_sims = max(1, int(s['num_sims'] * mult))
                print(f"    Stage {i}: eps {s['episodes']:>4d}  |  diff {s['difficulty']}  |  sims {eff_sims}  (base {s['num_sims']} x {mult}x)")
        else:
            print(f"  MCTS sims:      {self.num_simulations}")
            print(f"  Difficulty:     {self.difficulty}")
        # Print tau decay schedule for verification
        import math
        print(f"  τ decay:        episode-based over {self.boltzmann_tau_decay_episodes} eps/stage")
        for si, (ts, label) in enumerate(zip(
            self._stage_tau_starts[:len(self.curriculum) if self.curriculum else 1],
            [f"Stage {i+1}" for i in range(len(self.curriculum) if self.curriculum else 1)]
        )):
            tc = max(self.boltzmann_tau_decay_episodes / 5.0, 1.0)
            stage_len = self.curriculum[si]["episodes"] if self.curriculum else 0
            tau_at_50pct  = round(self.boltzmann_tau_end + (ts - self.boltzmann_tau_end) * math.exp(-(stage_len*0.5) / tc), 2)
            tau_at_70pct  = round(self.boltzmann_tau_end + (ts - self.boltzmann_tau_end) * math.exp(-(stage_len*0.7) / tc), 2)
            print(f"    {label}: τ_start={ts}  →  ep{int(stage_len*0.5)}: τ={tau_at_50pct}  ep{int(stage_len*0.7)}: τ={tau_at_70pct}  ep{stage_len}: τ≈{self.boltzmann_tau_end}")
        print("=" * 70)
        print()

        best_win_rate = 0.0
        best_avg_kills = 0.0
        best_reward = -float('inf')

        # ---- Window recording: collect all episode data in the current window ----
        # At each checkpoint, scan the list, find best-kills episode, save video, clear list.
        window_episodes: list[dict] = []   # holds episode_data dicts for current window

        for episode in range(num_episodes):
            ep_start = time.time()

            # --- Curriculum: advance stage if quota met ---
            stage_changed = self._update_curriculum()
            if stage_changed:
                self._save_checkpoint(f"stage{self._cur_stage_idx}")

            # --- Self-play episode with MCTS ---
            episode_data = self._self_play_episode(max_steps_per_episode)

            # Tag the episode number BEFORE total_episodes is incremented below
            episode_data["ep_num"] = self.total_episodes + 1

            # Add to window collection
            window_episodes.append(episode_data)

            # --- Record Global Video if New All-Time High reward ---
            if episode_data["total_reward"] > best_reward:
                best_reward = episode_data["total_reward"]
                video_dir = Path(self.log_dir).parent / "videos" / "all_time_best"
                video_dir.mkdir(parents=True, exist_ok=True)
                video_path = str(video_dir / f"global_best_ep{episode_data['ep_num']}_rew{int(best_reward)}.mp4")
                print(f"\n  [VIDEO] New all-time best reward at ep {episode_data['ep_num']} "
                      f"(kills={episode_data['zombies_killed']}, seed={episode_data['seed']})")
                self._replay_and_record(
                    episode_data["seed"],
                    episode_data["actions"],
                    video_path,
                    difficulty=episode_data["difficulty"]
                )

            # --- Train on replay buffer ---
            train_metrics = {}
            if self.replay_buffer.is_ready:
                metrics_list = [self._train_step() for _ in range(self.gradient_steps_per_episode)]
                metric_keys = {k for m in metrics_list for k in m.keys()}
                train_metrics = {
                    k: float(np.mean([m[k] for m in metrics_list if k in m]))
                    for k in metric_keys
                }

            # --- Target network update ---
            if self.total_steps % self.target_update_freq == 0:
                self.target_q_net.load_state_dict(self.online_q_net.state_dict())

            # --- Decay temperature ---
            self.mcts.temperature = max(0.1, self.mcts.temperature * self.temperature_decay)

            # --- Logging ---
            ep_time = time.time() - ep_start
            self.total_episodes += 1
            if episode_data["victory"]:
                self.total_wins += 1

            log_entry = {
                "episode": self.total_episodes,
                "total_steps": self.total_steps,
                "reward": episode_data["total_reward"],
                "length": episode_data["length"],
                "victory": episode_data["victory"],
                "zombies_killed": episode_data["zombies_killed"],
                "boltzmann_tau": self._get_boltzmann_tau(),
                "temperature": self.mcts.temperature,
                "difficulty": self.difficulty,
                "num_sims": self.num_simulations,
                "curriculum_stage": self._curriculum_stage,
                "time": ep_time,
                **train_metrics,
            }
            self.training_log.append(log_entry)

            # Print progress
            if (episode + 1) % 1 == 0:
                recent = self.training_log[-10:]
                avg_reward = np.mean([e["reward"] for e in recent])
                avg_length = np.mean([e["length"] for e in recent])
                win_rate = np.mean([e["victory"] for e in recent])
                avg_kills = np.mean([e["zombies_killed"] for e in recent])

                stage_str = (
                    f"S{self._curriculum_stage}/{len(self.curriculum)} d{self.difficulty} sim{self.num_simulations} | "
                    if self.curriculum else ""
                )
                # Calculate plant usage stats
                plant_counts = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0} # 1-6 are plant types
                for act in episode_data["actions"]:
                    if act > 0:
                        p_idx = ((act - 1) // 45) + 1 # 45 tiles (ROWS*COLS)
                        if p_idx in plant_counts:
                            plant_counts[p_idx] += 1
                
                plant_names = {1:"Sun", 2:"Pea", 3:"Wall", 4:"Snow", 5:"Cherry", 6:"Repeat"}
                used_plants = [(plant_names[k], v) for k, v in plant_counts.items() if v > 0]
                used_plants.sort(key=lambda x: x[1])
                
                least_used = used_plants[0][0] if used_plants else "None"
                most_used = used_plants[-1][0] if used_plants else "None"

                print(
                    f"Ep {self.total_episodes:>5d} | "
                    f"Wins {self.total_wins:>4d} | "
                    f"{stage_str}"
                    f"EpR {episode_data['total_reward']:>7.1f} | "
                    f"AvgR {avg_reward:>7.1f} | "
                    f"EpK {episode_data['zombies_killed']:>3d} | "
                    f"AvgK {avg_kills:>5.1f} | "
                    f"τ {self._get_boltzmann_tau():.2f} | "
                    f"Fav: {most_used} | "
                    f"{ep_time:.1f}s"
                )

            # --- Evaluation ---
            if (episode + 1) % self.eval_freq == 0:
                eval_result = self._evaluate()
                self.eval_log.append(eval_result)

                print(f"\n  [EVAL] Win rate: {eval_result['win_rate']:.1%} | "
                      f"Avg reward: {eval_result['avg_reward']:.1f} | "
                      f"Avg kills: {eval_result['avg_kills']:.1f}\n")

                if eval_result["win_rate"] > best_win_rate:
                    best_win_rate = eval_result["win_rate"]
                    self._save_checkpoint("best_win")
                
                if eval_result["avg_kills"] > best_avg_kills:
                    best_avg_kills = eval_result["avg_kills"]
                    self._save_checkpoint("best_kills")

            # --- Periodic checkpoint and Window Best-Kills Video ---
            if (episode + 1) % self.checkpoint_freq == 0:
                self._save_checkpoint(f"ep{self.total_episodes}")

                if window_episodes:
                    # Find the episode with the most kills in this window
                    best_ep = max(window_episodes, key=lambda e: e["zombies_killed"])

                    print(
                        f"\n  [VIDEO] Window eps {window_episodes[0]['ep_num']}-{window_episodes[-1]['ep_num']}: "
                        f"recording ep {best_ep['ep_num']} "
                        f"(kills={best_ep['zombies_killed']}, "
                        f"reward={best_ep['total_reward']:.1f}, "
                        f"seed={best_ep['seed']}, "
                        f"diff={best_ep['difficulty']})"
                    )

                    video_dir = Path(self.log_dir).parent / "videos" / "window_checkpoints"
                    video_dir.mkdir(parents=True, exist_ok=True)
                    video_path = str(
                        video_dir /
                        f"w{window_episodes[0]['ep_num']}-{window_episodes[-1]['ep_num']}"
                        f"_best_ep{best_ep['ep_num']}"
                        f"_kills{best_ep['zombies_killed']}.mp4"
                    )

                    self._replay_and_record(
                        best_ep["seed"],
                        best_ep["actions"],
                        video_path,
                        difficulty=best_ep["difficulty"]
                    )

                # Clear window for the next 25 episodes
                window_episodes.clear()

        # Save final
        self._save_checkpoint("final")
        self._save_logs()
        print(f"\nTraining complete! Best win rate: {best_win_rate:.1%}")


    def _self_play_episode(self, max_steps: int) -> dict:
        """Run one self-play episode using MCTS.

        Returns:
            Dict with episode statistics.
        """
        episode_seed = self.seed + self.total_episodes
        env, base_env = self._make_env()
        obs, info = env.reset(seed=episode_seed)

        ep_start = time.time()
        total_reward = 0.0
        transitions = []
        actions_taken = []
        done = False
        step = 0

        # Reset per-episode UCB visit counts for non-MCTS exploration
        self._action_visit_counts = np.zeros(self.action_dim, dtype=np.float32)

        # Fix 1: Live-update MCTS sim count each episode (with stage multiplier)
        effective_sims = self._effective_num_simulations
        self.num_simulations = effective_sims
        self.mcts.num_simulations = effective_sims

        while not done and step < max_steps:
            action_mask = base_env.get_action_mask()

            # Use MCTS exclusively — but skip when it adds no value:
            #   (a) No zombies yet → noop is optimal, no need to search.
            #   (b) All actions locked (only noop valid) → nothing to decide.
            tau = self._get_boltzmann_tau()
            zombies_present = len(base_env.engine.state.zombies) > 0
            has_placement_actions = action_mask[1:].any()
            use_mcts = zombies_present and has_placement_actions

            if use_mcts and self.num_simulations > 0:
                # MCTS search
                mcts_policy, mcts_value = self.mcts.search(base_env.engine)

                # Sample action from MCTS policy
                if self.mcts.temperature < 0.1:
                    action = int(np.argmax(mcts_policy))
                else:
                    action = int(np.random.choice(len(mcts_policy), p=mcts_policy))
            else:
                # Boltzmann + UCB exploration using Q-network.
                # Replaces ε-greedy: instead of a random coin flip, we sample
                # proportional to softmax(Q + UCB_bonus) / τ.  This means:
                #   - Better actions are always more likely to be chosen.
                #   - Under-visited plant placements get a UCB lift.
                #   - τ decay handles the explore→exploit transition.
                action = self._boltzmann_action(obs, action_mask)
                mcts_policy = None
                mcts_value = None

            # Track visit count for UCB bonus (non-MCTS steps only)
            if not use_mcts and self._action_visit_counts is not None:
                self._action_visit_counts[action] += 1.0

            # Execute action
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            total_reward += reward
            actions_taken.append(action)

            # Store transition — include next_action_mask for correct DDQN target
            next_action_mask = base_env.get_action_mask()
            transition = Transition(
                obs=obs.copy(),
                action=action,
                reward=reward,
                next_obs=next_obs.copy(),
                done=done,
                action_mask=action_mask.copy(),
                mcts_policy=mcts_policy,
                mcts_value=mcts_value,
                next_action_mask=next_action_mask.copy(),
            )
            transitions.append(transition)

            obs = next_obs
            step += 1
            self.total_steps += 1

            # --- Live in-episode progress (updates same line every 10 steps) ---
            if step % self.live_log_interval == 0 or done:
                kills = info.get("zombies_killed", 0)
                elapsed = time.time() - ep_start
                print(
                    f"\r  >> Ep {self.total_episodes + 1:>4d} | "
                    f"Step {step:>5d}/{max_steps} | "
                    f"Reward {total_reward:>8.1f} | "
                    f"Kills {kills:>4d} | "
                    f"τ {self._get_boltzmann_tau():.3f} | "
                    f"{elapsed:>5.1f}s  ",
                    end="",
                    flush=True,
                )

        # Push to replay buffer
        self.replay_buffer.push_many(transitions)

        # Move to new line after in-episode progress
        print()

        env.close()

        return {
            "total_reward": total_reward,
            "length": step,
            "victory": info.get("victory", False),
            "zombies_killed": info.get("zombies_killed", 0),
            "seed": episode_seed,
            "actions": actions_taken,
            "difficulty": self.difficulty,
        }

    def _replay_and_record(self, seed: int, actions: list[int], filepath: str, difficulty: int = 1):
        """Replay an exact sequence of actions with rendering enabled."""
        # Create environment with the matching difficulty used during play
        env, base_env = self._make_env(render_mode="rgb_array", difficulty=difficulty)
        env.reset(seed=seed)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = None

        for action in actions:
            frame = base_env.render()
            if writer is None:
                writer = cv2.VideoWriter(filepath, fourcc, 30, (frame.shape[1], frame.shape[0]))
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            env.step(action)
        
        # Capture final frame and freeze for 2 seconds
        frame = base_env.render()
        if writer is not None:
            bgr_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            for _ in range(60):
                writer.write(bgr_frame)
            writer.release()
        
        env.close()

    def _train_step(self) -> dict:
        """Perform one training step on a batch from the replay buffer.

        Updates both the Q-network (DDQN) and the policy-value network.

        Returns:
            Dict with loss metrics.
        """
        # Ensure networks are in training mode (dropout active, BN uses batch stats)
        self.online_q_net.train()
        self.policy_value_net.train()

        batch = self.replay_buffer.sample_numpy(self.batch_size)

        obs_t = torch.FloatTensor(batch["obs"]).to(self.device)
        actions_t = torch.LongTensor(batch["actions"]).to(self.device)
        rewards_t = torch.FloatTensor(batch["rewards"]).to(self.device)
        next_obs_t = torch.FloatTensor(batch["next_obs"]).to(self.device)
        dones_t = torch.FloatTensor(batch["dones"]).to(self.device)
        masks_t = torch.BoolTensor(batch["action_masks"]).to(self.device)

        weights = torch.ones(self.batch_size).to(self.device)
        if "weights" in batch:
            weights = torch.FloatTensor(batch["weights"]).to(self.device)

        # ===== DDQN Loss =====
        # Use next_action_mask if available (more correct: greedy action must be legal)
        next_masks_t = None
        if "next_action_masks" in batch:
            next_masks_t = torch.BoolTensor(batch["next_action_masks"]).to(self.device)

        with torch.amp.autocast("cuda", enabled=self.use_amp):
            # Current Q-values for taken actions
            current_q = self.online_q_net(obs_t, masks_t)
            current_q_values = current_q.gather(1, actions_t.unsqueeze(1)).squeeze(1)

            # Double DQN: use online net to select actions, target net to evaluate
            # Pass next_masks_t so the greedy next action is guaranteed to be legal
            with torch.no_grad():
                next_q_online = self.online_q_net(next_obs_t, next_masks_t)
                next_actions = next_q_online.argmax(dim=1)
                next_q_target = self.target_q_net(next_obs_t, next_masks_t)
                next_q_values = next_q_target.gather(1, next_actions.unsqueeze(1)).squeeze(1)

                # Bellman target
                target_q = rewards_t + self.gamma * next_q_values * (1.0 - dones_t)

            # Weighted Huber loss
            td_errors = target_q - current_q_values
            q_loss = (weights * F.smooth_l1_loss(current_q_values, target_q, reduction="none")).mean()

        self.q_optimizer.zero_grad(set_to_none=True)
        self.q_scaler.scale(q_loss).backward()
        self.q_scaler.unscale_(self.q_optimizer)
        torch.nn.utils.clip_grad_norm_(self.online_q_net.parameters(), max_norm=10.0)
        self.q_scaler.step(self.q_optimizer)
        self.q_scaler.update()

        # Update priorities
        if "indices" in batch:
            self.replay_buffer.update_priorities(
                batch["indices"], td_errors.detach().cpu().numpy()
            )

        # ===== Policy-Value Network Loss =====
        pv_loss_total = torch.tensor(0.0).to(self.device)
        policy_loss_val = 0.0
        value_loss_val = 0.0

        if "mcts_policies" in batch:
            mcts_policies_t = torch.FloatTensor(batch["mcts_policies"]).to(self.device)
            # mcts_mask: True where transitions have real MCTS data
            mcts_mask_t = None
            if "mcts_mask" in batch:
                mcts_mask_t = torch.BoolTensor(batch["mcts_mask"]).to(self.device)

            # Only update policy-value net when enough real MCTS samples exist
            # (guards against noisy gradients when MCTS ratio is very low)
            n_real_mcts = int(mcts_mask_t.sum()) if mcts_mask_t is not None else self.batch_size
            if n_real_mcts >= 4:
                with torch.amp.autocast("cuda", enabled=self.use_amp):
                    logits, values = self.policy_value_net(obs_t, masks_t)

                    # Policy loss: cross-entropy on confirmed MCTS transitions only
                    log_probs = F.log_softmax(logits, dim=1)
                    if mcts_mask_t is not None and mcts_mask_t.any():
                        real_logprobs = log_probs[mcts_mask_t]
                        real_policies = mcts_policies_t[mcts_mask_t]
                        policy_loss = -(real_policies * real_logprobs).sum(dim=1).mean()
                    else:
                        policy_loss = -(mcts_policies_t * log_probs).sum(dim=1).mean()

                    # Value loss: dynamic normalization so value head learns meaningful gradients
                    # (avoids magic constant 200 — adapts to the actual reward scale in the batch)
                    with torch.no_grad():
                        reward_scale = max(rewards_t.abs().max().item(), 50.0) * 4.0
                        value_targets = torch.clamp(
                            target_q.unsqueeze(1) / reward_scale, -1.0, 1.0
                        )

                    value_loss = F.smooth_l1_loss(values, value_targets)

                    pv_loss_total = (
                        self.mcts_policy_weight * policy_loss + value_loss
                    )

                self.pv_optimizer.zero_grad(set_to_none=True)
                self.pv_scaler.scale(pv_loss_total).backward()
                self.pv_scaler.unscale_(self.pv_optimizer)
                torch.nn.utils.clip_grad_norm_(self.policy_value_net.parameters(), max_norm=10.0)
                self.pv_scaler.step(self.pv_optimizer)
                self.pv_scaler.update()

                policy_loss_val = policy_loss.item()
                value_loss_val = value_loss.item()

        return {
            "q_loss": q_loss.item(),
            "policy_loss": policy_loss_val,
            "value_loss": value_loss_val,
        }

    def _evaluate(self) -> dict:
        """Evaluate the agent without MCTS (pure network).

        Returns:
            Dict with evaluation metrics.
        """
        env, base_env = self._make_env()

        rewards = []
        victories = 0
        total_kills = 0

        for ep in range(self.eval_episodes):
            obs, info = env.reset(seed=self.seed + 100000 + ep)
            total_reward = 0.0
            done = False

            while not done:
                mask = base_env.get_action_mask()
                action = self.online_q_net.predict_action(obs, mask, epsilon=0.0)
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                total_reward += reward

            rewards.append(total_reward)
            if info.get("victory", False):
                victories += 1
            total_kills += info.get("zombies_killed", 0)

        env.close()

        return {
            "episode": self.total_episodes,
            "total_steps": self.total_steps,
            "win_rate": victories / self.eval_episodes,
            "avg_reward": float(np.mean(rewards)),
            "std_reward": float(np.std(rewards)),
            "avg_kills": total_kills / self.eval_episodes,
        }

    def _save_checkpoint(self, name: str):
        """Save model checkpoints."""
        path = Path(self.checkpoint_dir)

        torch.save(
            self.online_q_net.state_dict(),
            path / f"ddqn_online_{name}.pt",
        )
        torch.save(
            self.target_q_net.state_dict(),
            path / f"ddqn_target_{name}.pt",
        )
        torch.save(
            self.policy_value_net.state_dict(),
            path / f"policy_value_{name}.pt",
        )

        # Save optimizer states
        torch.save(
            {
                "q_optimizer": self.q_optimizer.state_dict(),
                "pv_optimizer": self.pv_optimizer.state_dict(),
                "total_steps": self.total_steps,
                "total_episodes": self.total_episodes,
                "total_wins": self.total_wins,
                "temperature": self.mcts.temperature,
                "epsilon_stage_start_steps": self._epsilon_stage_start_steps,
                "cur_stage_idx": self._cur_stage_idx,
                "cur_stage_ep": self._cur_stage_ep,
                # Boltzmann tau state — keeps exploration schedule correct on resume
                "boltzmann_tau_start": self.boltzmann_tau_start,
                "boltzmann_tau_end": self.boltzmann_tau_end,
            },
            path / f"training_state_{name}.pt",
        )

    def _save_logs(self):
        """Save training logs to JSON."""
        path = Path(self.log_dir)

        with open(path / "training_log.json", "w") as f:
            json.dump(self.training_log, f, indent=2, default=str)

        with open(path / "eval_log.json", "w") as f:
            json.dump(self.eval_log, f, indent=2, default=str)

    def load_checkpoint(self, name: str):
        """Load model from checkpoint."""
        path = Path(self.checkpoint_dir)

        self.online_q_net.load_state_dict(
            torch.load(path / f"ddqn_online_{name}.pt", map_location=self.device)
        )
        self.target_q_net.load_state_dict(
            torch.load(path / f"ddqn_target_{name}.pt", map_location=self.device)
        )
        self.policy_value_net.load_state_dict(
            torch.load(path / f"policy_value_{name}.pt", map_location=self.device)
        )

        state = torch.load(path / f"training_state_{name}.pt", map_location=self.device)
        self.q_optimizer.load_state_dict(state["q_optimizer"])
        self.pv_optimizer.load_state_dict(state["pv_optimizer"])
        self.total_steps = state["total_steps"]
        self.total_episodes = state["total_episodes"]
        self.total_wins = state.get("total_wins", 0)
        self.mcts.temperature = state["temperature"]
        self._epsilon_stage_start_steps = state.get("epsilon_stage_start_steps", 0)
        self._cur_stage_idx = state.get("cur_stage_idx", self._cur_stage_idx)
        self._cur_stage_ep = state.get("cur_stage_ep", self._cur_stage_ep)