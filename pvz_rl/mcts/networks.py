"""Dual-head Policy+Value network for MCTS-guided RL.

Architecture (AlphaZero-style):
    Input:   Flattened PvZ observation vector
    Encoder: MLP backbone with residual blocks (SiLU activations + Dropout)
    Policy:  Logits over action space with action masking
    Value:   Scalar estimate V(s) ∈ [-1, 1]  (zero-biased init)

Networks:
    PvZDualNet   — policy + value head (used by MCTS)
    DuelingDDQN  — dueling Q-network with deeper streams
    FactoredDDQN — factored Q(s,plant,cell) = V(s) + A_plant + A_cell
                   Better inductive bias for the plant-placement action space.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional


class ResidualBlock(nn.Module):
    """Residual MLP block: x + MLP(x)  with SiLU + Dropout."""

    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(x + self.net(x))


class PvZDualNet(nn.Module):
    """Dual-head network outputting policy logits and state value.

    Used by MCTS to:
      - Provide prior probabilities P(s, a) for tree expansion
      - Evaluate leaf nodes with V(s)

    Changes vs original:
      - ReLU → SiLU throughout
      - Dropout(0.1) inside ResidualBlocks
      - Value head: zero-biased init for stable early training
      - Policy masking uses -1e8 (compatible with AMP half-precision)

    Args:
        obs_dim:        Observation vector size
        action_dim:     Number of discrete actions
        hidden_dim:     Hidden layer width (default: 256)
        num_res_blocks: Number of residual blocks (default: 4)
    """

    def __init__(
        self,
        obs_dim: int = 144,
        action_dim: int = 271,
        hidden_dim: int = 256,
        num_res_blocks: int = 4,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim

        # Shared encoder backbone
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )

        # Residual blocks
        self.res_blocks = nn.Sequential(
            *[ResidualBlock(hidden_dim) for _ in range(num_res_blocks)]
        )

        # Policy head: outputs logits over actions
        self.policy_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, action_dim),
        )

        # Value head: outputs scalar V(s) ∈ [-1, 1]
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Tanh(),
        )

        # Zero-biased value head init → near-zero outputs early in training,
        # preventing the value network from dominating the policy update.
        nn.init.uniform_(self.value_head[-2].weight, -0.01, 0.01)
        nn.init.zeros_(self.value_head[-2].bias)

    def forward(
        self, obs: torch.Tensor, action_mask: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            obs:         (batch, obs_dim) observation tensor
            action_mask: (batch, action_dim) boolean mask (True=valid)

        Returns:
            policy_logits: (batch, action_dim) masked logits
            value:         (batch, 1) state value
        """
        x = self.encoder(obs)
        x = self.res_blocks(x)

        logits = self.policy_head(x)
        if action_mask is not None:
            invalid_value = torch.finfo(logits.dtype).min
            logits = logits.masked_fill(~action_mask, invalid_value)

        value = self.value_head(x)
        return logits, value

    def predict(
        self,
        obs_np: np.ndarray,
        action_mask_np: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, float]:
        """Predict policy probabilities and value from numpy arrays.

        Args:
            obs_np:         (obs_dim,) numpy observation
            action_mask_np: (action_dim,) boolean mask

        Returns:
            policy_probs: (action_dim,) probability distribution
            value:        scalar float
        """
        self.eval()
        with torch.no_grad():
            device = next(self.parameters()).device
            obs_t = torch.FloatTensor(obs_np).unsqueeze(0).to(device)
            mask_t = (
                torch.BoolTensor(action_mask_np).unsqueeze(0).to(device)
                if action_mask_np is not None else None
            )
            logits, value = self(obs_t, mask_t)
            probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
            val = value.item()
        return probs, val


class DuelingDDQN(nn.Module):
    """Dueling Double DQN with SiLU activations and deeper V/A streams.

    Decomposes Q(s,a) = V(s) + A(s,a) - mean(A(s,·))

    Changes vs original:
      - ReLU → SiLU
      - Value and advantage streams each have an extra hidden layer
      - predict_action handles both numpy arrays and torch tensors

    Args:
        obs_dim:    Observation vector size
        action_dim: Number of discrete actions
        hidden_dim: Hidden layer width
        num_layers: Number of shared hidden layers
    """

    def __init__(
        self,
        obs_dim: int = 144,
        action_dim: int = 271,
        hidden_dim: int = 256,
        num_layers: int = 3,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim

        # Shared feature encoder
        layers = [nn.Linear(obs_dim, hidden_dim), nn.SiLU()]
        for _ in range(num_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.SiLU()])
        self.features = nn.Sequential(*layers)

        # Value stream: V(s) — extra hidden layer vs original
        self.value_stream = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        # Advantage stream: A(s, a) — extra hidden layer vs original
        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, action_dim),
        )

    def forward(
        self, obs: torch.Tensor, action_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Compute Q-values.

        Args:
            obs:         (batch, obs_dim)
            action_mask: (batch, action_dim) boolean, True=valid

        Returns:
            q_values: (batch, action_dim)
        """
        features = self.features(obs)
        value = self.value_stream(features)
        advantage = self.advantage_stream(features)

        q = value + advantage - advantage.mean(dim=-1, keepdim=True)

        if action_mask is not None:
            invalid_value = torch.finfo(q.dtype).min
            q = q.masked_fill(~action_mask, invalid_value)
        return q

    def predict_action(
        self,
        obs_np,
        action_mask_np=None,
        epsilon: float = 0.0,
    ) -> int:
        """Select action using ε-greedy policy (used during evaluation)."""
        if np.random.random() < epsilon:
            if action_mask_np is not None:
                mask_arr = action_mask_np.numpy() if isinstance(action_mask_np, torch.Tensor) else action_mask_np
                valid = np.where(mask_arr)[0]
                return int(np.random.choice(valid))
            return int(np.random.randint(self.action_dim))

        self.eval()
        device = next(self.parameters()).device
        with torch.no_grad():
            if isinstance(obs_np, torch.Tensor):
                obs_t = obs_np.unsqueeze(0).to(device) if obs_np.dim() == 1 else obs_np.to(device)
            else:
                obs_t = torch.FloatTensor(obs_np).unsqueeze(0).to(device)

            mask_t = None
            if action_mask_np is not None:
                if isinstance(action_mask_np, torch.Tensor):
                    mask_t = action_mask_np.unsqueeze(0).to(device).bool() if action_mask_np.dim() == 1 else action_mask_np.to(device).bool()
                else:
                    mask_t = torch.BoolTensor(action_mask_np).unsqueeze(0).to(device)

            q = self(obs_t, mask_t)
            return int(q.argmax(dim=-1).item())


class FactoredDDQN(nn.Module):
    """Factored DDQN: Q(s, plant, cell) = V(s) + A_plant(s,p) + A_cell(s,c).

    Exploits the factored structure of PvZ's placement action space:
      - Separate plant-type advantage head  A_plant(s, p)
      - Separate grid-cell advantage head   A_cell(s, c)

    This dramatically reduces the parameter count vs a flat DuelingDDQN
    (n_plants + n_cells heads instead of n_plants × n_cells), and forces
    the network to generalize across plant types and grid positions
    independently — matching the real structure of the decision.

    Action encoding (must match PvZSimEnv):
        action 0           → noop
        action 1..P×C      → flatten(plant_idx, cell_idx)

    Args:
        obs_dim:    Observation vector size
        n_plants:   Number of plant types (NUM_PLANT_TYPES from constants)
        n_cells:    Grid cells = ROWS × COLS
        hidden_dim: Hidden layer width
        num_layers: Number of shared hidden layers
    """

    def __init__(
        self,
        obs_dim: int = 144,
        n_plants: int = 6,
        n_cells: int = 45,
        hidden_dim: int = 256,
        num_layers: int = 3,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.n_plants = n_plants
        self.n_cells = n_cells
        self.action_dim = 1 + n_plants * n_cells

        # Shared feature encoder
        layers = [nn.Linear(obs_dim, hidden_dim), nn.SiLU()]
        for _ in range(num_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.SiLU()])
        self.features = nn.Sequential(*layers)

        # Scalar state-value V(s)
        self.value_head = nn.Linear(hidden_dim, 1)

        # Factored advantage heads
        self.plant_adv_head = nn.Linear(hidden_dim, n_plants)   # A_plant(s, p)
        self.cell_adv_head  = nn.Linear(hidden_dim, n_cells)    # A_cell(s, c)
        self.noop_head      = nn.Linear(hidden_dim, 1)          # A_noop(s)

    def forward(
        self, obs: torch.Tensor, action_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Compute factored Q-values and flatten to (batch, action_dim)."""
        features = self.features(obs)
        value   = self.value_head(features)           # (B, 1)
        a_plant = self.plant_adv_head(features)       # (B, n_plants)
        a_cell  = self.cell_adv_head(features)        # (B, n_cells)
        a_noop  = self.noop_head(features)            # (B, 1)

        # Outer sum: q_place[b, p, c] = value + a_plant[p] + a_cell[c]
        q_place = value.unsqueeze(2) + a_plant.unsqueeze(2) + a_cell.unsqueeze(1)
        # Centre advantages
        q_place = q_place - q_place.mean(dim=(1, 2), keepdim=True)

        q_noop = value + a_noop                       # (B, 1)
        q_flat = torch.cat([q_noop, q_place.reshape(obs.shape[0], -1)], dim=1)

        if action_mask is not None:
            invalid_value = torch.finfo(q_flat.dtype).min
            q_flat = q_flat.masked_fill(~action_mask, invalid_value)
        return q_flat

    def predict_action(
        self,
        obs_np,
        action_mask_np=None,
        epsilon: float = 0.0,
    ) -> int:
        """Select action using ε-greedy policy (used during evaluation)."""
        if np.random.random() < epsilon:
            if action_mask_np is not None:
                mask_arr = action_mask_np.numpy() if isinstance(action_mask_np, torch.Tensor) else action_mask_np
                valid = np.where(mask_arr)[0]
                return int(np.random.choice(valid))
            return int(np.random.randint(self.action_dim))

        self.eval()
        device = next(self.parameters()).device
        with torch.no_grad():
            if isinstance(obs_np, torch.Tensor):
                obs_t = obs_np.unsqueeze(0).to(device) if obs_np.dim() == 1 else obs_np.to(device)
            else:
                obs_t = torch.FloatTensor(obs_np).unsqueeze(0).to(device)

            mask_t = None
            if action_mask_np is not None:
                if isinstance(action_mask_np, torch.Tensor):
                    mask_t = action_mask_np.unsqueeze(0).to(device).bool() if action_mask_np.dim() == 1 else action_mask_np.to(device).bool()
                else:
                    mask_t = torch.BoolTensor(action_mask_np).unsqueeze(0).to(device)

            q = self(obs_t, mask_t)
            return int(q.argmax(dim=-1).item())
