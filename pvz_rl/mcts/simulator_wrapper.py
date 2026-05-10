"""Simulator wrapper for MCTS tree search.

Allows MCTS to simulate forward from any game state without
affecting the real environment. Uses deep-copy of PvZEngine state.

Key operations:
    - clone_engine(): Deep copy the current engine for branching
    - simulate_action(): Apply action and tick forward
    - get_observation(): Extract observation vector from state
    - is_terminal(): Check if game ended
"""

from __future__ import annotations

import copy

import numpy as np

from pvz_rl.sim.constants import (
    COLS,
    NUM_PLANT_TYPES,
    PLANT_STATS,
    ROWS,
    PlantType,
)
from pvz_rl.sim.game import PvZEngine, GameState

# ── Normalisation constants (must match env.py) ──────────────────────────────
_MAX_SUN = 2000.0
_MAX_HP = 4000.0
_MAX_ZOMBIE_HP = 1500.0
_MAX_COOLDOWN = 1500.0

# Build once at import time — reused across all calls
_PLANT_TYPES: list[PlantType] = [pt for pt in PlantType if pt != PlantType.NONE]
_N_CELLS = ROWS * COLS                          # 45
_ACTION_DIM = 1 + NUM_PLANT_TYPES * _N_CELLS   # 271

# Precompute plant stats arrays for vectorised action-mask generation
_PLANT_COSTS = np.array([PLANT_STATS[pt]["cost"] for pt in _PLANT_TYPES], dtype=np.float32)
_PLANT_HP_MAX = np.array([PLANT_STATS[pt]["hp"]  for pt in _PLANT_TYPES], dtype=np.float32)

# (plant_idx, row, col) → flat action index, pre-built lookup table
_ACTION_IDX = np.zeros((NUM_PLANT_TYPES, ROWS, COLS), dtype=np.int32)
for _pi in range(NUM_PLANT_TYPES):
    for _r in range(ROWS):
        for _c in range(COLS):
            _ACTION_IDX[_pi, _r, _c] = 1 + _pi * _N_CELLS + _r * COLS + _c

# Precompute per-plant-type grid-sized index arrays for fast mask filling
_PLANT_TYPE_FLAT_INDICES = [
    1 + pi * _N_CELLS + np.arange(_N_CELLS, dtype=np.int32)
    for pi in range(NUM_PLANT_TYPES)
]


class SimulatorWrapper:
    """Wrapper around PvZEngine for MCTS simulation."""

    def __init__(self, difficulty: int = 1):
        self.difficulty = difficulty
        self.action_dim = _ACTION_DIM

    @staticmethod
    def clone_engine(engine: PvZEngine) -> PvZEngine:
        """Deep-copy an engine for tree branching."""
        return copy.deepcopy(engine)

    @staticmethod
    def simulate_action(engine: PvZEngine, action: int) -> GameState:
        """Apply an action and advance one tick."""
        if action == 0:
            engine.do_nothing()
        else:
            a = action - 1
            plant_idx = a // _N_CELLS
            remainder = a % _N_CELLS
            row = remainder // COLS
            col = remainder % COLS
            if 0 <= plant_idx < NUM_PLANT_TYPES:
                engine.try_plant(_PLANT_TYPES[plant_idx], row, col)
        engine.step()
        return engine.state

    @staticmethod
    def get_observation(state: GameState) -> np.ndarray:
        """Extract a flat observation vector from a GameState.

        Matches PvZSimEnv + FlattenDictObs (keys sorted alphabetically):
          cooldowns | grid | grid_hp | sun | wave_progress | zombie_map
        """
        # ── Cooldowns ────────────────────────────────────────────────────────
        cooldowns = np.array(
            [min(state.plant_cooldowns.get(pt, 0) / _MAX_COOLDOWN, 1.0) for pt in _PLANT_TYPES],
            dtype=np.float32,
        )

        # ── Grid & grid_hp (single pass over plants) ─────────────────────────
        grid = np.zeros(_N_CELLS, dtype=np.float32)
        grid_hp = np.zeros(_N_CELLS, dtype=np.float32)
        for plant in state.plants:
            if plant.hp > 0:
                idx = plant.row * COLS + plant.col
                grid[idx] = float(int(plant.ptype))
                grid_hp[idx] = plant.hp / _PLANT_HP_MAX[int(plant.ptype) - 1]

        # ── Sun ───────────────────────────────────────────────────────────────
        sun = np.array([min(state.sun / _MAX_SUN, 1.0)], dtype=np.float32)

        # ── Wave progress ─────────────────────────────────────────────────────
        total_waves = max(len(state.wave_schedule), 1)
        wp = np.array([state.next_wave_idx / total_waves], dtype=np.float32)

        # ── Zombie map ────────────────────────────────────────────────────────
        zombie_map = np.zeros(_N_CELLS, dtype=np.float32)
        for z in state.zombies:
            if z.hp > 0:
                c = max(0, min(COLS - 1, int(z.x)))
                zombie_map[z.row * COLS + c] += z.hp / _MAX_ZOMBIE_HP

        return np.concatenate([cooldowns, grid, grid_hp, sun, wp, zombie_map])

    @staticmethod
    def get_action_mask(state: GameState) -> np.ndarray:
        """Compute a valid-action boolean mask from a GameState.

        Vectorised: avoids nested Python loops by computing per-plant-type
        masks in bulk and using precomputed flat index arrays.
        """
        mask = np.zeros(_ACTION_DIM, dtype=bool)
        mask[0] = True  # noop always valid

        occupied = set(state.grid.keys())  # (row, col) pairs

        for i, pt in enumerate(_PLANT_TYPES):
            stats = PLANT_STATS[pt]
            if state.sun < stats["cost"]:
                continue
            if state.plant_cooldowns.get(pt, 0) > 0:
                continue
            # Mark all empty cells for this plant type
            base = _PLANT_TYPE_FLAT_INDICES[i]  # array of 45 action indices
            for r in range(ROWS):
                for c in range(COLS):
                    if (r, c) not in occupied:
                        mask[base[r * COLS + c]] = True
        return mask

    @staticmethod
    def is_terminal(state: GameState) -> bool:
        return state.game_over or state.victory

    @staticmethod
    def get_value(state: GameState) -> float:
        if state.victory:
            return 1.0
        if state.game_over:
            return -1.0
        return 0.0
