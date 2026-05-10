"""Monte Carlo Tree Search with neural network guidance (AlphaZero-style).

Implements PUCT-based MCTS that uses a policy+value network to:
  - Bias tree expansion with learned priors P(s, a)
  - Evaluate leaf nodes with V(s) instead of random rollouts

The search generates an improved policy π_MCTS from visit counts,
which is then used as the training target for the neural network.

Reference:
    Silver et al. (2017): "Mastering the game of Go without human knowledge"
    Silver et al. (2018): "A general reinforcement learning algorithm
                           that masters chess, shogi, and Go through self-play"
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from pvz_rl.sim.game import PvZEngine
from .simulator_wrapper import SimulatorWrapper

_NEG_INF = -np.inf


class MCTSNode:
    """A node in the MCTS search tree.

    Each node stores:
        - Visit count N(s, a) for each action
        - Total value W(s, a) for each action
        - Mean value Q(s, a) = W(s, a) / N(s, a)
        - Prior probability P(s, a) from the neural network
        - Children: mapping from action -> MCTSNode
    """

    __slots__ = [
        "state_engine", "parent", "parent_action", "is_terminal",
        "terminal_value", "n_actions", "visit_count", "total_value",
        "prior", "children", "action_mask", "expanded", "_total_visits",
    ]

    def __init__(
        self,
        state_engine: PvZEngine,
        parent: Optional[MCTSNode] = None,
        parent_action: int = -1,
        n_actions: int = 271,
    ):
        self.state_engine = state_engine
        self.parent = parent
        self.parent_action = parent_action
        self.n_actions = n_actions
        self.is_terminal = SimulatorWrapper.is_terminal(state_engine.state)
        self.terminal_value = SimulatorWrapper.get_value(state_engine.state)

        # Statistics arrays — pre-allocated once, updated in-place
        self.visit_count = np.zeros(n_actions, dtype=np.float32)
        self.total_value = np.zeros(n_actions, dtype=np.float32)
        self.prior = np.zeros(n_actions, dtype=np.float32)
        self.children: dict[int, MCTSNode] = {}
        self.action_mask = SimulatorWrapper.get_action_mask(state_engine.state)
        self.expanded = False
        # Maintain running sum to avoid calling .sum() each selection step
        self._total_visits: float = 0.0

    @property
    def total_visits(self) -> float:
        return self._total_visits

    def q_values_masked(self) -> np.ndarray:
        """Compute Q(s, a) only for visited actions; zero elsewhere.
        Avoids full array allocation for the common unvisited case.
        """
        q = np.where(
            self.visit_count > 0,
            self.total_value / np.where(self.visit_count > 0, self.visit_count, 1.0),
            0.0,
        )
        return q


class MCTS:
    """Monte Carlo Tree Search with neural network guidance.

    Args:
        network: A PvZDualNet (or any model implementing .predict()).
        num_simulations: Number of MCTS simulations per search.
        c_puct: Exploration constant for PUCT formula.
        dirichlet_alpha: Alpha for Dirichlet noise at root (0 = no noise).
        dirichlet_epsilon: Mix weight for Dirichlet noise.
        temperature: Temperature for action selection from visit counts.
        action_dim: Size of the action space.
    """

    def __init__(
        self,
        network,
        num_simulations: int = 50,
        c_puct: float = 1.5,
        dirichlet_alpha: float = 0.3,
        dirichlet_epsilon: float = 0.25,
        temperature: float = 1.0,
        action_dim: int = 271,
    ):
        self.network = network
        self.num_simulations = num_simulations
        self.c_puct = c_puct
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_epsilon = dirichlet_epsilon
        self.temperature = temperature
        self.action_dim = action_dim

    def search(self, root_engine: PvZEngine) -> tuple[np.ndarray, float]:
        """Run MCTS from the given state and return improved policy.

        Args:
            root_engine: The current game engine (will be cloned, not modified).

        Returns:
            policy: (action_dim,) probability distribution from visit counts
            root_value: Estimated value of root state
        """
        root = MCTSNode(
            state_engine=SimulatorWrapper.clone_engine(root_engine),
            n_actions=self.action_dim,
        )

        # Expand root and inject Dirichlet noise
        self._expand(root)
        # Apply Dirichlet noise only to valid actions (more principled than
        # noising all actions and re-masking, which biases the distribution).
        if self.dirichlet_alpha > 0 and root.action_mask.any():
            valid_count = int(root.action_mask.sum())
            noise = np.zeros(root.n_actions, dtype=np.float32)
            noise[root.action_mask] = np.random.dirichlet(
                [self.dirichlet_alpha] * valid_count
            )
            root.prior = (
                (1.0 - self.dirichlet_epsilon) * root.prior
                + self.dirichlet_epsilon * noise
            )
            root.prior[~root.action_mask] = 0.0
            s = root.prior.sum()
            if s > 0:
                root.prior /= s

        c_puct = self.c_puct  # local cache avoids attribute lookup in tight loop

        # ── Main simulation loop ────────────────────────────────────────────
        for _ in range(self.num_simulations):
            node = root
            search_path = [node]

            # --- Selection: descend until unexpanded or terminal ---
            while node.expanded and not node.is_terminal:
                action = self._select_action(node, c_puct)
                child = node.children.get(action)
                if child is None:
                    child_engine = SimulatorWrapper.clone_engine(node.state_engine)
                    SimulatorWrapper.simulate_action(child_engine, action)
                    child = MCTSNode(
                        state_engine=child_engine,
                        parent=node,
                        parent_action=action,
                        n_actions=node.n_actions,
                    )
                    node.children[action] = child
                node = child
                search_path.append(node)

            # --- Evaluation ---
            if node.is_terminal:
                value = node.terminal_value
            else:
                self._expand(node)
                obs = SimulatorWrapper.get_observation(node.state_engine.state)
                _, value = self.network.predict(obs, node.action_mask)

            # --- Backup (inline for speed) ---
            for i in range(len(search_path) - 1):
                n = search_path[i]
                act = search_path[i + 1].parent_action
                if act >= 0:
                    n.visit_count[act] += 1.0
                    n.total_value[act] += value
                    n._total_visits += 1.0

        # --- Extract policy from visit counts ---
        return self._get_policy(root), self._root_value(root)

    # ── Private helpers ─────────────────────────────────────────────────────

    def _expand(self, node: MCTSNode) -> None:
        """Set prior probabilities from the neural network."""
        if node.is_terminal:
            return
        obs = SimulatorWrapper.get_observation(node.state_engine.state)
        probs, _ = self.network.predict(obs, node.action_mask)
        node.prior = probs  # already masked + normalised by network.predict
        node.prior[~node.action_mask] = 0.0
        s = node.prior.sum()
        if s > 0:
            node.prior /= s
        else:
            m = node.action_mask
            node.prior[m] = 1.0 / m.sum()
        node.expanded = True

    @staticmethod
    def _select_action(node: MCTSNode, c_puct: float) -> int:
        """PUCT selection — fully vectorised, no Python loops."""
        # Q(s,a): safe divide avoids per-element branch
        q = np.where(
            node.visit_count > 0,
            node.total_value / np.where(node.visit_count > 0, node.visit_count, 1.0),
            0.0,
        )
        sqrt_n = math.sqrt(node._total_visits) if node._total_visits > 0 else 1.0
        puct = c_puct * node.prior * sqrt_n / (1.0 + node.visit_count)
        scores = q + puct
        scores[~node.action_mask] = _NEG_INF
        return int(np.argmax(scores))

    def _get_policy(self, root: MCTSNode) -> np.ndarray:
        """Extract policy from root visit counts (no unnecessary copy)."""
        visits = root.visit_count
        if self.temperature < 0.01:
            policy = np.zeros(root.n_actions, dtype=np.float32)
            policy[int(np.argmax(visits))] = 1.0
            return policy
        visits_temp = visits ** (1.0 / self.temperature)
        total = visits_temp.sum()
        if total > 0:
            return visits_temp / total
        mask = root.action_mask
        policy = np.zeros(root.n_actions, dtype=np.float32)
        if mask.any():
            policy[mask] = 1.0 / mask.sum()
        return policy

    @staticmethod
    def _root_value(root: MCTSNode) -> float:
        mask = root.action_mask
        if not mask.any():
            return 0.0
        vc = root.visit_count[mask]
        tv = root.total_value[mask]
        visited = vc > 0
        if not visited.any():
            return 0.0
        return float((tv[visited] / vc[visited]).mean())
