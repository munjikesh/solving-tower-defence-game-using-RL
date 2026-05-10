# PvZ RL - Plants vs Zombies Reinforcement Learning

A reinforcement learning framework for training intelligent agents to play Plants vs Zombies using both a custom Pygame simulator and real-time Steam gameplay capture.

## 🎮 Features

- **Dual Environment Support**: Train on a custom Pygame simulator or the original Steam version of PvZ
- **Multiple RL Algorithms**: Support for stable-baselines3 agents (PPO, DQN, etc.) and custom MCTS implementations
- **Advanced Training Methods**:
  - MCTS (Monte Carlo Tree Search) with neural network guidance
  - Hybrid training combining simulation and real-game data
  - Reward shaping and customizable reward functions
- **Real-time Gameplay Integration**: Direct integration with Steam PvZ via screen capture and input simulation
- **Visualization & Monitoring**: TensorBoard logging, episode recording, and performance tracking
- **Experiment Tracking**: YAML-based configuration system for reproducible experiments

## 📋 Requirements

- **Python**: >= 3.10
- **Core Dependencies**:
  - `gymnasium` >= 0.29 (RL environment framework)
  - `torch` >= 2.0 (deep learning)
  - `stable-baselines3` >= 2.2 (RL algorithms)
  - `pygame` >= 2.5 (simulator rendering)
  - `numpy` >= 1.24
  - `tensorboard` >= 2.14 (training visualization)
  - `pyyaml` >= 6.0 (configuration)

- **Optional (for Steam integration)**:
  - `mss` >= 9.0 (screen capture)
  - `pyautogui` >= 0.9 (input simulation)
  - `pywin32` >= 306 (Windows API)
  - `opencv-python` >= 4.8
  - `pillow` >= 10.0

## 🚀 Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd "final rl project project"
```

2. Install the package:
```bash
# Base installation
pip install -e .

# With Steam integration support
pip install -e ".[steam]"

# With development tools
pip install -e ".[dev]"
```

## 📁 Project Structure

```
pvz_rl/
├── agents/              # RL agent factory and utilities
│   ├── factory.py       # Agent creation and loading
│   ├── feature_extractors.py  # Custom feature extraction
│   └── wrappers.py      # Environment wrappers
│
├── mcts/                # Monte Carlo Tree Search implementation
│   ├── mcts.py          # Core MCTS algorithm
│   ├── networks.py      # Neural network components
│   ├── hybrid_trainer.py # Hybrid simulation+real training
│   ├── replay_buffer.py # Experience replay
│   └── simulator_wrapper.py # Environment adaptation
│
├── sim/                 # Pygame-based game simulator
│   ├── env.py           # Gymnasium environment wrapper
│   ├── game.py          # Game logic and state management
│   ├── renderer.py      # Visual rendering
│   └── constants.py     # Game parameters
│
├── steam/               # Steam PvZ integration
│   ├── env.py           # Gymnasium environment for Steam version
│   └── capture.py       # Screen capture and input handling
│
├── rewards/             # Reward shaping and functions
│   └── reward_shaping.py # Custom reward calculation
│
└── utils/               # Utility functions
    ├── helpers.py       # General utilities
    └── visualization.py # Visualization tools

scripts/                 # Training and experiment scripts
├── train.py             # Basic training script
├── train_mcts.py        # MCTS training
├── train_baselines.py   # Stable-baselines3 training
├── train_and_record_mcts.py  # Training with recording
├── train_reward_ablation.py  # Reward analysis
├── run_experiments.py    # Multi-experiment runner
├── record_ep20_fast.py   # Recording utilities
├── record_ep20_full.py
└── record_ep25.py

configs/                 # Configuration files
├── experiment_config.yaml    # Main experiment config
├── train_mcts.yaml           # MCTS training config
├── train_sim.yaml            # Simulator training config
├── train_steam.yaml          # Steam environment config

latest_run_output/       # Training outputs
├── logs/                 # TensorBoard logs
└── videos/              # Recorded episodes
    ├── all_time_best/
    └── window_checkpoints/
```

## 🎯 Quick Start

### Train with Simulator

```bash
# Train MCTS on simulated environment
python scripts/train_mcts.py --config configs/train_mcts.yaml

# Train with stable-baselines3
python scripts/train_baselines.py --config configs/train_sim.yaml
```

### Train on Steam

```bash
# Train MCTS on real Steam PvZ
python scripts/train_mcts.py --config configs/train_steam.yaml

# Record gameplay during training
python scripts/train_and_record_mcts.py --config configs/train_steam.yaml
```

### Configuration

Edit YAML files in `configs/` to customize:
- Training hyperparameters
- Network architecture
- Reward shaping parameters
- Episode length and evaluation frequency
- Logging and checkpoint settings

Example (`configs/train_mcts.yaml`):
```yaml
environment: "sim"          # or "steam"
num_iterations: 1000
mcts_simulations: 100
network:
  hidden_size: 256
  num_layers: 3
reward:
  victory_bonus: 1000
  survival_reward: 1
```

### Monitor Training

View TensorBoard logs during or after training:
```bash
tensorboard --logdir latest_run_output/logs
```

## 🛠️ Advanced Features

### Custom Reward Functions
Modify reward shaping in `pvz_rl/rewards/reward_shaping.py` to customize agent behavior and learning dynamics.

### Feature Extraction
Implement custom feature extractors in `pvz_rl/agents/feature_extractors.py` for domain-specific state representations.

### Hybrid Training
Use `pvz_rl/mcts/hybrid_trainer.py` to combine simulator data with real Steam gameplay for improved generalization.

## 📊 Outputs

Training produces:
- **TensorBoard logs**: `latest_run_output/logs/` - Monitor training metrics in real-time
- **Videos**: `latest_run_output/videos/` - Recorded episode gameplay
- **Checkpoints**: Model weights saved at regular intervals
- **Best Models**: Top-performing agents in `all_time_best/`

## 🧪 Experiments

Run multiple experiments with different configurations:
```bash
python scripts/run_experiments.py --configs configs/train_mcts.yaml configs/train_baselines.py
```

## 📝 License

MIT License - See LICENSE file for details

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📚 References

- [OpenAI Gymnasium](https://gymnasium.farama.org/)
- [Stable Baselines3](https://stable-baselines3.readthedocs.io/)
- [PyTorch Documentation](https://pytorch.org/docs/)
- [Plants vs Zombies](https://www.popcap.com/games/pvz)

