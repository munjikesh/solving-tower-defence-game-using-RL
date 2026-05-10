import sys
from pathlib import Path
import cv2
import numpy as np
import torch

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from pvz_rl.mcts.hybrid_trainer import HybridMCTSDDQNTrainer
from pvz_rl.mcts.mcts import MCTS
from pvz_rl.mcts.simulator_wrapper import SimulatorWrapper
from pvz_rl.sim.game import PvZEngine

def main():
    print("Loading MCTS+DDQN checkpoint (Episode 25)...")
    
    # Checkpoint is located in scripts/checkpoints/mcts_ddqn since training was launched in scripts/
    checkpoint_dir = str(Path(__file__).parent / 'checkpoints' / 'mcts_ddqn')
    
    trainer = HybridMCTSDDQNTrainer(
        difficulty=3,
        reward_scheme='shaped',
        hidden_dim=256,
        num_res_blocks=4,
        checkpoint_dir=checkpoint_dir,
    )
    
    # Load checkpoint ep25
    try:
        trainer.load_checkpoint('ep25')
        print("Successfully loaded ep25 checkpoint!")
    except Exception as e:
        print(f"Failed to load checkpoint: {e}")
        return

    print("Recording video using MCTS Planner...")
    
    from pvz_rl.sim.env import PvZSimEnv
    env = PvZSimEnv(difficulty=3, render_mode="rgb_array")
    
    # We will step through the environment and pass env.engine to MCTS
    env.reset(seed=100)
    
    mcts = MCTS(
        network=trainer.policy_value_net,
        num_simulations=50, # as per your config
        c_puct=1.5,
        temperature=0.1 # greedy choice for clean evaluation play
    )

    # Save to the simulation directory
    out_dir = _ROOT / 'simulation'
    out_dir.mkdir(exist_ok=True)
    out_path = str(out_dir / 'episode_25_replay.mp4')
    
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = None
    fps = 15

    for step in range(10000):  
        frame = env.render()
        
        # Initialize video writer
        if writer is None:
            writer = cv2.VideoWriter(out_path, fourcc, fps, (frame.shape[1], frame.shape[0]))
        bgr_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        writer.write(bgr_frame)

        # MCTS Action Selection
        policy, _ = mcts.search(env.engine)
        
        mask = SimulatorWrapper.get_action_mask(env.engine.state)
        policy = policy * mask
        if policy.sum() > 0:
            policy /= policy.sum()
            action = int(np.argmax(policy))
        else:
            action = 0 # fallback to wait
            
        env.step(action)
        
        # Output progress every 100 steps
        if step % 100 == 0:
            print(f"Recorded step {step}...")
            
        if env.engine.state.game_over or env.engine.state.victory:
            print(f"Game ended at step {step}. Victory: {env.engine.state.victory}, Kills: {env.engine.state.zombies_killed}")
            break

    # Add a couple seconds of the final frame
    if 'bgr_frame' in locals():
        for _ in range(30):
            writer.write(bgr_frame)
        
    if writer:
        writer.release()
    print(f"--- SUCCESS ---")
    print(f"Video saved successfully! Location: {out_path}")

if __name__ == "__main__":
    main()
