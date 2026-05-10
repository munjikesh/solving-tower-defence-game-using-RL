import sys
from pathlib import Path
import cv2
import numpy as np
import torch

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from pvz_rl.mcts.hybrid_trainer import HybridMCTSDDQNTrainer
from pvz_rl.sim.env import PvZSimEnv
from pvz_rl.agents.wrappers import FlattenDictObs

def main():
    print("Loading MCTS+DDQN checkpoint (Episode 20)...")
    
    # Episode 20 checkpoint is located in the root checkpoints directory
    checkpoint_dir = str(_ROOT / 'checkpoints' / 'mcts_ddqn')
    
    trainer = HybridMCTSDDQNTrainer(
        difficulty=3,
        reward_scheme='shaped',
        hidden_dim=256,
        num_res_blocks=4,
        checkpoint_dir=checkpoint_dir,
    )
    
    # Load checkpoint ep20
    try:
        trainer.load_checkpoint('ep20')
        print("Successfully loaded ep20 checkpoint!")
    except Exception as e:
        print(f"Failed to load checkpoint: {e}")
        return

    print("Recording FAST video... Bypassing MCTS and using raw DDQN network reflexes.")
    
    base_env = PvZSimEnv(difficulty=3, render_mode="rgb_array")
    env = FlattenDictObs(base_env) # Network expects flattened observations
    
    obs, _ = env.reset(seed=255) # Different deterministic seed
    
    out_dir = _ROOT / 'simulation'
    out_dir.mkdir(exist_ok=True)
    out_path = str(out_dir / 'episode_20_fast_replay.mp4')
    
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = None
    fps = 30 # Increased to 30 FPS so it plays back faster for you

    for step in range(10000):  
        frame = base_env.render()
        
        # Initialize video writer
        if writer is None:
            writer = cv2.VideoWriter(out_path, fourcc, fps, (frame.shape[1], frame.shape[0]))
        bgr_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        writer.write(bgr_frame)

        # Extreme Fast Action Selection: Direct Neural Network prediction (No lookahead)
        mask = base_env.get_action_mask()
        action = trainer.online_q_net.predict_action(obs, mask, epsilon=0.0)
            
        obs, reward, terminated, truncated, _ = env.step(action)
        
        # Output progress every 200 steps
        if step % 200 == 0:
            print(f"Recorded step {step}...")
            
        if terminated or truncated:
            print(f"Game ended at step {step}. Victory: {base_env.engine.state.victory}, Kills: {base_env.engine.state.zombies_killed}")
            break

    # Add a couple seconds of the final frame
    if 'bgr_frame' in locals():
        for _ in range(60): # 2 seconds at 30fps
            writer.write(bgr_frame)
        
    if writer:
        writer.release()
    print(f"--- SUCCESS ---")
    print(f"Video saved successfully! Location: {out_path}")

if __name__ == "__main__":
    main()
