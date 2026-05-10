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
from pvz_rl.sim.env import PvZSimEnv

def main():
    print("Loading MCTS+DDQN checkpoint (Episode 20)...")
    checkpoint_dir = str(_ROOT / 'checkpoints' / 'mcts_ddqn')
    
    trainer = HybridMCTSDDQNTrainer(
        difficulty=3,
        reward_scheme='shaped',
        hidden_dim=256,
        num_res_blocks=4,
        checkpoint_dir=checkpoint_dir,
    )
    
    try:
        trainer.load_checkpoint('ep20')
        print("Successfully loaded ep20 checkpoint!")
    except Exception as e:
        print(f"Failed to load checkpoint: {e}")
        return

    print("Recording FULL video using MCTS thinking...")
    
    env = PvZSimEnv(difficulty=3, render_mode="rgb_array")
    
    # Mathematical exact seed from your training loop for Episode 20: (base seed 42) + 19 = 61
    env.reset(seed=61) 
    
    # We re-enable the "Brain"
    mcts = MCTS(
        network=trainer.policy_value_net,
        num_simulations=50, 
        c_puct=1.5,
        temperature=0.1 
    )

    out_dir = _ROOT / 'simulation'
    out_dir.mkdir(exist_ok=True)
    out_path = str(out_dir / 'episode_20_FULL_replay.mp4')
    
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = None
    fps = 15

    for step in range(10000):  
        frame = env.render()
        if writer is None:
            writer = cv2.VideoWriter(out_path, fourcc, fps, (frame.shape[1], frame.shape[0]))
        bgr_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        writer.write(bgr_frame)

        # MCTS Thought Process Selection
        policy, _ = mcts.search(env.engine)
        
        mask = SimulatorWrapper.get_action_mask(env.engine.state)
        policy = policy * mask
        if policy.sum() > 0:
            policy /= policy.sum()
            action = int(np.argmax(policy))
        else:
            action = 0 
            
        env.step(action)
        
        if step % 200 == 0:
            print(f"Recorded step {step}...")
            
        if env.engine.state.game_over or env.engine.state.victory:
            print(f"Game ended at step {step}. Kills: {env.engine.state.zombies_killed}")
            break

    if 'bgr_frame' in locals():
        for _ in range(30):
            writer.write(bgr_frame)
        
    if writer:
        writer.release()
    print(f"Video saved successfully! Location: {out_path}")

if __name__ == "__main__":
    main()
