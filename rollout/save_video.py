import os
import cv2
import numpy as np
import torch

from env.franka_pickplace_env import FrankaPickPlaceEnv
from learners.train_bc_lerobot import PolicyWrapper
from rollout.run_policy import load_bc_or_dagger_policy, DiffusionPolicyWrapper


CKPT_DIR = os.path.join(os.path.dirname(__file__), "..", "checkpoints")
SAVE_DIR = os.path.join(os.path.dirname(__file__), "..", "videos")
os.makedirs(SAVE_DIR, exist_ok=True)


# ============================================================================
# Helper — flatten observation
# ============================================================================
def flatten_obs(obs_dict):
    vec = []
    for k, v in obs_dict.items():
        if k != "action":
            vec.append(v.reshape(-1))
    return np.concatenate(vec)


# ============================================================================
# Get action from specific policy
# ============================================================================
def load_policy(policy_type, example_obs):
    if policy_type == "bc":
        ckpt_path = os.path.join(CKPT_DIR, "bc_policy.pth")
        obs_dim = flatten_obs(example_obs).shape[0]
        trainer = load_bc_or_dagger_policy(ckpt_path, obs_dim)
        return PolicyWrapper(trainer, obs_dim)

    elif policy_type == "dagger":
        ckpt_path = os.path.join(CKPT_DIR, "dagger_policy.pth")
        obs_dim = flatten_obs(example_obs).shape[0]
        trainer = load_bc_or_dagger_policy(ckpt_path, obs_dim)
        return PolicyWrapper(trainer, obs_dim)

    elif policy_type == "diffusion":
        ckpt_path = os.path.join(CKPT_DIR, "diffusion_policy.pth")
        ckpt = torch.load(ckpt_path, map_location="cpu")
        return DiffusionPolicyWrapper(ckpt)

    else:
        raise ValueError("Unknown policy type! Use: bc / dagger / diffusion")


# ============================================================================
# Main video saving function
# ============================================================================
def record_video(
    policy_type="bc",
    filename="demo.mp4",
    max_steps=500,
    width=640,
    height=480,
    fps=30,
):
    """
    Save one rollout episode as an mp4 video.

    Uses offscreen rendering (MuJoCo Renderer), does not show GUI.
    """

    save_path = os.path.join(SAVE_DIR, filename)
    print(f"Saving video to: {save_path}")

    # -----------------------------------------------
    # Environment
    # -----------------------------------------------
    env = FrankaPickPlaceEnv(render=False)
    obs = env.reset()

    # -----------------------------------------------
    # Load Policy
    # -----------------------------------------------
    policy = load_policy(policy_type, obs)

    # -----------------------------------------------
    # Prepare video writer
    # -----------------------------------------------
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video = cv2.VideoWriter(save_path, fourcc, fps, (width, height))

    # -----------------------------------------------
    # Rollout + offscreen frame grabbing
    # -----------------------------------------------
    for step in range(max_steps):
        action = policy.act(obs)
        obs, reward, done, _ = env.step(action)

        # Offscreen render
        frame = env.render_offscreen(width=width, height=height)
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        video.write(frame)

        if done:
            print(f"Task success at step {step}")
            break

    video.release()
    print(f"Video saved: {save_path}")


# ============================================================================
# Script entry point
# ============================================================================
if __name__ == "__main__":
    # Examples:
    record_video(policy_type="bc", filename="bc_demo.mp4")
    # record_video(policy_type="dagger", filename="dagger_demo.mp4")
    # record_video(policy_type="diffusion", filename="diffusion_demo.mp4")
