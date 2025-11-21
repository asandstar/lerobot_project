import os
import numpy as np
from glob import glob

import torch
from datasets import Dataset as HFDataset
from datasets import DatasetDict

from env.franka_pickplace_env import FrankaPickPlaceEnv
from expert.pickplace_expert import PickPlaceExpert
from learners.train_bc_lerobot import load_expert_dataset, convert_to_hf

from lerobot.common.policies.bc import BCTrainer


DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "dataset")
SAVE_DIR = os.path.join(os.path.dirname(__file__), "..", "checkpoints")
os.makedirs(SAVE_DIR, exist_ok=True)


# ================================================================================
# Policy wrapper using LeRobot BCTrainer
# ================================================================================
class PolicyWrapper:
    def __init__(self, trainer, obs_dim):
        self.trainer = trainer
        self.obs_dim = obs_dim

    def obs_to_vector(self, obs_dict):
        """Flatten dict obs for policy input."""
        vecs = []
        for k, v in obs_dict.items():
            if k == "action": 
                continue
            vecs.append(v.reshape(-1))
        return np.concatenate(vecs)

    def act(self, obs):
        obs_vec = torch.tensor(self.obs_to_vector(obs), dtype=torch.float32)
        with torch.no_grad():
            action = self.trainer.policy(obs_vec.unsqueeze(0))[0].numpy()
        return action


# ================================================================================
# Rollout policy to collect states for expert labeling
# ================================================================================
def rollout_policy(policy, max_steps=300):
    env = FrankaPickPlaceEnv(render=False)
    obs = env.reset()

    obs_list = []
    for t in range(max_steps):
        action = policy.act(obs)
        obs_list.append(obs)
        obs, reward, done, _ = env.step(action)
        if done:
            break

    return obs_list


# ================================================================================
# Expert labeling: expert gives correct action for each obs
# ================================================================================
def expert_label(model, data, obs_list):
    expert = PickPlaceExpert(model)
    expert.reset()

    expert_actions = []
    for obs in obs_list:
        expert_actions.append(
            expert.get_action(model, data, obs)
        )

    return np.array(expert_actions)


# ================================================================================
# Convert obs list + expert actions into LeRobot dataset
# ================================================================================
def dagger_dataset_append(obs_list, expert_actions):
    """
    Convert new DAgger samples → HuggingFace DatasetDict
    """
    out_list = []
    for obs, action in zip(obs_list, expert_actions):
        entry = {"action": action}
        for k, v in obs.items():
            entry[k] = v
        out_list.append(entry)

    return HFDataset.from_list(out_list)


# ================================================================================
# Main DAgger Training Loop
# ================================================================================
def train_dagger(
    dagger_iterations=5,
    rollout_steps=300,
    batch_size=128,
    lr=1e-3,
    bc_pretrain_epochs=10,
    dagger_epochs=5,
):
    # -----------------------------------------------------------
    # Step 0: Load BC dataset
    # -----------------------------------------------------------
    print("Loading expert dataset (for BC warm start)...")
    obs_dict, actions = load_expert_dataset()

    # Convert to HF dataset
    hf_data = convert_to_hf(obs_dict, actions)

    # Determine dims
    example = hf_data["train"][0]
    obs_dim = sum(v.shape[0] for k, v in example.items() if k != "action")
    action_dim = example["action"].shape[0]

    print(f"Obs dim = {obs_dim}, Action dim = {action_dim}")

    # -----------------------------------------------------------
    # Step 1: Initialize BCTrainer
    # -----------------------------------------------------------
    trainer = BCTrainer(
        observation_metadata={"dim": obs_dim},
        action_dim=action_dim,
        hidden_size=256,
        learning_rate=lr,
        batch_size=batch_size,
    )

    print(f"Pretraining BC for {bc_pretrain_epochs} epochs...")
    trainer.train(hf_data["train"], epochs=bc_pretrain_epochs)

    # Create policy wrapper
    policy = PolicyWrapper(trainer, obs_dim)

    # Combined dataset for DAgger (start with BC dataset)
    full_dataset = hf_data["train"]

    # -----------------------------------------------------------
    # Step 2: DAgger loop
    # -----------------------------------------------------------
    for i in range(dagger_iterations):
        print(f"\n========== DAgger Iteration {i+1}/{dagger_iterations} ==========")

        # 2.1 rollout current policy
        print("Rolling out current policy...")
        obs_list = rollout_policy(policy, max_steps=rollout_steps)

        # 2.2 expert labels
        print("Expert labeling...")
        # need scratch model + data to get jacobians correctly
        tmp_env = FrankaPickPlaceEnv(render=False)
        expert_actions = expert_label(tmp_env.model, tmp_env.data, obs_list)

        # 2.3 convert new data to HF format
        print("Converting to dataset...")
        new_data = dagger_dataset_append(obs_list, expert_actions)

        # 2.4 add to full dataset
        print("Appending dataset...")
        full_dataset = HFDataset.from_list(list(full_dataset) + list(new_data))

        print(f"DAgger dataset size now: {len(full_dataset)}")

        # 2.5 retrain BC on updated dataset
        trainer = BCTrainer(
            observation_metadata={"dim": obs_dim},
            action_dim=action_dim,
            hidden_size=256,
            learning_rate=lr,
            batch_size=batch_size,
        )

        print(f"Retraining BCTrainer on DAgger dataset for {dagger_epochs} epochs...")
        trainer.train(full_dataset, epochs=dagger_epochs)

        # update policy wrapper
        policy = PolicyWrapper(trainer, obs_dim)

    # -----------------------------------------------------------
    # Save final model
    # -----------------------------------------------------------
    save_path = os.path.join(SAVE_DIR, "dagger_policy.pth")
    trainer.save(save_path)
    print(f"\nDAgger policy saved to: {save_path}")


if __name__ == "__main__":
    train_dagger(
        dagger_iterations=5,
        rollout_steps=300,
        batch_size=128,
        lr=1e-3,
        bc_pretrain_epochs=10,
        dagger_epochs=5,
    )
