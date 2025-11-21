import os
import numpy as np
from glob import glob
from tqdm import trange

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from datasets import Dataset as HFDataset
from datasets import DatasetDict

from lerobot.common.policies.bc import BCTrainer


DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "dataset")
SAVE_DIR = os.path.join(os.path.dirname(__file__), "..", "checkpoints")
os.makedirs(SAVE_DIR, exist_ok=True)


# ============================================================================
# Custom PyTorch Dataset for NPZ episodes → LeRobot BC
# ============================================================================
class ImitationDataset(Dataset):
    def __init__(self, all_obs, all_actions):
        """
        all_obs: dict of numpy arrays
        all_actions: numpy array (N, action_dim)
        """
        self.obs = all_obs
        self.actions = all_actions
        self.length = len(all_actions)

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        out = {}
        for k, v in self.obs.items():
            out[k] = torch.tensor(v[idx], dtype=torch.float32)
        out["action"] = torch.tensor(self.actions[idx], dtype=torch.float32)
        return out


# ============================================================================
# Load dataset collected by data/record_expert.py
# ============================================================================
def load_expert_dataset():
    # list all episode files
    ep_files = sorted(glob(os.path.join(DATA_DIR, "episode_*.npz")))
    if len(ep_files) == 0:
        raise FileNotFoundError(f"No episodes found in {DATA_DIR}")

    print(f"Found {len(ep_files)} expert episodes.")

    # stack obs/action from all episodes
    obs_dict = None
    actions_list = []

    for path in ep_files:
        data = np.load(path, allow_pickle=True)
        obs = data["obs"].item()  # dict of arrays
        actions = data["actions"]

        if obs_dict is None:
            obs_dict = {k: [v] for k, v in obs.items()}
        else:
            for k in obs_dict.keys():
                obs_dict[k].append(obs[k])

        actions_list.append(actions)

    # concat over episodes
    for k in obs_dict.keys():
        obs_dict[k] = np.concatenate(obs_dict[k], axis=0)
    actions_arr = np.concatenate(actions_list, axis=0)

    print(f"Dataset size = {len(actions_arr)} timesteps.")

    return obs_dict, actions_arr


# ============================================================================
# Convert to HuggingFace DatasetDict (LeRobot friendly)
# ============================================================================
def convert_to_hf(obs_dict, actions):
    # flatten dict → list of dict for HF
    data_list = []
    T = len(actions)

    for i in range(T):
        entry = {"action": actions[i]}
        for k in obs_dict.keys():
            entry[k] = obs_dict[k][i]
        data_list.append(entry)

    hf_dataset = HFDataset.from_list(data_list)
    return DatasetDict({"train": hf_dataset})


# ============================================================================
# Train Behavior Cloning model using LeRobot BCTrainer
# ============================================================================
def train_bc(
    batch_size=128,
    lr=1e-3,
    num_epochs=20,
):
    # load
    obs_dict, actions = load_expert_dataset()

    # convert to HuggingFace dataset
    hf_data = convert_to_hf(obs_dict, actions)

    # determine obs/action dims automatically
    example = hf_data["train"][0]
    obs_dim = sum(v.shape[0] for k, v in example.items() if k != "action")
    action_dim = example["action"].shape[0]

    print(f"Obs dim = {obs_dim}, Action dim = {action_dim}")

    # define BC trainer from LeRobot
    trainer = BCTrainer(
        observation_metadata={"dim": obs_dim},
        action_dim=action_dim,
        hidden_size=256,
        learning_rate=lr,
        batch_size=batch_size,
    )

    print("Training BC policy...")

    trainer.train(hf_data["train"], epochs=num_epochs)

    # save checkpoint
    save_path = os.path.join(SAVE_DIR, "bc_policy.pth")
    trainer.save(save_path)
    print(f"BC policy saved to {save_path}")


if __name__ == "__main__":
    train_bc(
        batch_size=128,
        lr=1e-3,
        num_epochs=30,
    )
