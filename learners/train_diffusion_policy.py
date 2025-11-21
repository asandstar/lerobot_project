import os
import numpy as np
from glob import glob
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from utils.transform import MinMaxNormalizer, flatten_obs # 导入新写的类

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "dataset")
SAVE_DIR = os.path.join(os.path.dirname(__file__), "..", "checkpoints")
os.makedirs(SAVE_DIR, exist_ok=True)

# ==============================================================================
# MLP Diffusion Network (支持预测序列)
# ==============================================================================
class DiffusionMLP(nn.Module):
    def __init__(self, obs_dim, action_dim, pred_horizon, hidden=256):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.pred_horizon = pred_horizon

        # 输入: obs + noisy_action_sequence + t
        # noisy_action_sequence 是 flatten 的: (B, pred_horizon * action_dim)
        input_dim = obs_dim + (action_dim * pred_horizon) + 1 
        
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.Mish(), # Mish 激活函数通常比 ReLU 更好
            nn.Linear(hidden, hidden),
            nn.Mish(),
            nn.Linear(hidden, hidden),
            nn.Mish(),
            nn.Linear(hidden, action_dim * pred_horizon), # 输出整个序列
        )

    def forward(self, obs, noisy_action, t):
        # obs: (B, obs_dim)
        # noisy_action: (B, pred_horizon, action_dim)
        # t: (B,)
        
        B = obs.shape[0]
        t = t.unsqueeze(-1).float() 
        
        # 展平 action 序列以输入 MLP
        flat_action = noisy_action.reshape(B, -1)
        
        x = torch.cat([obs, flat_action, t], dim=-1)
        pred = self.net(x)
        
        # 还原形状
        return pred.reshape(B, self.pred_horizon, self.action_dim)

# ==============================================================================
# Dataset (支持 Action Chunking 和 归一化)
# ==============================================================================
class DiffusionDataset(Dataset):
    def __init__(self, obs_list, actions_arr, pred_horizon, obs_horizon, normalizer):
        self.pred_horizon = pred_horizon
        self.obs_horizon = obs_horizon
        self.normalizer = normalizer
        
        # 预处理：归一化所有数据
        # 先要把 obs list 转成 array
        self.obs_data = np.array([flatten_obs(o) for o in obs_list])
        self.action_data = actions_arr
        
        # 执行归一化
        self.obs_data = self.normalizer.normalize(self.obs_data, "obs")
        self.action_data = self.normalizer.normalize(self.action_data, "action")
        
        # 构建索引
        self.indices = []
        # 我们需要保证从 idx 开始往后有 pred_horizon 那么长的数据
        for i in range(len(self.obs_data) - pred_horizon):
            self.indices.append(i)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        # 取当前观测
        obs = self.obs_data[idx] 
        # 取未来 pred_horizon 步的动作序列
        action_seq = self.action_data[idx : idx + self.pred_horizon]
        
        return {
            "obs": torch.tensor(obs, dtype=torch.float32),
            "action": torch.tensor(action_seq, dtype=torch.float32)
        }

# ==============================================================================
# Training Loop
# ==============================================================================
def train_diffusion_policy(
    pred_horizon=16,  # 预测未来 16 步 (关键！)
    obs_horizon=1,
    timesteps=100,    # 扩散步数
    batch_size=256,
    lr=1e-4,
    epochs=100,
):
    # 1. Load Data
    npz_files = sorted(glob(os.path.join(DATA_DIR, "episode_*.npz")))
    obs_list = []
    action_list = []
    
    print(f"Loading {len(npz_files)} episodes...")
    for path in npz_files:
        data = np.load(path, allow_pickle=True)
        # 简单的处理：把所有 episode 拼起来
        # 注意：严格来说应该在 episode 边界处截断，这里为了简化代码直接拼
        obs = data["obs"].item()
        act = data["actions"]
        
        length = len(act)
        # 将 dict obs 转为 list of dict，方便后续处理
        # (这里稍微有点耗时，但逻辑简单)
        curr_obs_list = []
        for i in range(length):
            entry = {k: v[i] for k, v in obs.items()}
            curr_obs_list.append(entry)
            
        obs_list.extend(curr_obs_list)
        action_list.append(act)
    
    action_arr = np.concatenate(action_list, axis=0)
    
    # 2. Fit Normalizer
    print("Fitting Normalizer...")
    # 临时展平一次用于计算 stats
    temp_obs_arr = np.array([flatten_obs(o) for o in obs_list])
    
    normalizer = MinMaxNormalizer()
    normalizer.fit(temp_obs_arr, "obs")
    normalizer.fit(action_arr, "action")
    normalizer.save(os.path.join(SAVE_DIR, "normalizer_stats.pkl"))
    
    # 3. Create Dataset
    dataset = DiffusionDataset(obs_list, action_arr, pred_horizon, obs_horizon, normalizer)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    
    obs_dim = dataset.obs_data.shape[1]
    action_dim = dataset.action_data.shape[1]
    print(f"Obs Dim: {obs_dim}, Action Dim: {action_dim}, Pred Horizon: {pred_horizon}")

    # 4. Model setup
    model = DiffusionMLP(obs_dim, action_dim, pred_horizon).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-6)
    
    # Noise Schedule
    betas = torch.linspace(1e-4, 0.02, timesteps).cuda()
    alphas = 1.0 - betas
    alpha_cumprod = torch.cumprod(alphas, dim=0)
    
    # 5. Loop
    model.train()
    for ep in range(epochs):
        total_loss = 0
        for batch in loader:
            nobs = batch["obs"].cuda()         # (B, ObsDim)
            naction = batch["action"].cuda()   # (B, Horizon, ActDim)
            
            B = nobs.shape[0]
            
            # Sample t
            t = torch.randint(0, timesteps, (B,), device="cuda").long()
            
            # Add noise to ACTION SEQUENCE
            noise = torch.randn_like(naction)
            alpha_bar = alpha_cumprod[t].reshape(B, 1, 1)
            
            noisy_action = torch.sqrt(alpha_bar) * naction + torch.sqrt(1 - alpha_bar) * noise
            
            # Predict noise
            noise_pred = model(nobs, noisy_action, t)
            
            loss = F.mse_loss(noise_pred, noise)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        print(f"Epoch {ep+1}/{epochs} | Loss: {total_loss/len(loader):.6f}")
        
        # Save periodically
        if (ep+1) % 10 == 0:
            torch.save({
                "model": model.state_dict(),
                "config": {
                    "obs_dim": obs_dim,
                    "action_dim": action_dim,
                    "pred_horizon": pred_horizon,
                    "timesteps": timesteps
                }
            }, os.path.join(SAVE_DIR, "diffusion_policy.pth"))

if __name__ == "__main__":
    train_diffusion_policy()