import os
import numpy as np
import torch
from env.franka_pickplace_env import FrankaPickPlaceEnv
from learners.train_diffusion_policy import DiffusionMLP
from utils.transform import MinMaxNormalizer, flatten_obs

CKPT_DIR = os.path.join(os.path.dirname(__file__), "..", "checkpoints")

class DiffusionInference:
    def __init__(self):
        path = os.path.join(CKPT_DIR, "diffusion_policy.pth")
        ckpt = torch.load(path, map_location="cuda")
        cfg = ckpt["config"]
        
        self.obs_dim = cfg["obs_dim"]
        self.action_dim = cfg["action_dim"]
        self.pred_horizon = cfg["pred_horizon"]
        self.timesteps = cfg["timesteps"]
        
        # Load Model
        self.model = DiffusionMLP(self.obs_dim, self.action_dim, self.pred_horizon)
        self.model.load_state_dict(ckpt["model"])
        self.model.cuda()
        self.model.eval()
        
        # Load Stats
        self.normalizer = MinMaxNormalizer()
        self.normalizer.load(os.path.join(CKPT_DIR, "normalizer_stats.pkl"))
        
        # Precompute alphas
        betas = torch.linspace(1e-4, 0.02, self.timesteps).cuda()
        self.alphas = 1.0 - betas
        self.alpha_cumprod = torch.cumprod(self.alphas, dim=0)
        self.betas = betas

    def predict_action(self, obs_dict):
        # 1. Normalize Obs
        raw_obs = flatten_obs(obs_dict)
        # 增加 batch 维度
        nobs = self.normalizer.normalize(raw_obs[None, :], "obs")
        nobs_tensor = torch.tensor(nobs, dtype=torch.float32).cuda()
        
        # 2. Initialize Noisy Action Sequence (Gaussian Noise)
        # Shape: (1, Horizon, ActionDim)
        noisy_action = torch.randn((1, self.pred_horizon, self.action_dim), device="cuda")
        
        # 3. Denoising Loop
        with torch.no_grad():
            for t in reversed(range(self.timesteps)):
                # Predict Noise
                ts = torch.tensor([t], device="cuda").long()
                noise_pred = self.model(nobs_tensor, noisy_action, ts)
                
                # Inverse Diffusion Step
                alpha_t = self.alphas[t]
                alpha_bar_t = self.alpha_cumprod[t]
                beta_t = self.betas[t]
                
                # Coeffs
                mean = (1 / torch.sqrt(alpha_t)) * (
                    noisy_action - (beta_t / torch.sqrt(1 - alpha_bar_t)) * noise_pred
                )
                
                if t > 0:
                    z = torch.randn_like(noisy_action)
                    sigma = torch.sqrt(beta_t)
                    noisy_action = mean + sigma * z
                else:
                    noisy_action = mean

        # 4. Denormalize Action
        naction = noisy_action.cpu().numpy()[0] # (Horizon, Dim)
        action_seq = self.normalizer.denormalize(naction, "action")
        
        return action_seq

def rollout_diffusion():
    policy = DiffusionInference()
    env = FrankaPickPlaceEnv(render=True)
    obs = env.reset()
    
    max_steps = 400
    
    # Action Chunking 执行策略:
    # 每次推理得到 16 步，我们执行前 8 步，然后再推理。
    # 这样既平滑又保留了闭环控制能力。
    exec_horizon = 8 
    
    step = 0
    while step < max_steps:
        # 推理一次
        action_seq = policy.predict_action(obs)
        
        # 执行前 k 步
        for i in range(exec_horizon):
            if step >= max_steps: break
            
            # 执行动作
            action = action_seq[i]
            obs, reward, done, _ = env.step(action)
            env.render_frame()
            step += 1
            
            if done:
                print("Success!")
                return

if __name__ == "__main__":
    rollout_diffusion()