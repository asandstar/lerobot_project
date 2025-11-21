import numpy as np
import pickle

class MinMaxNormalizer:
    """
    Min-Max 归一化器，将数据映射到 [-1, 1] 区间。
    """
    def __init__(self):
        self.stats = {}

    def fit(self, data, key):
        """计算并保存统计数据 (min, max)"""
        # data shape: (N, Dim)
        self.stats[key] = {
            "min": np.min(data, axis=0),
            "max": np.max(data, axis=0)
        }

    def normalize(self, data, key):
        """将数据归一化到 [-1, 1]"""
        if key not in self.stats:
            return data # 如果没fit过，就不处理
        
        stats = self.stats[key]
        range_val = stats["max"] - stats["min"]
        range_val[range_val < 1e-8] = 1.0 # 防止除零
        
        # [0, 1]
        norm = (data - stats["min"]) / range_val
        # [-1, 1]
        norm = norm * 2.0 - 1.0
        return norm

    def denormalize(self, data, key):
        """将数据反归一化回原始物理单位"""
        if key not in self.stats:
            return data
            
        stats = self.stats[key]
        range_val = stats["max"] - stats["min"]
        
        # [-1, 1] -> [0, 1]
        x = (data + 1.0) / 2.0
        # -> original
        x = x * range_val + stats["min"]
        return x

    def save(self, path):
        with open(path, 'wb') as f:
            pickle.dump(self.stats, f)

    def load(self, path):
        with open(path, 'rb') as f:
            self.stats = pickle.load(f)

# 简单的展平函数，保持不变
def flatten_obs(obs_dict):
    vecs = []
    # 确保顺序固定
    for k in ["joint_pos", "joint_vel", "gripper", "ee_pos", "ee_rot", "cube_pos", "cube_rot", "target_pos", "rel_ee_cube", "rel_cube_target"]:
        if k in obs_dict:
            vecs.append(obs_dict[k].reshape(-1))
    return np.concatenate(vecs)