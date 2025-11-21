import sys
import os
import numpy as np
from tqdm import tqdm
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from env.franka_pickplace_env import FrankaPickPlaceEnv
from expert.pickplace_expert import PickPlaceExpert


SAVE_DIR = os.path.join(os.path.dirname(__file__), "dataset")
os.makedirs(SAVE_DIR, exist_ok=True)


def record_one_episode(render=False, max_steps=400):
    """
    Record one expert demonstration episode.
    Returns: 
        obs_stacked, actions_stacked, reward_arr, done_arr, is_success
    """

    env = FrankaPickPlaceEnv(render=render)

    obs = env.reset()
    expert = PickPlaceExpert(env.model)
    expert.reset()

    obs_list = []
    action_list = []
    reward_list = []
    done_list = []
    
    success = False

    for t in range(max_steps):
        # 记录当前的 obs (注意：这里会自动包含我们在 Env 中新增的 relative features)
        obs_list.append(obs)

        # expert action
        action = expert.get_action(env.model, env.data, obs)
        action_list.append(action)

        # env step
        obs, reward, done, _ = env.step(action)

        reward_list.append(reward)
        done_list.append(done)

        if render:
            env.render_frame()

        if done:
            # print(f"[Episode] success at step {t}")
            success = True
            break

    # 如果没成功（超时或失败），直接返回空
    if not success:
        return None, None, None, None, False

    # convert dict-of-lists to list-of-dicts (LeRobot preferred)
    def stack_obs_dict(obs_list):
        out = {}
        # 自动遍历所有键，包括我们新增的 rel_ee_cube 等
        for key in obs_list[0].keys():
            out[key] = np.array([o[key] for o in obs_list])
        return out

    obs_stacked = stack_obs_dict(obs_list)
    actions_stacked = np.array(action_list)
    reward_arr = np.array(reward_list)
    done_arr = np.array(done_list)

    return obs_stacked, actions_stacked, reward_arr, done_arr, True


def save_episode(ep_idx, obs, actions, rewards, dones):
    """Save a single episode as .npz (HuggingFace compatible)."""
    save_path = os.path.join(SAVE_DIR, f"episode_{ep_idx:03d}.npz")
    np.savez(
        save_path,
        obs=obs, # 这是一个字典，包含 joint_pos, rel_pos 等
        actions=actions,
        rewards=rewards,
        dones=dones,
        allow_pickle=True,
    )
    # print(f"Saved: {save_path}")


def collect_dataset(
    target_episodes=50,
    render_each=False,
):
    """
    Collect multiple SUCCESSFUL episodes.
    """
    print(f"Start collecting {target_episodes} successful episodes...")
    
    success_count = 0
    pbar = tqdm(total=target_episodes)
    
    while success_count < target_episodes:
        obs, actions, rewards, dones, is_success = record_one_episode(
            render=render_each
        )
        
        if is_success:
            save_episode(success_count, obs, actions, rewards, dones)
            success_count += 1
            pbar.update(1)
        else:
            # 如果专家失败了，就不保存，重试
            pass

    pbar.close()
    print("\nDataset collection completed!")


if __name__ == "__main__":
    # 数据质量很重要。
    # 1. num_episodes 设置为 50 或 100，确保 Diffusion 有足够样本分布
    # 2. render_each=False，否则采集太慢
    collect_dataset(
        target_episodes=5, 
        render_each=True    
    )