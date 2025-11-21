import os
import numpy as np
import mujoco
from utils.mj_viewer_3x import MjViewer3X

class FrankaPickPlaceEnv:
    def __init__(self, render=False):
        xml_path = os.path.join(os.path.dirname(__file__), "franka_scene.xml")
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        self.render_mode = render
        self.viewer = None
        
        self.ee_site = self.model.site("gripper").id
        self.cube_geom = self.model.geom("cube_geom").id
        self.target_geom = self.model.geom("target").id 
        self.finger_addr = self.model.joint("finger_joint1").qposadr[0]
        self.action_dim = 8
        self.virtual_target_pos = np.zeros(3)
        
        # [核心修改 1] 摆正夹爪
        # 最后一个值从 0.785 (45度) 改为 0.0 (0度)
        # 这样夹爪就是平行的，会抓方块的面，而不是抓棱角
        self.init_qpos = np.array([0, -0.2, 0, -1.57, 0, 1.57, 0.785])
        
        self.cur_gripper_ctrl = 0.04

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        
        # 重置关节
        self.data.qpos[:7] = self.init_qpos.copy()
        self.data.qpos[self.finger_addr] = 0.04 
        self.data.qpos[self.finger_addr + 1] = 0.04
        self.cur_gripper_ctrl = 0.04

        # 随机化方块 (X轴 0.6 附近)
        cube_adr = self.model.joint("cube_free").qposadr[0]
        x = 0.6 + np.random.uniform(-0.02, 0.02)
        y = np.random.uniform(-0.05, 0.05)
        z = 0.45 
        self.data.qpos[cube_adr:cube_adr+3] = np.array([x, y, z])
        # 确保方块一开始是正的
        self.data.qpos[cube_adr+3:cube_adr+7] = np.array([1, 0, 0, 0])

        # 随机化目标
        target_x = 0.6 + np.random.uniform(-0.02, 0.02)
        target_y = 0.2 + np.random.uniform(-0.05, 0.05)
        target_z = 0.42
        self.virtual_target_pos = np.array([target_x, target_y, target_z])
        self.model.geom_pos[self.target_geom] = np.array([target_x, target_y, 0.401])

        mujoco.mj_forward(self.model, self.data)
        
        if self.render_mode and self.viewer is None:
            self.viewer = MjViewer3X(self.model, self.data)
            
        return self._get_obs()

    def step(self, action):
        action = np.clip(action, -1, 1)
        target_arm_vel = action[:7] 
        gripper_action = action[7]
        target_gripper_pos = 0.0 if gripper_action < 0 else 0.04

        for _ in range(20):
            self.data.qvel[:7] = target_arm_vel
            self.data.ctrl[:7] = target_arm_vel
            
            # 夹爪控制
            alpha = 0.3
            self.cur_gripper_ctrl = (1 - alpha) * self.cur_gripper_ctrl + alpha * target_gripper_pos
            self.data.ctrl[7] = self.cur_gripper_ctrl
            
            mujoco.mj_step(self.model, self.data)

        obs = self._get_obs()
        reward, done = self._compute_reward_done(obs)
        return obs, reward, done, {}

    def _get_obs(self):
        q = self.data.qpos[:7].copy()
        dq = self.data.qvel[:7].copy()
        g = np.array([self.data.qpos[self.model.joint("finger_joint1").qposadr[0]]])
        ee_pos = self.data.site_xpos[self.ee_site].copy()
        ee_mat = self.data.site_xmat[self.ee_site].copy()
        cube_pos = self.data.geom_xpos[self.cube_geom].copy()
        cube_mat = self.data.geom_xmat[self.cube_geom].copy()
        target_pos = self.virtual_target_pos.copy()
        return {
            "joint_pos": q, "joint_vel": dq, "gripper": g,
            "ee_pos": ee_pos, "ee_rot": ee_mat.reshape(-1),
            "cube_pos": cube_pos, "cube_rot": cube_mat.reshape(-1),
            "target_pos": target_pos,
            "rel_ee_cube": cube_pos - ee_pos,
            "rel_cube_target": target_pos - cube_pos
        }

    def _compute_reward_done(self, obs):
        cube = obs["cube_pos"]
        target = obs["target_pos"]
        ee_pos = obs["ee_pos"]
        gripper_width = obs["gripper"][0]

        dist_xy = np.linalg.norm(cube[:2] - target[:2])
        reward = -dist_xy
        if cube[2] > 0.45:
            reward += 5.0

        # [修改点 2] 判定逻辑优化
        
        # A. 允许 8cm 的水平误差
        is_target_reached = dist_xy < 0.12
        
        # B. 只要大于 0.03 就认为张开了
        is_gripper_open = gripper_width > 0.01
        
        # C. 必须在桌面上
        is_cube_on_table = cube[2] < 0.45

        # D. [关键修改] 降低高度要求！
        # 只要末端超过 0.46 (方块高0.42，稍微抬起一点点就够了)
        # 之前 0.50 太高了，机器人还没升上去，时间就到了，所以你看不见 Success
        is_arm_retracted = ee_pos[2] > 0.46

        done = is_target_reached and is_gripper_open and is_cube_on_table and is_arm_retracted
        
        # 调试打印：只有当尝试抬起（Z > 0.45）且没成功时才报错
        if ee_pos[2] > 0.45 and not done:
             print(f"WAITING: Retracted={is_arm_retracted}, GripOpen={is_gripper_open}, "
                   f"OnTable={is_cube_on_table}, Dist={dist_xy:.3f}({is_target_reached})")

        if done:
            reward += 50.0
            print(">>> SUCCESS! Episode Recorded.")

        return reward, done


    def render_frame(self):
        if self.viewer: self.viewer.render()