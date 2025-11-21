import numpy as np
import mujoco

class IKHelper:
    def __init__(self, model):
        self.model = model

    def compute_ik(self, data, site_id, target_pos, target_quat):
        Jp = np.zeros((3, self.model.nv))
        Jr = np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, data, Jp, Jr, site_id)
        
        ee_pos = data.site_xpos[site_id]
        error_pos = target_pos - ee_pos
        
        ee_mat = data.site_xmat[site_id].reshape(9)
        current_quat = np.zeros(4)
        mujoco.mju_mat2Quat(current_quat, ee_mat)
        
        neg_current = np.array([current_quat[0], -current_quat[1], -current_quat[2], -current_quat[3]])
        err_quat = np.zeros(4)
        mujoco.mju_mulQuat(err_quat, target_quat, neg_current)
        error_rot = err_quat[1:4]

        v_pos = error_pos * 6.0
        v_rot = error_rot * 2.0 
        v_full = np.concatenate([v_pos, v_rot])

        J = np.vstack([Jp[:3, :], Jr[:3, :]])
        J_pinv = J.T @ np.linalg.pinv(J @ J.T + 1e-2 * np.eye(6))
        
        return (J_pinv @ v_full)[:7]

class PickPlaceExpert:
    # [关键修改] place_height=0.43
    # 方块中心在0.42，我们去0.43，意味着底部离桌面仅1cm
    def __init__(self, model, pick_height=0.425, lift_height=0.65, place_height=0.42):
        self.ik = IKHelper(model)
        self.pick_height = pick_height
        self.lift_height = lift_height
        self.place_height = place_height
        self.state = 0
        self.timer = 0
        self.fixed_quat = None

    def reset(self):
        self.state = 0
        self.timer = 0
        self.fixed_quat = None

    def get_action(self, model, data, obs):
        cube = obs["cube_pos"]
        target = obs["target_pos"]
        curr_ee = obs["ee_pos"]
        gripper_width = obs["gripper"][0]
        ee_site = model.site("gripper").id

        if self.fixed_quat is None:
            ee_mat = data.site_xmat[ee_site].reshape(9)
            self.fixed_quat = np.zeros(4)
            mujoco.mju_mat2Quat(self.fixed_quat, ee_mat)

        # State 0: 移动到上方
        if self.state == 0:
            target_pos = cube.copy()
            target_pos[2] = self.lift_height
            action = self.ik.compute_ik(data, ee_site, target_pos, self.fixed_quat)
            
            xy_err = np.linalg.norm(curr_ee[:2] - target_pos[:2])
            self.timer += 1
            
            if (xy_err < 0.05 and gripper_width > 0.03) or self.timer > 100:
                print(">>> [0->1] Descend")
                self.state = 1
                self.timer = 0
            return np.concatenate([action, [1.0]])

        # State 1: 下降
        if self.state == 1:
            target_pos = cube.copy()
            target_pos[2] = self.pick_height
            action = self.ik.compute_ik(data, ee_site, target_pos, self.fixed_quat)
            
            if abs(curr_ee[2] - self.pick_height) < 0.005:
                print(">>> [1->2] Grasp")
                self.state = 2
            return np.concatenate([action, [1.0]])

        # State 2: 抓取
        if self.state == 2:
            action = np.zeros(7)
            self.timer += 1
            if self.timer > 50: 
                print(">>> [2->3] Lift")
                self.timer = 0
                self.state = 3
            return np.concatenate([action, [-1.0]])

        # State 3: 抬起
        if self.state == 3:
            target_pos = curr_ee.copy()
            target_pos[2] = self.lift_height
            action = self.ik.compute_ik(data, ee_site, target_pos, self.fixed_quat)
            
            if curr_ee[2] > (self.lift_height - 0.05):
                print(">>> [3->4] Move to Target")
                self.state = 4
            return np.concatenate([action, [-1.0]])

        # State 4: 移动到目标
        if self.state == 4:
            target_pos = target.copy()
            target_pos[2] = self.lift_height
            action = self.ik.compute_ik(data, ee_site, target_pos, self.fixed_quat)
            
            xy_err = np.linalg.norm(curr_ee[:2] - target_pos[:2])
            self.timer += 1
            if xy_err < 0.05 or self.timer > 50:
                print(">>> [4->5] Lower")
                self.timer = 0
                self.state = 5
            return np.concatenate([action, [-1.0]])

        # State 5: 下放
        if self.state == 5:
            target_pos = target.copy()
            target_pos[2] = self.place_height
            action = self.ik.compute_ik(data, ee_site, target_pos, self.fixed_quat)
            
            self.timer += 1
            
            # 判定条件：高度到了 或者 压住不动了(超时)
            # 这里 0.01 是非常小的误差，意味着真的压到了 0.42
            if abs(curr_ee[2] - self.place_height) < 0.01 or self.timer > 60:
                print(">>> [5->6] Release")
                self.timer = 0
                self.state = 6
            return np.concatenate([action, [-1.0]])

        # State 6: 松开
        if self.state == 6:
            # 关键点：此时手臂还要保持在 place_height (0.42)，死死按住
            target_pos = target.copy()
            target_pos[2] = self.place_height 
            action = self.ik.compute_ik(data, ee_site, target_pos, self.fixed_quat)
            
            self.timer += 1
            
            # 等待 40 帧 (约 0.8秒)，让夹爪充分张开
            # 如果张开不够大就抬手，方块会被带飞
            if self.timer > 30:
                print(">>> [6->7] Retract")
                self.state = 7
            
            # 发送张开指令
            return np.concatenate([action, [1.0]])

        # State 7: 抬手离开
        if self.state == 7:
            # 垂直抬起
            target_pos = curr_ee.copy()
            target_pos[2] = self.lift_height
            action = self.ik.compute_ik(data, ee_site, target_pos, self.fixed_quat)
            return np.concatenate([action, [1.0]])

        return np.zeros(8)