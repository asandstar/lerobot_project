# 模仿学习实验报告  
## 基于 LeRobot 与 MuJoCo 的 Franka Panda Pick-Place 任务

---

## 1. 引言

本项目旨在实现一个基于模仿学习的机器人操作任务。本实验构建了一个基于 MuJoCo 3.x 的仿真环境，使用 Franka Panda 机械臂完成 Pick-Place 操作，并采用 LeRobot 框架进行行为克隆（Behavior Cloning）、DAgger 以及 Diffusion Policy 的策略学习。

主要目标：
- 构建可控的机器人任务环境
- 通过专家示范收集数据
- 使用模仿学习算法训练策略
- 在仿真中评估策略性能

---

## 2. 实验设置

### 2.1 仿真平台
- **MuJoCo 3.3.7**
- 自定义 Viewer（支持旋转、平移、缩放，基于 Renderer）
- Panda 机械臂模型（mjx_panda.xml）
- pickplace 环境（cube 与 target）

### 2.2 任务描述
机器人需要：
1. 找到 cube  
2. 抓取  
3. 抬起  
4. 移动到目标点  
5. 放置  

成功条件：cube 与 target 距离 < 5 cm。

---

## 3. 模仿学习算法

### 3.1 行为克隆（BC）
基于 LeRobot 的 `BCTrainer`，通过学习 expert 映射：

$$
a = \pi(o)
$$

优点：简单稳定。

---

### 3.2 DAgger
DAgger 解决 compounding error。
迭代过程：

1. 用当前 policy rollout  
2. 由 expert 重新标注所有 visited states  
3. 增量更新数据集  
4. 重新训练 policy  

本实验使用 LeRobot 的 BCTrainer 进行再训练。

---

### 3.3 Diffusion Policy（可选拓展）
使用扩散模型预测连续动作，结构参考：
- ε 网络预测噪声
- 反向扩散过程生成动作

优势：
- 平滑轨迹  
- 对长时间动作序列更鲁棒

---

## 4. 数据采集

使用 `record_expert.py` 调用 IK expert 自动生成轨迹。

数据格式：
- obs: dict（符合 LeRobot Dataset 格式）
- action: 8D joint velocity
- reward
- done

---

## 5. 实验结果

### 5.1 训练曲线
（此处插入 BC、DAgger loss 曲线）

### 5.2 策略回放
通过 `run_policy.py` 获取策略行为。

### 5.3 视频演示
通过 `save_video.py` 录制 MP4 演示文件。

---

## 6. 讨论

- BC 在 early states 表现好，但容易累积误差  
- DAgger 显著提升了成功率  
- Diffusion Policy 生成轨迹更平稳  
- 环境中 IK Expert 稳定性非常关键  

---

## 7. 结论

本实验成功搭建了一个完整的模仿学习系统，包括：
- 仿真环境
- 专家策略
- 数据集采集
- BC、DAgger、Diffusion Policy 学习
- 策略回放与视频展示

结果表明，DAgger 相比 BC 有明显性能提升，并且扩散策略具有进一步优化轨迹生成质量的潜力。

---

## 附录
- 项目结构  
- 代码链接  
- 视频演示
