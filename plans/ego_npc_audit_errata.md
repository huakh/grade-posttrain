# Ego-NPC 对象主体审计勘误表

> **审计日期**: 2026-04-21
> **审计范围**: 全部 plans/, modified_src/, links/sim/, posttrain/, scripts/ 中涉及 NPC/ego 对象主体的概念引用
> **审计原则**: 凡是从原项目 adversarial_impl / agent_controller / 场景 YAML / 防护机制直接借来的概念，默认服务 NPC 而非 ego，需代码级证据反证。

---

## 一、模块对象归属（代码级证据）

### 1.1 确认为 NPC 侧的模块

| 模块 | 文件路径 | 对象主体 | 关键证据 |
|------|---------|---------|---------|
| GlobalSafetyShield | `modified_src/adversarial/safety_shield.py` | **NPC** | L165: `safe_proposals[ego_id] = proposals[ego_id].copy()` — ego 原样返回；L278: ego 碰撞对中永远另一方是 loser |
| GlobalHardConstraintGuard | `modified_src/adversarial/hard_constraint_guard.py` | **NPC** | L781: `if agent_id == ego_id: safe_proposals[agent_id] = proposed.copy(); continue` — ego 跳过保护 |
| plan_adversarial planner | `modified_src/adversarial/plan_adversarial.py` | **NPC** | L904: `if 'ego' in resolved_proposals: del resolved_proposals['ego']` — ego 从解析结果中删除 |
| OptimizedAdversarialController | `modified_src/adversarial/optimized_adversarial_controller.py` | **NPC** | L271: `state: 当前NPC状态 [a,b,yaw,v]`；ego_state 仅作"对抗目标输入" |
| IDM / IDMPlanner | `links/sim/utils/agent_controller.py` | **NPC** (在 plan.py 中) | plan.py 只对 `self.stats[agent_*]` 调用 update，不写回 ego_stats |
| AttackPlanner | `links/sim/utils/agent_controller.py` | **NPC** | L252: `state: current state of the vehicle`（被调处为 NPC）；`attacked_states` = ego 预测 |
| ConstantPlanner / UnicyclePlanner | `links/sim/utils/agent_controller.py` | **NPC** | plan.py 中仅用于 `agent_*` |
| plan_traj() | `links/sim/utils/plan.py` | **NPC 规划** | 返回 `b2ws` 只含 `agent_*`，不含 ego；ego_stats 仅作输入参考 |
| 场景 YAML plan_list | `links/workdir/configs/baseline/*/` | **NPC 配置** | plan_list 条目 = NPC 初始几何 + NPC controller 类型；ego 仅通过 `start_*` 配置初态 |

### 1.2 确认为 Ego 侧的模块

| 模块 | 文件路径 | 对象主体 | 关键证据 |
|------|---------|---------|---------|
| score_calculator | `links/sim/utils/score_calculator.py` | **ego 评价** | 所有方法用 `ego_box / planned_traj` 与 `obs_list` 比对；NPC 仅作障碍物 |
| traj2control | `links/sim/utils/sim_utils.py` | **ego 控制** | 输入 plan_traj(LiDAR系)，用 `info['ego_velo']` / `info['ego_steer']`，输出 ego 的 acc/steer_rate |
| traj_transform_to_global | `links/sim/utils/sim_utils.py` | **ego 变换** | 用 `ego_box` 把 ego-centric 轨迹转到全局 |
| env.step() | `links/sim/hugsim_env/envs/hug_sim.py` | **ego 驱动** | action = {acc, steer_rate} 控制 ego；NPC 由内部 planner 驱动 |
| AD 客户端 | `links/ad_clients/{UniAD,VAD,NAVSIM}/` | **ego 规划** | 通过 FIFO pipe 输出 plan_traj → 仿真执行为 ego 轨迹 |
| EgoSafetyShield | `scripts/phase2/replay_expert.py` L110-157 | **ego 修正** | 独立实现：距离检查 + 制动缩放；与 NPC GlobalSafetyShield 完全无关 |
| eval.json 指标 | `links/sim/utils/score_calculator.py` | **ego 质量** | nc/dac/ttc/c/pdms 全部基于 ego 规划轨迹 |
| collision 检测 | `links/sim/hugsim_env/envs/hug_sim.py` | **ego 碰撞** | 只检测 ego-NPC (fg_collision) 和 ego-background (bg_collision)，不检测 NPC-NPC |
| reward_components | `modified_src/closed_loop_runner.py` L155-167 | **ego 指标** | 默认只有 collision + rc，都是 ego 指标 |

### 1.3 `adv_level` 的正确语义

`adv_level` 出现在场景目录名中（如 `scene-0001_1npc_front_attack`），其含义为 **NPC 行为控制器选择**：

| adv_level | YAML 中 NPC controller | 语义 |
|-----------|----------------------|------|
| `idm` | `IDMPlanner` | NPC 被动跟车，几乎不干扰 ego |
| `mild` | `AdversarialController` + `adversarial_level: mild` | NPC 温和对抗 |
| `standard` | `AdversarialController` + `adversarial_level: standard` | NPC 中等对抗 |
| `attack` | `AttackPlanner` | NPC 积极攻击，以接近 ego 为目标 |

**在所有场景中，ego 控制器始终是 UniAD/VAD/LTF 之一，不受 adv_level 影响。**

---

## 二、计划文档中已确认的对象混淆

### 2.1 高危混淆（已确认踩中）

| # | 混淆描述 | 出现位置 | 错误 | 正确 |
|---|---------|---------|------|------|
| E1 | "Shield-Replay: 把 planned_traj 替换为 GlobalSafetyShield+Guard 修正版，用该轨迹作为 label" | 主方案 §方案A, Phase 2 §1 | GlobalSafetyShield 只改 NPC，永不改 ego | 应使用 EgoSafetyShield（独立实现，replay_expert.py L110） |
| E2 | "shield_corrected_flag/traj: shield 触发时填充的 ego 修正轨迹" | cache schema §2.2, Phase 0-B | NPC shield 的修正轨迹是 NPC 的 | ego 修正应使用新字段 `ego_shield_corrected_flag` |
| E3 | "A-idm-direct: 从 adv_level=idm 回合提取 route_complete ego 轨迹作为 teacher" | Phase 2 §3, teacher_pool.py | adv_level=idm 是 NPC 被动行为，ego 在简单条件下的轨迹不是好 teacher | 应从 NPC=attack/standard 成功回合提取 |
| E4 | "IDM-Replay: 把 ego 切为 IDMPlanner" | 主方案 §方案A, Phase 2 §1 | IDMPlanner 是 NPC 控制器；replay_expert 中的 ego IDM 是独立实现但命名混淆 | replay_expert L468 的 `_idm_acceleration()` 是独立 ego IDM，但不应叫 "IDMPlanner" |
| E5 | "四层防护 / 可行性防护 修正后的轨迹可作为 teacher" | 主方案 §6.1, claude.md | 四层防护全部服务 NPC 行为合理性 | 不能用于 ego teacher |
| E6 | "Hybrid-Replay: IDM纵向 + shield横向" | Phase 2 §1 | 建立在 E1+E4 两个已错概念之上 | 废弃 |
| E7 | "idm_weight_floor >= 40%: 防止过防御驾驶" | 主方案 §方案A, sampler.py | 基于 NPC=IDM 条件 teacher 的占比控制，前提已错 | 废弃 |
| E8 | "G-revised 标签来源 1: shield_corrected_flag[t]=True 的帧" | 主方案 §方案G-revised | 引用 NPC GlobalSafetyShield | G-revised 应直接使用 disk_recover + adversarial_survival |

### 2.2 中危检查（审计后确认安全）

| # | 检查点 | 结论 | 理由 |
|---|--------|------|------|
| C1 | score_calculator nc/dac/ttc/c/pdms | **安全** | 全部评价 ego 规划轨迹，NPC 仅作障碍物 |
| C2 | eval.json 指标 | **安全** | 来自 score_calculator，ego-centric |
| C3 | reward_components (runner) | **安全但简陋** | 当前仅 collision + rc，都是 ego 指标 |
| C4 | hug_sim collision 检测 | **安全** | 只检测 ego-NPC 和 ego-background |
| C5 | risk_bucket (NPC密度+TTC) | **安全** | 描述 ego 面临的场景复杂度 |
| C6 | E-lite reward | **安全** | 只要排除 npc_metrics，仅用 nc/dac/ttc/c/collision/rc |

---

## 三、修正规则（永久生效）

1. **`modified_src/adversarial/` 全部模块控制 NPC**。禁止将其产出当作 ego teacher。
2. **`EgoSafetyShield`（replay_expert.py L110）是唯一的 ego 侧安全修正**。禁止简称为 "Shield"，必须全名区分。
3. **场景 YAML `plan_list` 配置的是 NPC**。其中的 controller 名称不是 ego 控制器选项。
4. **`adv_level` = NPC 行为等级**，不是 ego 驾驶模式或 teacher 质量。
5. **score_calculator 和 eval.json 指标评价 ego**。可安全用于训练目标和 reward。
6. **新增代码引用原项目模块时，必须注释标注对象主体**。
