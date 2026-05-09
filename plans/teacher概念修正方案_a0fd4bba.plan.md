---
name: "Ego-NPC 主体修正 + Teacher 重建方案"
overview: "【已合并 · 历史过渡文档】本方案的所有修正已合并到各 phase 计划文件和 ego_npc_audit_errata.md 中。本文件仅保留为审计过程记录，不再作为当前执行参照。"
todos:
  - id: t0-audit-errata
    content: "编写 plans/ego_npc_audit_errata.md: 记录全部已确认的对象主体混淆点（代码级证据），作为后续修正的权威参照"
    status: completed
  - id: t1-correct-phase2-plan
    content: "重写 posttrain_phase2_replay_sft_A_c3.plan.md: 废弃全部三类原 teacher（Shield/IDM/Hybrid），重建为 adversarial_survival / cross_model_best / ego_shield_corrected / pre_collision_best"
    status: completed
  - id: t2-correct-main-plan
    content: "修正 hugsim_后训练方案: §方案A/G-revised 中关于 Shield/IDM 的全部 teacher 引用、采样策略、四层防护描述、§七评测分组"
    status: completed
  - id: t3-rewrite-teacher-pool
    content: "改写 posttrain/replay_sft_A/teacher_pool.py: 废弃 _load_idm_direct, 新增 _load_adversarial_survival / _load_cross_model_best / _load_pre_collision_best"
    status: completed
  - id: t4-rewrite-sampler
    content: "改写 posttrain/replay_sft_A/sampler.py: 废弃 idm_weight_floor, 新增按 NPC 对抗强度 + teacher 来源分级的权重体系"
    status: completed
  - id: t5-rewrite-replay-expert
    content: "重写 scripts/phase2/replay_expert.py: 去掉 IDM/Hybrid replay，保留并增强 EgoSafetyShield（明确区别于 NPC GlobalSafetyShield），新增磁盘 teacher 提取"
    status: completed
  - id: t6-update-phase3-plan
    content: "修正 Phase 3 计划: memory bank 数据源、正样本来源描述"
    status: completed
  - id: t7-update-phase4-plan
    content: "审计 Phase 4 E-lite reward: 确保 reward_components 全部为 ego 指标，排除 npc_metrics 泄漏"
    status: completed
  - id: t8-update-claude-md
    content: "在 claude.md 中追记完整的 ego/NPC 主体审计结论、对已完成阶段的影响、以及新的审计原则"
    status: completed
isProject: false
---

# Ego-NPC 对象主体系统性修正与 Teacher 重建方案

> **📋 状态：已合并** — 本方案的所有修正已合并到各 Phase 计划文件（v2.5 errata-synced）和 `plans/ego_npc_audit_errata.md` 中。本文件仅作为审计过程历史记录保留，不再作为当前执行参照。

## 总审计原则

> **凡是从原项目 "对抗控制 / 场景配置 / 防护机制" 直接借来的概念，都不能默认它在描述 ego。必须先用代码级证据证明其对象主体确实是主车，再允许进入后训练主线。**

---

## 一、系统性审计结论（代码级证据）

### 1.1 HUGSIM 仿真的角色分工

```mermaid
flowchart TB
    subgraph ego_side ["Ego 侧（主车）"]
        ad["AD 客户端<br/>UniAD / VAD / LTF"]
        pipe["plan_pipe (6,2)"]
        ctrl["traj2control → acc, steer_rate"]
        env_step["env.step(action)"]
        ad --> pipe --> ctrl --> env_step
    end

    subgraph npc_side ["NPC 侧（周车）"]
        yaml["场景 YAML plan_list"]
        ac["agent_controller.py<br/>IDMPlanner / AttackPlanner /<br/>AdversarialController / ConstantPlanner"]
        plan_py["plan.py → plan_traj()"]
        shield["GlobalSafetyShield<br/>GlobalHardConstraintGuard"]
        yaml --> ac --> plan_py --> shield
    end

    subgraph eval_side ["评测侧"]
        sc["score_calculator.py<br/>nc / dac / ttc / c / pdms"]
        sc_target["评价对象: ego 规划轨迹"]
        sc --> sc_target
    end

    env_step -.->|"obs, info<br/>(ego_pos, obj_boxes)"| ad
    plan_py -.->|"NPC b2w poses"| env_step
```

### 1.2 已确认的对象归属（逐模块）

| 模块 | 对象主体 | 代码级关键证据 |
|------|---------|---------------|
| `safety_shield.py` GlobalSafetyShield | **NPC** | `resolve()` 第165行: "确保ego永远不被修改"; 第278行: ego碰撞对中永远另一方是loser |
| `hard_constraint_guard.py` GlobalHardConstraintGuard | **NPC** | 第781行: `if agent_id == ego_id: safe_proposals[agent_id] = proposed.copy(); continue` |
| `plan_adversarial.py` planner | **NPC** | 第904行: `if 'ego' in resolved_proposals: del resolved_proposals['ego']` |
| `optimized_adversarial_controller.py` | **NPC** | `update()` 参数注释: "state: 当前NPC状态"; ego_state仅作"对抗目标输入" |
| `agent_controller.py` IDM/AttackPlanner/等 | **NPC** | plan.py 中只对 `self.stats[agent_*]` 调用 update，不写回 ego_stats |
| `plan.py` plan_traj() | **NPC 规划** | 返回 `b2ws` 只含 agent_*，不含 ego；ego_stats 仅作输入参考 |
| 场景 YAML plan_list | **NPC 配置** | plan_list 条目 = NPC 初始几何 + controller 类型；ego 仅通过 start_* 配置初态 |
| `score_calculator.py` | **ego 评价** | 所有方法用 ego_box / planned_traj 与 obs_list 比对，不单独评价 NPC |
| `sim_utils.py` traj2control | **ego 控制** | 输入 plan_traj(LiDAR系)，输出 ego 的 acc/steer_rate |
| `hug_sim.py` env.step() | **ego 驱动** | action = {acc, steer_rate} 控制 ego；NPC 由内部 planner 驱动 |
| `eval.json` 所有指标 | **ego 质量** | nc/dac/ttc/c/pdms 全部基于 ego 规划轨迹 vs 场景/NPC 障碍 |

### 1.3 对象混淆的完整清单

**第一层：高危 — 已踩中**

| 混淆点 | 错误描述 | 真实归属 | 受影响的计划位置 |
|--------|---------|---------|----------------|
| "Shield-Replay teacher" | "把 planned_traj 替换为 GlobalSafetyShield+Guard 修正版" | Shield/Guard 只改 NPC，**永不改 ego** | Phase 2 §1, 主方案 §方案A, §方案G-revised |
| "shield_corrected_flag/traj" | "shield 触发时填充的 ego 修正轨迹" | 原 shield 产出的修正轨迹是 **NPC 的**，不是 ego 的 | cache schema §2.2, Phase 1 label_selector |
| "IDM-Replay teacher" | "把 ego 切为 IDMPlanner" | IDMPlanner 是 **NPC 控制器**；replay_expert 中的 ego IDM 是独立实现，但计划文档引用了 NPC 的 IDMPlanner | Phase 2 §2, 主方案 §方案A |
| "A-idm-direct" | "从 adv_level=idm 回合提取 teacher" | adv_level=idm 是 **NPC 行为**，选取的是简单 NPC 条件下的 AD 轨迹 | Phase 2 §3, teacher_pool.py |
| "四层防护 / 可行性防护" | "ego 的安全修正" | 四层防护全部服务 **NPC 行为合理性** | 主方案 §6.1, claude.md §10 |
| "Hybrid-Replay" | "IDM纵向 + shield横向" | 建立在两个已错概念之上 | Phase 2 §1 |
| "idm_weight_floor >= 40%" | "防止过防御驾驶" | 基于 NPC=IDM 条件的 teacher 占比控制，前提已错 | 主方案 §方案A, sampler.py |

**第二层：中危 — 需核查后确认安全**

| 检查点 | 状态 | 说明 |
|--------|------|------|
| score_calculator nc/dac/ttc/c/pdms | **安全** | 全部评价 ego 规划轨迹，NPC 仅作障碍物 |
| eval.json 指标 | **安全** | 来自 score_calculator，ego-centric |
| reward_components (runner) | **安全但简陋** | 当前仅 collision + rc，都是 ego 指标；env 本身不提供 reward_components |
| hug_sim collision 检测 | **安全** | 只检测 ego-NPC 和 ego-background，不检测 NPC-NPC |
| risk_bucket (NPC密度+TTC) | **安全** | 描述 ego 面临的场景复杂度，不是 NPC 质量 |
| E-lite reward 构建 | **需注意** | 必须排除 npc_metrics，只用 ego 指标 |

**第三层：已确认安全**

| 组件 | 确认理由 |
|------|---------|
| replay_expert.py 中的 `EgoSafetyShield` | 第110-157行，独立实现的 ego 轨迹修正（距离检查+减速），不是 NPC 的 GlobalSafetyShield |
| traj2control / traj_transform_to_global | 明确为 ego 轨迹变换 |
| AD 客户端 (UniAD/VAD/LTF) | 明确为 ego 规划器，通过 FIFO pipe 与仿真通信 |

---

## 二、replay_expert.py 中 EgoSafetyShield 的真实状态

代码审计发现了一个关键区别：

- **计划文档写的**: "重跑 scene，把 planned_traj 替换为 `GlobalSafetyShield + HardConstraintGuard` 修正版"
- **实际代码实现的**: [replay_expert.py](scripts/phase2/replay_expert.py) 第110-157行定义了一个**独立的 `EgoSafetyShield` 类**，它是一个简单的距离检查+减速修正，与 NPC 的 `GlobalSafetyShield` 完全无关

```python
class EgoSafetyShield:
    """Basic safety shield for ego planned trajectory correction."""
    def correct(self, plan_traj, ego_pos, ego_yaw, npc_boxes):
        # 检查 ego 规划轨迹每个点与 NPC 的距离
        # 距离过近则缩放前向轨迹（相当于制动）
```

**结论**：
- `EgoSafetyShield` 是 ego 侧的简单修正，概念上可用，但**不能**与 NPC 的 `GlobalSafetyShield` 混为一谈
- 计划文档需要彻底区分这两个完全不同的 shield
- 当前 `EgoSafetyShield` 实现过于简陋（仅距离+缩放），作为 teacher 的质量有限

---

## 三、修正后的 Teacher 分级体系

所有 teacher 必须明确为 **ego 轨迹**，且来源可追溯。

| 优先级 | Teacher 类型 | 来源 | 选取条件 | 质量理由 |
|--------|-------------|------|---------|---------|
| P0 | **adversarial_survival** | 磁盘已有数据 | NPC={attack,standard,mild} 且 ego 成功(rc>0.8, 无碰撞) | ego 在困难场景中成功驾驶的实际轨迹 |
| P1 | **cross_model_best** | 磁盘已有数据 | 同(scene, NPC行为)下选 PDMS 最高的 AD 模型轨迹 | 利用 3 个 AD 模型的多样性互为 teacher |
| P2 | **ego_shield_corrected** | 需 replay | 重跑 AD 客户端，用 `EgoSafetyShield`（ego 侧简单修正）处理输出 | ego 轨迹+安全修正，**明确非 NPC GlobalSafetyShield** |
| P3 | **pre_collision_best** | 磁盘已有数据 | 失败回合中碰撞前连续 PDMS>0.5 的帧段（至少3帧） | 失败前的好驾驶片段仍有价值 |
| P4 | **disk_recover_success** | 磁盘已有数据 | 任意 NPC 条件下成功回合的自身轨迹 | 降权：NPC=IDM 条件 weight=0.3，其余 weight=1.0 |

**被废弃的概念（不允许复活）**：

| 废弃概念 | 废弃原因 |
|---------|---------|
| A-idm-direct | 选取 NPC=IDM 条件下的 AD 轨迹，低挑战度场景无 teacher 价值 |
| Shield-Replay (原定义) | 引用 NPC GlobalSafetyShield，对象主体错误 |
| IDM-Replay (原定义) | 引用 NPC IDMPlanner 概念，名称混淆 |
| Hybrid-Replay | 建立在 Shield + IDM 两个已错概念之上 |
| idm_weight_floor >= 40% | 基于已废弃的 idm_replay 概念 |
| shield_corrected_flag (cache 中原定义) | 引用 NPC 侧 shield，非 ego 修正 |

---

## 四、各 Phase 影响分析与修正

### 4.1 Phase 0 (已完成) — 底层数据安全，文档需追记

cache 中的底层数据（can_bus, l2g_t, planned_traj_lidar_6x2, ego_state, per_step_metrics）全部为 ego 数据，**不受 NPC/ego 混淆影响**。

**需要处理的遗留字段**：
- `shield_corrected_flag`: cache schema 中定义此字段用于 NPC 侧 shield。实际值全部为 None/False（Phase 0 未填充）。Phase 2 中如果用 `EgoSafetyShield` 产生修正，应使用**新字段名** `ego_shield_corrected_flag` 以避免混淆。
- `teacher_quality_flag`: 当前 vocab 中的 `shield_replay` (id=0) 对应的是不存在的 NPC shield teacher。需要更新 vocab。

### 4.2 Phase 1 (已完成) — 重新解读，不返工

Phase 1 作为 pipeline sanity check 已达成目标（训练收敛，管道通路）。

**需要在文档中记录的问题**：
- 61.1% 训练标签来自 `idm_replay`（NPC=IDM 条件下 AD 模型轨迹）= 低质量 teacher
- label_selector.py 中 `_build_idm_index()` 的 "IDM" 实为 NPC 行为条件，非 ego 控制器
- Phase 1 checkpoint 仅用于验证管道，不应用于 Phase 2+ 的模型初始化

### 4.3 Phase 2 (代码部分完成，未训练) — 主要修正目标

**需要改写的文件**：

| 文件 | 改动 | 关键变化 |
|------|------|---------|
| `posttrain/replay_sft_A/teacher_pool.py` | 重写 | 废弃 `_load_idm_direct()` → 新增 `_load_adversarial_survival()`, `_load_cross_model_best()`, `_load_pre_collision_best()` |
| `posttrain/replay_sft_A/sampler.py` | 重写 | 废弃 `idm_weight_floor`; 新增按 NPC 对抗强度 + teacher 来源分级加权 |
| `scripts/phase2/replay_expert.py` | 大改 | 移除 `run_idm_replay()` 和 `run_hybrid_replay()`; 保留并增强 `EgoSafetyShield`（明确标注为 ego 侧）; 新增磁盘 teacher 提取逻辑 |
| `posttrain/replay_sft_A/adaptive_fill.py` | 修改 | 补齐策略改为优先 cross_model_best |
| `plans/posttrain_phase2_replay_sft_A_c3.plan.md` | 重写 | Teacher 定义/范围/采样策略全面修正 |

**修正后 replay 范围**：
- 原 A-core: 92 scenes x 2 NPC x 3 teachers = 552 rollouts
- 修正后: 92 scenes x 2 NPC x 1 ego_shield = **184 rollouts** + 磁盘提取（无新仿真）

**修正后 EgoSafetyShield replay 流程**（与原 NPC Shield 无关）：

```mermaid
flowchart LR
    ad_client["AD 客户端<br/>输出 plan_traj (6,2)"]
    ego_shield["EgoSafetyShield<br/>距离检查+制动修正<br/>(ego 侧，非 NPC Shield)"]
    env["env.step(corrected_traj)"]
    record["记录 original + corrected"]
    
    ad_client --> ego_shield --> env
    ego_shield --> record
```

### 4.4 Phase 3 (MPA-lite) — 级联调整

| 受影响组件 | 修正 |
|-----------|------|
| Memory bank 构建 | 数据源从 NPC-IDM teacher → adversarial_survival + ego_shield_corrected |
| Positive candidates | 从修正后的 teacher_pool 检索 |
| score_calculator.step_score() | **已确认安全**: 评价 ego 规划质量，可继续用于 candidate 打分 |
| Negative candidates | 不变：来自碰撞前 planned_traj（ego 自身的差轨迹） |

### 4.5 Phase 4 E-lite — 需审计 reward 构成

**已确认安全的 reward 来源**：
- `nc/dac/ttc/c/pdms`: 全部基于 ego 规划轨迹评价
- `collision` (from info): ego-NPC 或 ego-background 碰撞
- `rc`: ego route completion

**必须排除的**：
- `npc_metrics`: eval.json 中可能存在，属于场景级统计，不应进入 ego reward
- `collision_type == 'npc_npc'`: NPC 之间的碰撞不是 ego 的责任（但当前 env 不检测 NPC-NPC，所以实际不会出现）

**结论**: E-lite reward 在当前实现中是安全的（仅 collision + rc），但需要在代码中加注释明确排除 npc_metrics。

### 4.6 Phase 5 Ablation — 名称修正

| 原名 | 问题 | 修正名称 |
|------|------|---------|
| "Teacher source: shield / idm / mix" | Shield 和 IDM 概念均有主体错误 | "Teacher source: adv_survival / cross_model / ego_shield / mix" |
| "Adversarial mix ratio: idm 20/40/60" | IDM 此处指 NPC 行为，易误解为 teacher 保守程度 | "NPC difficulty mix: passive 20/40/60"（或直接废弃此 ablation） |

---

## 五、需要修改的完整文件清单

### 5.1 计划文件

| 文件 | 修改程度 | 修改内容 |
|------|---------|---------|
| [posttrain_phase2_replay_sft_A_c3.plan.md](plans/posttrain_phase2_replay_sft_A_c3.plan.md) | **重写** | Teacher 类型定义彻底重建；Replay 范围修正；采样策略重写；所有 Shield/IDM/Hybrid 引用替换 |
| [hugsim_后训练方案_73a4b517.plan.md](plans/hugsim_后训练方案_73a4b517.plan.md) | **大量修正** | §方案A/G-revised Teacher 类型; §1.4 label 空间中 shield 引用; §6.1 基建改动中 shield 引用; §八 风险#2/#3 中 shield/IDM 描述; 全文 "四层防护" 引用 |
| [posttrain_phase3_MPA_lite_主创新_d4.plan.md](plans/posttrain_phase3_MPA_lite_主创新_d4.plan.md) | 中修 | Memory bank / positive candidate 数据源; teacher_pool 引用 |
| [posttrain_phase5_评测_VAD_ablation_论文_f6.plan.md](plans/posttrain_phase5_评测_VAD_ablation_论文_f6.plan.md) | 小修 | Teacher source ablation 命名; adversarial mix 命名 |
| [posttrain_phase1_G_revised_baseline_b2.plan.md](plans/posttrain_phase1_G_revised_baseline_b2.plan.md) | 追记 | 记录 Phase 1 teacher 质量限制; idm_replay 的真实含义 |
| [hugsim_posttrain_project_setup_702d3c5e.plan.md](plans/hugsim_posttrain_project_setup_702d3c5e.plan.md) | 小修 | teacher_pool.py 描述中的 "Shield/IDM/Hybrid" 引用 |

### 5.2 代码文件

| 文件 | 修改程度 | 修改内容 |
|------|---------|---------|
| `posttrain/replay_sft_A/teacher_pool.py` | **重写** | 全部 teacher 提取逻辑重建 |
| `posttrain/replay_sft_A/sampler.py` | **重写** | 权重体系重建 |
| `scripts/phase2/replay_expert.py` | **大改** | 移除 IDM/Hybrid replay; 增强 EgoSafetyShield 并明确标注 |
| `posttrain/replay_sft_A/adaptive_fill.py` | 修改 | 补齐逻辑调整 |
| `cache/teacher_flag_vocab.json` | 更新 | 新增 adversarial_survival/cross_model_best/ego_shield_corrected/pre_collision_best; 保留旧 id 向后兼容 |
| `claude.md` | 追记 | 完整审计结论 + 新审计原则 |

### 5.3 不需要修改（已确认安全）

| 模块 | 安全理由 |
|------|---------|
| Phase 0 cache 底层数据 | ego_state / l2g_t / planned_traj 等均为 ego 数据 |
| `links/sim/utils/score_calculator.py` | 评价 ego 规划质量，NPC 仅作障碍物 |
| `links/sim/utils/sim_utils.py` | traj2control / traj_transform_to_global 均为 ego 变换 |
| `links/sim/hugsim_env/envs/hug_sim.py` | step/reset 正确驱动 ego + NPC |
| `modified_src/closed_loop_runner.py` | ego 控制管道正确（shield_correction 字段从未被 env 填充） |
| `modified_src/adversarial/*` | 这些文件本身实现正确（控制 NPC），问题是**计划文档错误引用**了它们 |
| Phase 4 E-lite/C-lite 方案结构 | score_calculator 和 reward 均为 ego-centric |

---

## 六、修正后的时间线影响

| 项目 | 原计划 | 修正后 | 变化原因 |
|------|--------|--------|---------|
| Phase 2 审计+修正文档 | 不存在 | 1-2 天 | 需编写 errata 并修正所有计划文件 |
| Phase 2 replay | 552 rollouts (shield+idm+hybrid) | ~184 rollouts (ego_shield only) + 磁盘提取 | 去掉概念错误的 replay 类型 |
| Phase 2 teacher 构建 | idm-direct 纯读磁盘 | adversarial_survival + cross_model 读磁盘 | 代码改写 1-2 天 |
| Phase 2 训练 | 2-3 天 | 2-3 天 (不变) | 框架不变，数据源更好 |
| Phase 2 总计 | ~7-10 天 | ~7-9 天 | 审计文档+代码改写占新增时间，replay 量减少 |
| Phase 3 score_calculator | 需核查 | **已确认安全** | ego-centric 打分可直接用 |
| Phase 4 E-lite | 需核查 reward | **已确认安全** | collision + rc 均为 ego 指标 |

---

## 七、核心修正原则（项目级，写入 claude.md）

1. **`modified_src/adversarial/` 全部模块控制的是 NPC**。不得将其产出（shield/guard 修正轨迹、action log）当作 ego teacher。
2. **`EgoSafetyShield`（replay_expert.py 第110行）是唯一的 ego 侧安全修正**，与 NPC `GlobalSafetyShield` 无任何关系。计划和代码中必须始终使用 `EgoSafetyShield` 全名，禁止简称为 "Shield"。
3. **场景 YAML 的 `plan_list` 配置的是 NPC**。IDMPlanner / AttackPlanner / AdversarialController 在 YAML 中出现时，控制的是周车。
4. **`adv_level` 描述的是 NPC 行为等级**（idm=被动跟车, mild=温和对抗, standard=中等对抗, attack=积极攻击），不是 ego 的驾驶模式或 teacher 质量等级。
5. **score_calculator.py 和 eval.json 指标（nc/dac/ttc/c/pdms）评价的是 ego**。可安全用于 ego 训练目标、reward 和 candidate 打分。
6. **任何新增代码引用原项目模块时，必须在注释中标注该模块的对象主体**（ego / NPC / scene-level）。
