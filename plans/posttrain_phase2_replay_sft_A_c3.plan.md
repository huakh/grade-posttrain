---
name: "PostTrain Phase 2: Replay-SFT (A) 主线 Baseline — Ego-NPC 修正版"
overview: "Phase 2 采用 ego-centric teacher 体系：adversarial_survival / cross_model_best / ego_shield_corrected / pre_collision_best / disk_recover_success 五级 teacher。Replay 仅 EgoSafetyShield（184 rollouts）+ 磁盘提取。论文实验 E4。工期约 1.5-2 周。"
todos:
  - id: p2-disk-teacher-extract
    content: "实现磁盘 teacher 提取：adversarial_survival + cross_model_best + pre_collision_best（读 cache 即可，不需仿真）"
    status: pending
  - id: p2-ego-shield-replay
    content: "运行 EgoSafetyShield replay: 92 train_scenes × {attack,standard} = 184 rollouts（明确使用 ego 侧 EgoSafetyShield，非 NPC GlobalSafetyShield）"
    status: pending
  - id: p2-teacher-pool-impl
    content: "实现修正后的 teacher_pool.py: 四级优先级 adversarial_survival > cross_model_best > ego_shield_corrected > pre_collision_best"
    status: pending
  - id: p2-adaptive-fill
    content: "运行 adaptive 补齐: cross_model_best 优先填充稀疏 risk bucket"
    status: pending
  - id: p2-sampler-impl
    content: "实现修正后的 sampler.py: 按 NPC 对抗强度 + teacher 来源分级加权"
    status: pending
  - id: p2-finetune-a
    content: "实现 + 运行 finetune_A.py: UniAD planning_head 微调"
    status: pending
  - id: p2-eval-e4
    content: "Val 评测 E4: 碰撞率下降 ≥15%（最低成功线），PDMS +0.03"
    status: pending
isProject: false
---

# PostTrain Phase 2: Replay-SFT (A) — 修正后的 Teacher Priority Replay

**定位**: 最稳的 post-training baseline，论文实验 E4，必出结果。
**前置**: Phase 0 完成 + Phase 1 G-revised sanity 通过。
**审计依据**: `plans/ego_npc_audit_errata.md`

> Phase 2 采用 ego-centric 五级 teacher 体系（见 §1），所有 teacher 来源均为 ego 实际轨迹。审计依据：`plans/ego_npc_audit_errata.md`。

---

## 1. 修正后的 Teacher 类型定义

四类 teacher（按质量从高到低）:

| 优先级 | Teacher | 来源 | 选取条件 | 质量理由 | teacher_quality_flag |
|--------|---------|------|---------|---------|---------------------|
| P0 | **adversarial_survival** | 磁盘已有数据 | NPC={attack,standard,mild} 且 ego 成功(rc>0.8, 无碰撞) | ego 在困难场景中成功驾驶的实际轨迹 | `adversarial_survival` (id=0) |
| P1 | **cross_model_best** | 磁盘已有数据 | 同(scene, NPC行为)下选 PDMS 最高的 AD 模型轨迹 | 利用 3 个 AD 模型的多样性互为 teacher | `cross_model_best` (id=1) |
| P2 | **ego_shield_corrected** | 需 replay | 重跑 AD 客户端 + `EgoSafetyShield`（ego 侧简单距离修正） | ego 轨迹 + 安全修正 | `ego_shield_corrected` (id=2) |
| P3 | **pre_collision_best** | 磁盘已有数据 | 失败回合中碰撞前连续 PDMS>0.5 的帧段（≥3帧） | 失败前的好驾驶片段 | `pre_collision_best` (id=3) |
| P4 | **disk_recover_success** | 磁盘已有数据 | 任意 NPC 条件下成功回合的自身轨迹 | NPC=IDM 条件 weight=0.3，其余 weight=1.0 | `disk_recover_success` (id=4) |

**所有 teacher 标签按帧打 `teacher_quality_flag[t]`（样本级，不是回合级）。**

### 1.1 被废弃的概念（不允许复活）

| 废弃概念 | 废弃原因 | 参见 |
|---------|---------|------|
| A-idm-direct | 选取 NPC=IDM 条件下的 AD 轨迹；IDM 是 NPC 被动行为，低挑战度场景无 teacher 价值 | errata E3 |
| Shield-Replay (原定义) | 引用 NPC GlobalSafetyShield；该 shield 只修改 NPC，永不改 ego | errata E1 |
| IDM-Replay (原定义) | 引用 NPC IDMPlanner；命名混淆且基于错误前提 | errata E4 |
| Hybrid-Replay | 建立在 Shield + IDM 两个已错概念之上 | errata E6 |
| idm_weight_floor >= 40% | 基于已废弃的 idm_replay 概念 | errata E7 |

### 1.2 关于 EgoSafetyShield 的澄清

- **EgoSafetyShield**（`scripts/phase2/replay_expert.py` L110-157）是 **ego 侧** 的简单距离检查+制动修正
- 与 NPC 的 `GlobalSafetyShield`（`modified_src/adversarial/safety_shield.py`）**完全无关**
- 计划和代码中必须使用 `EgoSafetyShield` 全名，禁止简称为 "Shield"

---

## 2. 磁盘 Teacher 提取（不需仿真）

### 2.1 adversarial_survival 提取

从 cache 中筛选 NPC 对抗条件下 ego 成功的回合，提取其实际行驶轨迹作为 teacher：

```python
def _load_adversarial_survival(self):
    filt = (
        (meta['split'] == 'train') &
        (meta['adv_level'].isin(['attack', 'standard', 'mild'])) &
        (meta['termination_reason'] == 'route_complete') &
        (meta['rc'] > 0.8) &
        (meta['has_collision'] == False)
    )
    for _, row in meta[filt].iterrows():
        ego_future = self._compute_ego_future_from_l2g(cache)
        # flag = adversarial_survival (id=0)
```

### 2.2 cross_model_best 提取

对同一 (scene, adv_level) 组合，比较 3 个 AD 模型的回合，选 PDMS 最高的作为 teacher：

```python
def _load_cross_model_best(self):
    for (scene_id, adv_level), group in meta.groupby(['scene_id', 'adv_level']):
        if adv_level == 'idm':
            continue  # 跳过 NPC=IDM（低挑战度）
        best = group.loc[group['pdms'].idxmax()]
        # 只选 pdms > 0.5 且无碰撞的
        ego_future = self._compute_ego_future_from_l2g(cache)
        # flag = cross_model_best (id=1)
```

### 2.3 pre_collision_best 提取

从碰撞回合中提取碰撞前 PDMS 良好的片段：

```python
def _load_pre_collision_best(self):
    filt = (
        (meta['split'] == 'train') &
        (meta['has_collision'] == True) &
        (meta['adv_level'].isin(['attack', 'standard', 'mild']))
    )
    for _, row in meta[filt].iterrows():
        collision_step = cache['collision_step']
        metrics = cache['per_step_metrics']  # [T, 5]: nc,dac,ttc,c,pdms
        # 找碰撞前连续 pdms > 0.5 的片段（至少 3 帧）
        good_segment = find_pre_collision_good_segment(metrics, collision_step)
        # flag = pre_collision_best (id=3)
```

---

## 3. EgoSafetyShield Replay（需仿真）

### 3.1 `scripts/phase2/replay_expert.py` 修正

**关键变更**：
- 移除 `run_idm_replay()` 和 `run_hybrid_replay()`
- 保留并增强 `EgoSafetyShield`（明确标注为 ego 侧）
- 新增 `extract_disk_teachers()` 用于磁盘 teacher 提取

```python
class ReplayExpert:
    def run_ego_shield_replay(self, scene_id, adv_level):
        """运行 AD 客户端 + 应用 EgoSafetyShield（ego 侧安全修正）。

        注意：EgoSafetyShield 是 ego 侧的简单距离检查 + 制动修正，
        与 NPC 的 GlobalSafetyShield 完全无关。
        """
        # AD 客户端输出 plan_traj → EgoSafetyShield 修正 → env.step()
        # 记录 original + corrected 轨迹
```

### 3.2 Replay 范围（修正后）

| 阶段 | 范围 | Teacher | Rollout 数 |
|------|------|---------|-----------|
| ego_shield replay | train_scenes(92) × {attack, standard} | ego_shield_corrected | 92 × 2 = **184** |
| 磁盘提取 | train × {attack, standard, mild} 中成功回合 | adversarial_survival + cross_model_best + pre_collision_best | **0**（不 replay） |
| A-adaptive | 仅当补齐触发 | cross_model_best 优先 | ~100-300 |

**对比原计划**：从 552 rollouts 减至 184 rollouts（去掉概念错误的 IDM/Hybrid replay）。

### 3.3 运行 EgoSafetyShield Replay

```bash
python scripts/phase2/replay_expert.py \
    --hugsim_root /home/huakanghui/code/HUGSIM \
    --cache_dir cache/ \
    --teacher_types ego_shield \
    --adv_levels attack,standard \
    --split train \
    --output_dir teacher_pool/ \
    --n_gpus 8
```

### 3.4 输出到 teacher_pool/

```
teacher_pool/
├── ego_shield/{ad}/{scenario}.pt
│   {'trajs': Tensor[T,6,2], 'flags': LongTensor[T],
│    'was_corrected': Tensor[T,bool], 'original_trajs': Tensor[T,6,2]}
├── disk_teachers/{ad}/{scenario}.pt
│   {'trajs': Tensor[T,6,2], 'flags': LongTensor[T], 'source': str}
└── manifest.json
```

---

## 4. Teacher Pool 管理

### 4.1 `posttrain/replay_sft_A/teacher_pool.py`（修正后）

**优先级合并规则**：adversarial_survival > cross_model_best > ego_shield_corrected > pre_collision_best > disk_recover_success

```python
TEACHER_PRIORITY = [
    'adversarial_survival',   # P0
    'cross_model_best',       # P1
    'ego_shield_corrected',   # P2
    'pre_collision_best',     # P3
    'disk_recover_success',   # P4
]

TEACHER_FLAG_MAP = {
    'adversarial_survival': 0,
    'cross_model_best': 1,
    'ego_shield_corrected': 2,
    'pre_collision_best': 3,
    'disk_recover_success': 4,
    'adaptive_cross_model': 5,
    'none': 6,
}
```

---

## 5. 自适应补齐（修正后）

### 5.1 `posttrain/replay_sft_A/adaptive_fill.py`

修正后的补齐优先级：
1. **cross_model_best**：从同 (command, risk_bucket) 的其他 train scene 检索
2. **pre_collision_best**：从失败回合中提取碰撞前好片段
3. 仍不足 → 标记 `label_starved`

**去掉原方案中的 `adaptive_mild`**（基于 NPC=mild replay 的概念）和 `failure_shield_segment`（基于 NPC shield 的概念）。

---

## 6. 采样策略（修正后）

### 6.1 `posttrain/replay_sft_A/sampler.py`（修正后）

**关键变更**：
- 废弃 `idm_weight_floor >= 40%`
- 新增按 NPC 对抗强度 + teacher 来源分级加权

```python
NPC_DIFFICULTY_WEIGHT = {
    'attack': 1.5,
    'standard': 1.2,
    'mild': 0.8,
    'idm': 0.3,   # NPC=IDM 条件下的成功回合降权
}

TEACHER_SOURCE_WEIGHT = {
    'adversarial_survival': 1.5,
    'cross_model_best': 1.3,
    'ego_shield_corrected': 1.0,
    'pre_collision_best': 0.8,
    'disk_recover_success': 0.5,
    'adaptive_cross_model': 0.7,
}
```

**约束**：
- 失败帧（collision within 4 steps 或 pdms < 0.3）过采样 3×
- adaptive 补齐样本权重上限 ≤ 15%
- NPC=IDM 条件的 teacher 总占比上限 20%（取代原 idm_weight_floor）

---

## 7. 训练：UniAD Planning Head 微调

训练配置不变（参见原计划 §5），仅数据源变更。

### 7.1 Loss

$$\mathcal{L}_A = \text{SmoothL1}(\hat\tau, \tau_\text{teacher}) + 0.3 \cdot \text{SmoothL1}(\hat{a}_\text{ctrl}, a_\text{ctrl,teacher}) + 0.5 \cdot \mathcal{L}_\text{col}(\hat\tau, \text{occ})$$

### 7.2 训练入口

```bash
torchrun --nproc_per_node=8 scripts/phase2/finetune_A.py \
    --cache_dir cache/ \
    --teacher_pool_dir teacher_pool/ \
    --uniad_ckpt /path/to/uniad_pretrained.pth \
    --output_dir results/phase2_replay_sft/ \
    --lr 1e-5 --epochs 2 --batch_size 4
```

---

## 8. 评测 E4

### 8.1 分组报告（修正后）

- By adv_level: {idm, attack, standard, mild}（**注意：adv_level 描述 NPC 行为，不是 ego 模式**）
- By teacher source: adversarial_survival / cross_model_best / ego_shield / pre_collision / mix
- By NPC difficulty: passive(idm) vs adversarial(attack+standard+mild)

### 8.2 期望指标

| 指标 | E1 (UniAD) | E4 (A) 最低成功线 | E4 (A) 强结果 |
|------|-----------|------------------|--------------|
| PDMS | ~0.45 | 0.48 (+0.03) | 0.50-0.55 (+0.05~0.10) |
| 碰撞率 | ~82% | 67-70% (-15%) | 49-57% (-30~40%) |
| hdscore | ~0.30 | 0.33+ | 0.38-0.45 |

---

## 9. 算力预算（修正后）

| 子阶段 | 硬件 | 预计时间 |
|--------|------|---------|
| 磁盘 teacher 提取 | CPU | 0.5 天 |
| EgoSafetyShield replay (184 rollouts) | 8 × A40 推理 | 0.2-0.3 天 |
| Adaptive 补齐 (~200) | 8 × A40 推理 | 0.3 天 |
| 开发 + 调试 | 1-2 GPU | 1-2 天 |
| A 训练 (2 epochs) | 8 × A40 | 2-3 天 |
| Val 评测 | 1-2 GPU | 4 小时 |
| **总计** | — | **~5-7 天** |

---

## 10. 风险控制

1. **所有 teacher 必须是 ego 轨迹**：禁止使用 NPC 侧 shield/guard 修正轨迹
2. **EgoSafetyShield ≠ GlobalSafetyShield**：前者是 ego 侧简单修正（replay_expert.py L110），后者是 NPC 侧四层防护
3. **NPC=IDM 条件的 teacher 降权**：weight=0.3，总占比上限 20%
4. **teacher_quality_flag 样本级**：同一回合不同帧可来自不同 teacher
5. **label 坐标系**：全部 ego/LiDAR (6,2)

---

## 11. Phase 2 产出物清单

| 产出 | 路径 | 用途 |
|------|------|------|
| Teacher pool | `teacher_pool/{ego_shield,disk_teachers}/` | Phase 2 训练 + Phase 3 MPA-lite |
| A checkpoint | `results/phase2_replay_sft/checkpoint.pth` | E4 评测 + Phase 3 base model |
| 评测结果 | `results/phase2_replay_sft/eval_val.csv` | E4 指标 |
| Teacher manifest | `teacher_pool/manifest.json` | 覆盖统计 |
| Adaptive report | `teacher_pool/adaptive/coverage_report.json` | label_starved 统计 |
