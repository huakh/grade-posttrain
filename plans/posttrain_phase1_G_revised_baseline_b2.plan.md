---
name: "PostTrain Phase 1: G-revised Baseline"
overview: "【历史 sanity 阶段】Risk-weighted BC on safe-replay labels。已完成 pipeline sanity check 使命。Phase 1 的 teacher 体系（Shield-corrected/IDM-replay/Hybrid）已被 Phase 2 的新体系（adversarial_survival/cross_model_best/ego_shield_corrected 等）取代。Phase 1 checkpoint 不用于后续阶段初始化。"
todos:
  - id: p1-label-selector
    content: "【历史完成】实现 posttrain/baseline_G/label_selector.py: Phase 1 三来源标签选择（已被 Phase 2 新 teacher 体系取代）"
    status: pending
  - id: p1-dataset
    content: "实现 posttrain/data/replay_dataset.py: 兼容 NuScenesE2EDataset 接口的 dataset，读 cache + label_recovery_policy"
    status: pending
  - id: p1-trainer
    content: "实现 scripts/phase1/weighted_sft.py (~250行): G-revised trainer（冻结backbone，只训planning head末端MLP）"
    status: pending
  - id: p1-train-run
    content: "运行 G-revised 训练: 8×A40, lr=1e-5, 1 epoch, AdamW"
    status: pending
  - id: p1-eval
    content: "在 val split 评测 E3: 对比 E1 (UniAD pretrained) 验证 PDMS +0.02~0.05"
    status: pending
  - id: p1-sanity-gate
    content: "Sanity gate 判定: E3 vs E1 有稳定小提升 → Go; 否则排查 bug"
    status: pending
isProject: false
---

# PostTrain Phase 1: G-revised — Risk-weighted BC on Safe-replay Labels

**定位**: Pipeline sanity check + 最轻量 baseline + 论文实验 E3。
**前置**: Phase 0 全部完成（audit_failed.json 清零、label_recovery_policy.json 已判定、split_manifest.json 已生成）。

> **⚠️ 历史阶段文档**
> Phase 1 已完成 pipeline sanity check 使命，作为历史 sanity 阶段保留。
> - **不定义当前项目的 teacher 主线**：当前 teacher 体系由 Phase 2（adversarial_survival / cross_model_best / ego_shield_corrected / pre_collision_best / disk_recover_success）定义
> - **Phase 1 checkpoint 不用于 Phase 2+ 初始化**
> - Phase 1 的 61.1% 训练标签来自 NPC=IDM 条件下 AD 轨迹（低挑战度场景），teacher 质量有限但管道通路验证有效
> - 下文的标签来源描述（Shield-corrected / IDM-replay / Hybrid）为 **Phase 1 历史实现**，已被 Phase 2 的新 teacher 体系取代

---

## 1. 安全标签选择器

### 1.1 `posttrain/baseline_G/label_selector.py`（~150 行）

> **[历史实现]** 以下三来源为 Phase 1 的历史标签方案。当前项目 teacher 主线由 Phase 2 定义。

**三来源安全标签**（优先级从高到低，Phase 1 历史实现）:

| 优先级 | 来源 | 条件 | Label 空间 |
|--------|------|------|-----------|
| 1 | Shield-corrected | `shield_corrected_flag[t] == True` | shield 修正后的轨迹 (6,2) ego系 |
| 2 | IDM-replay | 同 scene_id 下 `termination_reason == route_complete` 的 idm 回合 | 其在同一 rel_time 的 ego 未来 6 点 |
| 3 | Hybrid | IDM 纵向 + 原 planned_traj 横向（仅横向 shield 未触发时） | 组合 (6,2) |

**禁用**: 失败回合自身的 `planned_traj`。

```python
class SafeLabelSelector:
    def __init__(self, cache_dir, split_manifest, label_policy):
        self.cache_dir = cache_dir
        self.manifest = json.load(open(split_manifest))
        self.policy = json.load(open(label_policy))
        self._build_idm_index()  # scene_id → 成功 idm 回合索引

    def _build_idm_index(self):
        """为每个 scene_id 找到 route_complete 的 idm 回合。"""
        self.idm_index = {}  # scene_id → list of (episode_path, cache_entry)
        meta = pd.read_parquet(f"{self.cache_dir}/meta_index.parquet")
        idm_success = meta[
            (meta['adv_level'] == 'idm') &
            (meta['termination_reason'] == 'route_complete')
        ]
        for _, row in idm_success.iterrows():
            self.idm_index.setdefault(row['scene_id'], []).append(row)

    def get_label(self, episode_cache, frame_idx, scene_id):
        """返回 (label_traj_6x2, source_type, weight) 或 None。"""
        # 优先级 1: Shield-corrected
        # 必须同时检查 flag=True 且 traj 字段非 None（Phase 0 cache 中
        # shield_corrected_traj_6x2 仅在 Phase 0-Pre 120 回合 shield 实际
        # 触发时填充，其余回合该字段为 None 直到 Phase 2 replay 后补全）
        shield_traj = episode_cache.get('shield_corrected_traj_6x2')
        if (episode_cache['shield_corrected_flag'][frame_idx]
                and shield_traj is not None
                and shield_traj[frame_idx] is not None):
            return shield_traj[frame_idx], 'shield_corrected', 1.0

        # 优先级 2: IDM-replay（从磁盘 idm 成功回合直接提取，不依赖 Phase 2）
        if scene_id in self.idm_index:
            idm_traj = self._retrieve_idm_label(scene_id, frame_idx)
            if idm_traj is not None:
                return idm_traj, 'idm_replay', 1.0

        # 优先级 3: Hybrid（IDM 纵向 + 原 planned_traj 横向）
        hybrid = self._compute_hybrid_label(episode_cache, frame_idx)
        if hybrid is not None:
            return hybrid, 'hybrid', 0.8

        return None  # 该帧不参与训练
```

### 1.2 Label 空间遵从 `label_recovery_policy.json`

- 若 `mode == "disk_recover"`: 使用 `planned_traj_lidar_6x2` 从 cache
- 若 `mode == "down_weight"`: 使用 disk 回退但 weight × 0.7
- 若 `mode == "teacher_rerun_only"`: **必须**用 teacher 重跑产出的轨迹。**但 Phase 1 时 Phase 2 replay 尚未运行**，因此 Phase 1 在此模式下只能使用以下两类标签：
  1. Phase 0-Pre 120 回合中 shield 实际触发的帧（`shield_corrected_flag == True` 且 `shield_corrected_traj_6x2 is not None`）
  2. 磁盘 idm 回合中 `route_complete && rc > 0.8 && 无碰撞` 的直接成功回合
  - **预期可用标签量较少**。若可用标签 < 5000 帧，应降低 lr 到 5e-6，增加 weight decay 到 0.05，并在日志中记录实际可用标签数以供排查

---

## 2. Dataset 实现

### 2.1 `posttrain/data/replay_dataset.py`（~250 行）

兼容 UniAD 的 `NuScenesE2EDataset` 接口，但数据从 cache 读取。

```python
class HugsimReplayDataset(torch.utils.data.Dataset):
    def __init__(self, cache_dir, split, label_selector, ad_model='uniad'):
        self.cache_dir = cache_dir
        manifest = json.load(open(f"{cache_dir}/split_manifest.json"))
        meta = pd.read_parquet(f"{cache_dir}/meta_index.parquet")
        self.episodes = meta[
            (meta['split'] == split) &
            (meta['ad_model'] == ad_model) &
            (meta['pass_audit'] == True)
        ].reset_index(drop=True)
        self.label_selector = label_selector
        self._build_frame_index()

    def _build_frame_index(self):
        """展开为 (episode_idx, frame_idx) 的平铺索引。"""
        self.frames = []
        for ep_idx, ep_row in self.episodes.iterrows():
            cache = torch.load(f"{self.cache_dir}/frames/{ep_row['ad_model']}/{ep_row['scenario']}.pt")
            n_frames = cache['command'].shape[0]
            for t in range(n_frames):
                label = self.label_selector.get_label(cache, t, ep_row['scene_id'])
                if label is not None:
                    self.frames.append((ep_idx, t, label))

    def __getitem__(self, idx):
        ep_idx, t, (label_traj, source, weight) = self.frames[idx]
        ep_row = self.episodes.iloc[ep_idx]
        cache = torch.load(...)  # lazy load with LRU cache

        return {
            'can_bus': cache['can_bus'][t],
            'command': cache['command'][t],
            'ego_state': cache['ego_state'][t],
            'label_traj': label_traj,        # (6, 2) ego/LiDAR
            'weight': weight,
            'source': source,
            'per_step_metrics': cache['per_step_metrics'][t],
        }
```

---

## 3. G-revised Trainer

### 3.1 `scripts/phase1/weighted_sft.py`（~250 行）

**训练配置**:
- 冻结: backbone + perception heads
- 只训: `PlanningHeadSingleMode` 的末端 MLP
- lr: 1e-5
- Epoch: 1
- Optimizer: AdamW, weight_decay=0.01
- 硬件: 8 × A40 (DDP)
- Mixed precision: fp16

**权重公式**:

$$w_t = \min\bigl(\alpha \cdot e^{-\text{PDMS}_t / \tau} + \beta \cdot \mathbb{1}[\text{collision within } \delta] + \gamma \cdot \mathbb{1}[\text{dac}_t = 0],\; w_{\max}\bigr)$$

参数: alpha=1.0, beta=5.0, gamma=3.0, tau=0.3, delta=2 (0.5s lookahead), **w_max=8.0**

```python
def compute_sample_weight(metrics, collision_step, frame_idx, w_max=8.0):
    pdms = metrics[4]  # per_step_metrics[4] = pdms
    dac = metrics[1]   # per_step_metrics[1] = dac

    w = 1.0 * math.exp(-pdms / 0.3)
    if collision_step is not None and 0 < (collision_step - frame_idx) <= 2:
        w += 5.0
    if dac == 0:
        w += 3.0

    return min(w, w_max)
```

**Loss**:

```python
loss = w_t * F.smooth_l1_loss(pred_traj, label_traj)       # 主 trajectory regression
     + 0.1 * F.smooth_l1_loss(pred_ctrl, actual_ctrl)       # control auxiliary
# pred_ctrl = (acc, steer_rate) 从 traj2control(pred_traj)
# actual_ctrl = infos.pkl 的 (accelerate, steer_rate) at t+1
```

### 3.2 训练脚本结构

```python
def main():
    # 1. 读取 Phase 0 输出
    label_policy = json.load(open('audit/label_recovery_policy.json'))
    vocab = json.load(open('audit/adv_level_vocab.json'))
    assert set(vocab['whitelist']) == {'idm', 'attack', 'standard', 'mild'}

    # 2. 构建 dataset
    selector = SafeLabelSelector('cache/', 'cache/split_manifest.json', label_policy)
    train_ds = HugsimReplayDataset('cache/', split='train', label_selector=selector, ad_model='uniad')

    # 3. 加载 UniAD pretrained
    model = load_uniad_pretrained(ckpt_path)
    freeze_backbone_and_perception(model)

    # 4. 训练
    trainer = DDPTrainer(model, train_ds, lr=1e-5, epochs=1, batch_size=8)
    trainer.fit()

    # 5. 保存 checkpoint
    trainer.save('results/phase1_g_revised/checkpoint.pth')
```

---

## 4. 评测

### 4.1 Val Split 评测

在 val split (31 scenes × 4 adv_level × 3 ad_model = 372 回合) 上运行 E3 (G-revised UniAD)。

**评测指标**:
- PDMS (全 val 平均)
- 碰撞回合比例
- hdscore = PDMS × route_completion
- 分 adv_level 报告: {idm, attack, standard, mild}

### 4.2 对比 E1 (UniAD pretrained baseline)

**Phase 1 定位为 smoke-test，不承担主结果。** 在 `teacher_rerun_only` 模式下有效标签可能很少，期望应保守。

**降级规则**：若 Phase 0 后可用标签总帧数 < 10k，Phase 1 直接降级为"内部 sanity check，不进论文主表"——此时训练集太小，E3 指标无统计意义，强行列入主表反而拉低论文说服力。降级不影响 Phase 2 继续（Phase 2 有自己的 teacher replay 补充标签）。

| 指标 | E1 (UniAD) | E3 (G-revised) | Delta |
|------|-----------|----------------|-------|
| PDMS | ~0.45 | 期望 0.46-0.47 | +0.01~0.02 |
| 碰撞率 | ~82% | 期望 77-82% | -0~5% |

### 4.3 Sanity Gate 判定

| 判定 | 条件 | 行动 |
|------|------|------|
| **Go** | E3 PDMS > E1 PDMS + 0.01 **或** collision rate 下降 ≥ 5% | 继续 Phase 2 |
| **Strong Go** | E3 PDMS > E1 PDMS + 0.02 | 主线信心更强 |
| **Bug** | E3 PDMS <= E1 PDMS **且** collision 无变化或恶化 | 停止，排查 label 选择 / loss 计算 / 坐标系 |

---

## 5. 新增/改动代码清单

| 文件 | 行数 | 用途 |
|------|------|------|
| `posttrain/baseline_G/__init__.py` | ~5 | 包初始化 |
| `posttrain/baseline_G/label_selector.py` | ~150 | 三来源安全标签选择 |
| `posttrain/baseline_G/trainer.py` | ~200 | 权重计算 + loss |
| `posttrain/data/replay_dataset.py` | ~250 | 通用 dataset（Phase 1/2 复用） |
| `scripts/phase1/weighted_sft.py` | ~250 | G-revised 训练入口 |
| `scripts/eval/evaluate_all.py` | ~200 | 评测入口（Phase 1-5 复用） |

---

## 6. 算力预算

| 子阶段 | 硬件 | 预计时间 |
|--------|------|---------|
| 开发 + 调试 | 1-2 GPU | 2-3 天 |
| G-revised 训练 | 8 × A40 | ~3 GPU-hr (1 epoch) |
| Val 评测 | 1-2 GPU | ~4 小时 |
| **总计** | — | **~4-5 天** |

---

## 7. 风险与注意事项

1. **Phase 1 可用标签可能很少**: 如果 `label_recovery_policy.json` 判定为 `teacher_rerun_only`，且 Phase 2 replay 尚未运行，Phase 1 只能使用 shield_corrected 帧 + idm 直接成功回合。这可能导致训练集很小。
   - **缓解**: 如果可用标签 < 5000 帧，降低 lr 到 5e-6，增加 weight decay 到 0.05
2. **不改 UniAD 模型结构**: 只冻结 + 微调末端 MLP，复用 `projects/mmdet3d_plugin/uniad/dense_heads/planning_head.py` 接口
3. **坐标系必须统一**: 所有 label 在 ego/LiDAR (6,2) 空间；从 cache 读取时验证 shape
