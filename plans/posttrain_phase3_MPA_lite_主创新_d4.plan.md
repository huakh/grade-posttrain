---
name: "PostTrain Phase 3: MPA-lite 主创新"
overview: "Model-based Policy Adaptation — 在 base policy 输出之上挂轻量 candidate generator + risk/utility head + 两阶段选择。论文主方法（E5）。分为 Phase 3-A 吞吐 benchmark 和 Phase 3-B 主体实现。锁死 K_train=32 / K_infer=16。收益预期：稳健增益 PDMS +0.02~0.05 / 碰撞率再降 5~15%；强结果 PDMS +0.05+ / 碰撞率再降 15~25%。工期约 2 周（benchmark-driven）。"
todos:
  - id: p3-a-benchmark-impl
    content: "实现 throughput_benchmark.py (~120行): 100 state × K∈{16,32} × horizon=8 实测"
    status: pending
  - id: p3-a-benchmark-run
    content: "运行 benchmark, 输出 phase3_cost_profile.json（Phase 3 唯一入口）"
    status: pending
  - id: p3-scale-decision
    content: "基于 benchmark 反推 N_state∈{30k,20k,10k}，写入 phase3_scale_decision.json"
    status: pending
  - id: p3-candidate-generator
    content: "实现 candidate_generator.py (~220行): 结构化扰动 + adapter residual + retrieval"
    status: pending
  - id: p3-memory-bank
    content: "实现 memory_bank.py (~200行): FAISS IVF-PQ 全局 memory bank（264-d key）"
    status: pending
  - id: p3-adapter
    content: "实现 adapter.py (~180行): 2-layer transformer, d_model=128, ~1M params"
    status: pending
  - id: p3-risk-head
    content: "实现 risk_head.py (~150行): 3-layer MLP → (s_pdms, s_col, s_ep), ~300K params"
    status: pending
  - id: p3-scoring-data
    content: "生成训练数据: positive/negative/self candidates 在 HUGSIM 上跑 2s 短 rollout 打分"
    status: pending
  - id: p3-train-mpa
    content: "实现 + 运行 train_mpa.py (~400行): BCE(s_col) + MSE(s_pdms, s_ep) + Hinge loss"
    status: pending
  - id: p3-two-stage-selector
    content: "实现 two_stage_selector.py (~100行): Stage1 filter s_col > theta_col, Stage2 rank s_pdms+lambda*s_ep"
    status: pending
  - id: p3-theta-calibration
    content: "在 val split 校准 theta_col 和 lambda，输出 theta_col_calibration.json"
    status: pending
  - id: p3-inference-hook
    content: "实现 inference_hook.py (~150行) + 修改 e2e.py 插入 hook"
    status: pending
  - id: p3-eval-e5
    content: "Val 评测 E5 (A+MPA-lite): 稳健增益 PDMS +0.02~0.05 / 碰撞率再降 5~15%；强结果 PDMS +0.05+ / 碰撞率再降 15~25%"
    status: pending
isProject: false
---

# PostTrain Phase 3: MPA-lite — Model-based Policy Adaptation

**定位**: 论文主创新方法，实验 E5。在 base policy (E4) 输出之上挂轻量 candidate + rerank。
**前置**: Phase 2 完成（A checkpoint 可用 + teacher_pool 已生成）。
**参考**: MPA (CVPR 2025 FMEA workshop)，只参考思想不强依赖。

---

## 1. Phase 3-A: 吞吐 Benchmark（必做，1-2 天）

### 1.1 为什么必须先做 benchmark

v2.1 的 "3.3 GPU-day" 估算偏乐观（算术错误：30k×16=48 万而非 96 万）。实际吞吐受 3DGS 渲染、UniAD 前传、score 计算、场景切换开销影响。**不实测就不能定规模。**

### 1.2 `scripts/phase3/throughput_benchmark.py`（~120 行）

```python
def run_benchmark(runner, n_states=100, K_values=[16, 32], horizon=8):
    """
    实测三件事:
    1. 单 candidate 2s 打分 wall-clock（含渲染+前传+score）
    2. Batch 并行效率（8 candidate 同时 vs 串行）
    3. 场景切换 / scene.ply+ground.ply 加载开销
    """
    results = {'single_candidate_ms': [], 'batch_8_ms': [], 'scene_switch_ms': []}

    # 随机抽 100 个 high-risk state（从 cache 中 pdms < 0.5 的帧）
    states = sample_high_risk_states(cache_dir, n=n_states)

    for state in states:
        # 单 candidate 计时
        for K in K_values:
            t0 = time.time()
            for k in range(K):
                candidate = perturb_trajectory(state.base_traj, k)
                score = runner.step_score(candidate, horizon=horizon)
            single_time = (time.time() - t0) / K * 1000
            results['single_candidate_ms'].append(single_time)

            # Batch 并行（8 路）
            t0 = time.time()
            candidates = [perturb_trajectory(state.base_traj, k) for k in range(min(K, 8))]
            scores = runner.batch_step_score(candidates, horizon=horizon)
            batch_time = (time.time() - t0) * 1000
            results['batch_8_ms'].append(batch_time)

    # 场景切换
    for i in range(20):
        t0 = time.time()
        runner.reset(random_scenario())
        results['scene_switch_ms'].append((time.time() - t0) * 1000)

    return results
```

### 1.3 输出 `results/phase3_cost_profile.json`

```json
{
    "single_candidate_mean_ms": 3800,
    "single_candidate_p95_ms": 5100,
    "batch_8_mean_ms": 4600,
    "batch_parallel_efficiency": 6.61,
    "scene_switch_mean_ms": 28400,
    "state_per_sec_K32": 0.065,
    "state_per_sec_K16": 0.13,
    "timestamp": "2026-04-25T10:30:00",
    "hardware": "8xA40_48GB",
    "K_tested": [16, 32],
    "horizon": 8,
    "note": "state_per_sec = 每秒在 8×A40 上完成多少个 state 的全 K 候选打分（含渲染+前传+score+场景切换均摊）"
}
```

**硬约束**: 此文件不存在 → 禁止写 `phase3_scale_decision.json` → 禁止开始大规模打分。

### 1.4 规模反推

```python
def compute_scale_decision(cost_profile, budget_wallclock_days=5):
    """K_train 恒为 32（冻结参数），仅调整 N_state。"""
    K_TRAIN = 32  # 锁死，不可变
    state_per_sec = cost_profile['state_per_sec_K32']
    budget_seconds = budget_wallclock_days * 86400

    options = [
        {'N_state': 30000, 'K_train': K_TRAIN, 'total_candidates': 30000 * K_TRAIN},
        {'N_state': 20000, 'K_train': K_TRAIN, 'total_candidates': 20000 * K_TRAIN},
        {'N_state': 10000, 'K_train': K_TRAIN, 'total_candidates': 10000 * K_TRAIN},  # 保底
    ]

    for opt in options:
        wall_time = opt['N_state'] / state_per_sec  # 按 state 计时
        opt['wall_time_days'] = wall_time / 86400
        opt['feasible'] = wall_time <= budget_seconds

    selected = next(o for o in options if o['feasible'])
    return selected
```

输出 `results/phase3_scale_decision.json`:
```json
{
    "N_state": 20000,
    "K_train": 32,
    "K_infer": 16,
    "total_candidates": 640000,
    "estimated_wall_days": 3.56,
    "budget_wall_days": 5,
    "state_per_sec_K32_used": 0.065,
    "derivation": "20000 / 0.065 / 86400 = 3.56 days",
    "selected_from": "benchmark_driven"
}
```

---

## 2. MPA-lite 架构

### 2.1 总体流程

```
base UniAD 输出 tau0 (6,2) ego系
    ├── candidate_generator → {tau0, tau1, ..., tau_K}
    │     ├── Structured perturbation (10-11 条)
    │     ├── Adapter residual (3-8 条)
    │     └── Retrieval (2 条, seen/unseen 分支)
    ├── risk_head(scene_feat, candidates) → scores R^K×3 (s_pdms, s_col, s_ep)
    └── two_stage_selector
          ├── Stage 1: filter s_col > theta_col
          ├── Stage 2: rank by s_pdms + lambda * s_ep
          └── fallback: argmin s_col
```

### 2.2 Candidate Generator（`posttrain/mpa_lite/candidate_generator.py` ~220 行）

**K_train=32 / K_infer=16 分配**:

| 来源 | 推理(K=16) | 训练(K=32) |
|------|-----------|-----------|
| Base tau0 | 1 | 1 |
| Longitudinal decel {0.5,0.7,0.85,1.0}× | 4 | 4 |
| Lateral offset {-1.5,-0.75,+0.75,+1.5}m | 4 | 4 |
| Time-scaled {0.7,1.3}× | 2 | 2 |
| Adapter residual | 3 | 8 |
| Retrieval | 2 | 13 |
| **合计** | **16** | **32** |

所有 candidate 在 ego系 (6,2)。

```python
class CandidateGenerator:
    def __init__(self, adapter, memory_bank, K_train=32, K_infer=16):
        self.adapter = adapter
        self.memory_bank = memory_bank

    def generate(self, tau0, scene_feat, mode='infer', scene_id=None):
        K = self.K_infer if mode == 'infer' else self.K_train
        candidates = [tau0]  # 1: base

        # Structured perturbation
        for scale in [0.5, 0.7, 0.85, 1.0]:
            candidates.append(tau0 * scale)  # longitudinal
        for offset in [-1.5, -0.75, 0.75, 1.5]:
            c = tau0.clone()
            c[:, 1] += offset  # lateral
            candidates.append(c)
        for t_scale in [0.7, 1.3]:
            candidates.append(self._time_scale(tau0, t_scale))

        # Adapter residual
        n_adapter = 3 if mode == 'infer' else 8
        residuals = self.adapter(scene_feat, tau0, n=n_adapter)
        for r in residuals:
            candidates.append(tau0 + r.clamp(-2, 2))

        # Retrieval（带 None fallback 保护）
        n_retrieval = 2 if mode == 'infer' else 13
        retrieved = self._retrieve(scene_feat, scene_id, n=n_retrieval, mode=mode)
        if retrieved is None:
            for offset in np.linspace(-2.0, 2.0, n_retrieval):
                c = tau0.clone()
                c[:, 1] += offset
                candidates.append(c)
        else:
            candidates.extend(retrieved)

        assert len(candidates) == K
        return torch.stack(candidates)  # (K, 6, 2)
```

### 2.3 Retrieval 逻辑（`posttrain/mpa_lite/memory_bank.py` ~200 行）

**训练/推理分离**:

| 场景 | 检索方式 | Key |
|------|---------|-----|
| Train (same scene) | `(scene_id, command, rel_time)` → teacher_pool top-k | 精确匹配 |
| Inference unseen (primary) | FAISS IVF-PQ global memory bank | 264-d: BEV pooled(256) + cmd(3) + ego_speed(1) + risk_bucket(4) |
| Inference fallback | structured-only（丢 retrieval，补 lateral offset） | — |
| Train-scene sanity | same-scene retrieval（仅 ablation） | 精确匹配 |

```python
class GlobalMemoryBank:
    def __init__(self, teacher_pool_dir, cache_dir, d=264):
        self.d = d
        self.index = None  # FAISS IVF-PQ
        self.trajectories = []  # 对应的 teacher trajectories

    def build(self, split='train'):
        """从 train split 的修正后 teacher (adversarial_survival / cross_model_best / ego_shield_corrected / pre_collision_best / disk_recover_success) 构建索引。"""
        keys, trajs = [], []
        for episode in train_episodes:
            cache = load_cache(episode)
            bev_pooled_all = cache.get('bev_pooled')
            if bev_pooled_all is None:
                continue  # 跳过无 BEV 特征的回合（Phase 3 前须补跑 BEV 预提）
            for t in range(n_frames):
                flag = cache['teacher_quality_flag'][t]
                if flag in [0, 1, 2, 3, 4]:  # adversarial_survival, cross_model_best, ego_shield_corrected, pre_collision_best, disk_recover_success
                    # 264-d key
                    bev_pooled = bev_pooled_all[t]
                    cmd_onehot = F.one_hot(cache['command'][t], 3).float()
                    ego_speed = cache['ego_state'][t, 6:7]
                    risk_onehot = F.one_hot(cache['risk_bucket'][t], 4).float()
                    key = torch.cat([bev_pooled, cmd_onehot, ego_speed, risk_onehot])
                    keys.append(key.numpy())
                    trajs.append(teacher_pool.get_traj(episode, t))

        keys = np.stack(keys).astype('float32')  # ~60k × 264
        # FAISS IVF-PQ
        quantizer = faiss.IndexFlatL2(self.d)
        self.index = faiss.IndexIVFPQ(quantizer, self.d, 256, 32, 8)
        self.index.train(keys)
        self.index.add(keys)
        self.trajectories = trajs
        # 索引大小 ~40 MB

    def query(self, query_key, k=2, distance_threshold=50.0, latency_threshold_ms=5):
        """查询 k 近邻；超时或距离过大时 fallback。"""
        t0 = time.time()
        distances, indices = self.index.search(query_key.reshape(1, -1), k)
        latency_ms = (time.time() - t0) * 1000

        if latency_ms > latency_threshold_ms or distances[0, 0] > distance_threshold:
            return None  # fallback to structured-only

        return [self.trajectories[i] for i in indices[0]]
```

### 2.4 Adapter（`posttrain/mpa_lite/adapter.py` ~180 行）

```python
class MPAAdapter(nn.Module):
    """2-layer transformer, d_model=128, ~1M params."""
    def __init__(self, bev_dim=256, traj_dim=12, d_model=128, n_heads=4, n_layers=2):
        super().__init__()
        self.input_proj = nn.Linear(bev_dim + traj_dim, d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=256)
        self.encoder = nn.TransformerEncoder(encoder_layer, n_layers)
        self.output_heads = nn.ModuleList([
            nn.Linear(d_model, 12) for _ in range(8)  # 最多 8 条 residual
        ])

    def forward(self, scene_feat, tau0, n=3):
        """输出 n 条 residual trajectory (6,2)。"""
        tau0_flat = tau0.reshape(-1)  # (12,)
        x = torch.cat([scene_feat, tau0_flat])  # (268,)
        x = self.input_proj(x).unsqueeze(0)     # (1, d_model)
        x = self.encoder(x)
        residuals = [head(x.squeeze(0)).reshape(6, 2).clamp(-2, 2) for head in self.output_heads[:n]]
        return residuals
```

### 2.5 Risk/Utility Head（`posttrain/mpa_lite/risk_head.py` ~150 行）

```python
class RiskUtilityHead(nn.Module):
    """3-layer MLP, d_hidden=256, ~300K params."""
    def __init__(self, scene_dim=256, traj_dim=12, d_hidden=256):
        super().__init__()
        input_dim = scene_dim + traj_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, d_hidden), nn.ReLU(),
            nn.Linear(d_hidden, d_hidden), nn.ReLU(),
            nn.Linear(d_hidden, 3),  # (s_pdms, s_col, s_ep)
        )

    def forward(self, scene_feat, candidates):
        """
        scene_feat: (D,)
        candidates: (K, 6, 2)
        返回: (K, 3) — s_pdms, s_col, s_ep
        """
        K = candidates.shape[0]
        traj_flat = candidates.reshape(K, -1)  # (K, 12)
        scene_expand = scene_feat.unsqueeze(0).expand(K, -1)
        x = torch.cat([scene_expand, traj_flat], dim=-1)
        scores = self.net(x)
        scores[:, 0] = torch.sigmoid(scores[:, 0])  # s_pdms ∈ [0,1]
        scores[:, 1] = torch.sigmoid(scores[:, 1])  # s_col ∈ [0,1]
        scores[:, 2] = torch.sigmoid(scores[:, 2])  # s_ep ∈ [0,1]
        return scores
```

---

## 3. 训练数据构造

### 3.1 三类候选标签

| 类型 | 来源 | s_pdms | s_col | s_ep |
|------|------|--------|-------|------|
| Positive | teacher_pool safe-replay 轨迹 | 高 | 低 | 高 |
| Negative | attack 回合碰撞前的 planned_traj | 低 | 高 | 低 |
| Self | base tau0 + 结构化扰动 + 2s HUGSIM rollout | 实测 | 实测 | 实测 |

**Self candidates 打分**: 用 `sim/utils/score_calculator.py:step_score(env_state, horizon_steps=8)` 做 2s 前瞻（不做全程 rollout）。

### 3.2 打分脚本 `scripts/phase3/run_scoring.py`

```bash
python scripts/phase3/run_scoring.py \
    --cost_profile results/phase3_cost_profile.json \
    --scale_decision results/phase3_scale_decision.json \
    --cache_dir cache/ \
    --teacher_pool_dir teacher_pool/ \
    --output_dir results/phase3_scoring/ \
    --n_gpus 8
```

**Phase 3 启动前 operational gate**：若 memory bank 有效样本数 < 30k，或 `teacher_quality_flag ∈ {adversarial_survival, cross_model_best, ego_shield_corrected, pre_collision_best, disk_recover_success}` 的有效帧密度不足（< 0.3 帧/回合），则 E5 主实验先跑 structured-only，再基于 structured-only 结果决定是否补跑 retrieval。否则可能花大量时间 debug retrieval，但实际是 teacher bank 太稀疏。

**按 phase3_scale_decision.json 决定的规模运行**（3-5 天 on 8×A40）。

---

## 4. MPA-lite 训练

### 4.1 `posttrain/mpa_lite/trainer.py`（~400 行）

**Loss**:

$$\mathcal{L}_\text{MPA} = \text{BCE}(s_\text{col}, y_\text{col}) + \text{MSE}(s_\text{pdms}, y_\text{pdms}) + \text{MSE}(s_\text{ep}, y_\text{ep}) + 0.1 \cdot \text{Hinge}(s_\text{pdms}, s_\text{pdms}^\text{neg})$$

Hinge 项强制 positive candidate 的 s_pdms 高于 negative。

**训练配置**:
- 冻结: base UniAD 模型 + planning_head (Phase 2 产出)
- 只训: Adapter (~1M params) + Risk head (~300K params)
- lr: 3e-4
- Epochs: 先按 10 / 15 两档跑（不默认上 20；若 val loss 在 10 epoch 后仍有明显下降再追加到 15）
- Batch size: 256 (state level)

### 4.2 训练

```bash
torchrun --nproc_per_node=8 posttrain/mpa_lite/trainer.py \
    --scoring_dir results/phase3_scoring/ \
    --base_ckpt results/phase2_replay_sft/checkpoint.pth \
    --output_dir results/phase3_mpa_lite/ \
    --lr 3e-4 \
    --epochs 10 \
    --wandb_project hugsim_posttrain
```

时间: 1-2 天 (只训小模型)。

---

## 5. 两阶段选择 + 校准

### 5.1 `posttrain/mpa_lite/two_stage_selector.py`（~100 行）

```python
class TwoStageSelector:
    def __init__(self, theta_col=0.3, lam=0.3):
        self.theta_col = theta_col
        self.lam = lam

    def select(self, candidates, scores, tau0_idx=0):
        """
        candidates: (K, 6, 2)
        scores: (K, 3) — s_pdms, s_col, s_ep
        """
        s_pdms, s_col, s_ep = scores[:, 0], scores[:, 1], scores[:, 2]

        # Stage 1: 硬 filter 高碰撞概率
        mask = s_col < self.theta_col
        # tau0 保护: 如果 tau0 被过滤但 s_col < 0.5，强制保留
        if not mask[tau0_idx] and s_col[tau0_idx] < 0.5:
            mask[tau0_idx] = True

        if mask.sum() == 0:
            # Fallback: 选 s_col 最低的
            return candidates[s_col.argmin()]

        # Stage 2: utility 排序
        filtered = candidates[mask]
        filtered_scores = scores[mask]
        utility = filtered_scores[:, 0] + self.lam * filtered_scores[:, 2]
        return filtered[utility.argmax()]
```

### 5.2 theta_col 校准（`posttrain/mpa_lite/theta_calibrator.py`）

在 val split 上做 ROC 分析:
- 扫 theta_col in [0.1, 0.2, 0.3, 0.4, 0.5]
- 选让 collision rate 不升但 PDMS 提升最大的阈值
- 初值 theta_col = 0.3

lambda 扫: {0, 0.1, 0.3, 0.5, 1.0}

输出 `results/theta_col_calibration.json`。

---

## 6. Inference Hook

### 6.1 `posttrain/mpa_lite/inference_hook.py`（~150 行）

```python
class MPALiteInferenceHook:
    def __init__(self, adapter_ckpt, risk_head_ckpt, memory_bank_path,
                 train_scenes, theta_col=0.3, lam=0.3, K=16):
        self.adapter = MPAAdapter.load(adapter_ckpt)
        self.risk_head = RiskUtilityHead.load(risk_head_ckpt)
        self.memory_bank = GlobalMemoryBank.load(memory_bank_path)
        self.selector = TwoStageSelector(theta_col, lam)
        self.train_scenes = set(train_scenes)
        self.K = K

    def __call__(self, tau0, scene_feat, scene_id):
        """在 e2e.py 的 plan_traj 输出后调用。"""
        retrieval_mode = "same_scene" if scene_id in self.train_scenes else "faiss_global"
        candidates = self.candidate_gen.generate(
            tau0, scene_feat, mode='infer',
            retrieval_mode=retrieval_mode, scene_id=scene_id)
        scores = self.risk_head(scene_feat, candidates)
        return self.selector.select(candidates, scores)
```

### 6.2 修改 `modified_src/ad_hooks/uniad_e2e_hooked.py`

在 `plan_traj = ...` 之后插入 ~40 行:

```python
if mpa_lite_hook is not None:
    plan_traj = mpa_lite_hook(plan_traj, scene_feat, scene_id)
```

---

## 7. 评测 E5

### 期望指标（保守设定，符合 rerank 类方法常见收益量级）

| 指标 | E4 (A) | E5 稳健增益 | E5 强结果 |
|------|--------|-----------|----------|
| PDMS | 0.48-0.55 | +0.02~0.05 | +0.05+ |
| 碰撞率 | 49-70% | 再降 5~15% | 再降 15~25% |

**稳健增益**即可论文立住；强结果是锦上添花。不把 PDMS +0.10 当预期，避免后期被目标绑架。

### Retrieval ablation（必做）

| 配置 | 用途 |
|------|------|
| Global memory bank | **主指标**（主表） |
| Structured-only | **对照**（主表） |
| Same-scene retrieval | **仅 ablation/附录** |

---

## 8. 算力预算

| 子阶段 | 硬件 | 预计时间 |
|--------|------|---------|
| Phase 3-A benchmark | 8 × A40 | 1-2 天 |
| Phase 3-B 候选打分 | 8 × A40 | 3-5 天（benchmark-driven） |
| Adapter + Risk head 训练 | 8 × A40 | 1-2 天 |
| Memory Bank (FAISS) 构建 | CPU | 0.5 天 |
| theta_col / lambda 校准 | 2 × A40 | 0.5 天 |
| **总计** | — | **6-10 天** |

---

## 9. Phase 3 产出物

| 产出 | 路径 |
|------|------|
| 吞吐 benchmark | `results/phase3_cost_profile.json` |
| 规模决策 | `results/phase3_scale_decision.json` |
| 打分数据 | `results/phase3_scoring/` |
| Adapter checkpoint | `results/phase3_mpa_lite/adapter.pth` |
| Risk head checkpoint | `results/phase3_mpa_lite/risk_head.pth` |
| Memory bank index | `results/phase3_mpa_lite/memory_bank.faiss` |
| 校准结果 | `results/theta_col_calibration.json` |
| E5 val 评测 | `results/phase3_mpa_lite/eval_val.csv` |
