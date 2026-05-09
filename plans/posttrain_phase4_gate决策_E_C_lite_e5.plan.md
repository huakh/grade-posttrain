---
name: "PostTrain Phase 4: Gate 决策 + E-lite/C-lite"
overview: "在 W6 结束时基于 MPA-lite val 指标做硬门槛三选一判定：cut / upgrade (C-lite) / default (E-lite)。不允许拖延或视情况。**E-lite 为唯一现实默认路径**（低维 IQL，2-4×A40 即可）；C-lite 仅当 benchmark 吞吐异常优秀且 U1-U5 全满足时才作为 bonus 路径触发——按当前示例吞吐 state_per_sec_K32=0.065 外推，C-lite 约需 42 天，U5 必然失败，因此 C-lite 不应被视为论文完整性的前提。工期约 1 周。"
todos:
  - id: p4-gate-script
    content: "实现 scripts/phase4/gate_decision.py: 自动读取 MPA-lite val 指标 + phase3_cost_profile，执行 cut/upgrade/default 判定"
    status: pending
  - id: p4-gate-run
    content: "运行 gate 判定，输出 results/phase4_decision.json（三选一）"
    status: pending
  - id: p4-elite-buffer
    content: "[Default 路径] 实现 posttrain/offline_rl_E/replay_buffer.py: 从 cache 构建 (s,a,r,s',done)"
    status: pending
  - id: p4-elite-reward
    content: "[Default 路径] 实现 posttrain/offline_rl_E/reward.py: 离线 fit(all_raw_rewards) 预计算 mean/std + clip ±10, terminal penalty -20"
    status: pending
  - id: p4-elite-iql
    content: "[Default 路径] 实现 posttrain/offline_rl_E/iql_trainer.py (~350行): IQL 算法训练"
    status: pending
  - id: p4-elite-hook
    content: "[Default 路径] 实现 posttrain/offline_rl_E/inference_hook.py: residual action hook"
    status: pending
  - id: p4-elite-train
    content: "[Default 路径] 运行 E-lite 训练: 2-4×A40, 2-3 天"
    status: pending
  - id: p4-clite-anchor
    content: "[Upgrade 路径] 实现 anchor_builder.py: k-means K=256 on train split trajectories"
    status: pending
  - id: p4-clite-score
    content: "[Upgrade 路径] 实现 scorer.py: 高风险帧子集 30k×256 打分"
    status: pending
  - id: p4-clite-head
    content: "[Upgrade 路径] 实现 hydra_planning_head.py: 5 并行 MLP 分数头"
    status: pending
  - id: p4-clite-train
    content: "[Upgrade 路径] 训练 C-lite: 8×A40, ~4 天"
    status: pending
  - id: p4-eval-e7
    content: "Val 评测 E7 (E-lite 或 C-lite)"
    status: pending
isProject: false
---

# PostTrain Phase 4: Gate 决策 + E-lite / C-lite

**定位**: Phase 4 补充对照实验（E7）。不预先二选一，由硬门槛决策树自动判定。
**前置**: Phase 3 MPA-lite val 评测完成。

---

## 1. Gate 决策（W6 结束时判定）

### 1.1 决策树

```
W6 结束 → 读取 MPA-lite val 指标
    ├── Cut gate 任一命中? → 是 → CUT（Phase 4 取消，W7 并入 VAD+ablation）
    ├── Upgrade gate 全部命中? → 是 → C-lite
    ├── Default gate 全部命中? → 是 → E-lite
    └── 都不满足 → 只做 VAD + ablation
```

**优先级**: cut > upgrade > default。

### 1.2 Cut Gate（任一命中即 cut）

| ID | 条件 |
|----|------|
| C1 | W6 结束时 Phase 3 MPA-lite 尚未完成训练或 val 评测 |
| C2 | MPA-lite val PDMS 改善 < 0.02 (相对 E4/A) |
| C3 | W7 开始时仍需修 P0/P1 基础设施 bug |

### 1.3 Upgrade Gate（全部满足才升级 C-lite）

| ID | 条件 |
|----|------|
| U1 | MPA-lite val PDMS 改善 >= +0.06 (相对 A) |
| U2 | 硬件预算仍有 8×A40 × >= 4 天 |
| U3 | `score_calculator.step_score()` 已通过 Phase 3 验证稳定 |
| U4 | Anchor k-means val in-cluster MSE < 0.3m |
| U5 | 基于 phase3_cost_profile.json，外推 30k×256 wall-clock <= 2.5 days on 8×A40 |

**U5 计算**（统一使用 `state_per_sec` 口径，不再用 `candidate_per_sec`）:
```python
state_per_sec_K32 = cost_profile['state_per_sec_K32']
state_per_sec_K256 = state_per_sec_K32 / (256 / 32)  # 线性外推
T_clite_days = 30000 / state_per_sec_K256 / 86400     # wall-clock days
if T_clite_days > 2.5:
    U5 = False  # 降级 E-lite
```

### 1.4 Default Gate（全部满足才跑 E-lite）

| ID | 条件 |
|----|------|
| G1 | MPA-lite val PDMS 改善 >= +0.03 (相对 A) |
| G2 | W6 结束时已出 val 结果 |
| G3 | W7 至少有 2×A40 × 2 天可用 |

### 1.5 `scripts/phase4/gate_decision.py`（~100 行）

```python
def decide_phase4():
    # 读取指标
    e4_pdms = load_metric('results/phase2_replay_sft/eval_val.csv', 'pdms_mean')
    e5_pdms = load_metric('results/phase3_mpa_lite/eval_val.csv', 'pdms_mean')
    cost_profile = json.load(open('results/phase3_cost_profile.json'))
    delta_pdms = e5_pdms - e4_pdms

    # Cut gate
    if not os.path.exists('results/phase3_mpa_lite/eval_val.csv'):
        return {'decision': 'cut', 'reason': 'C1: MPA-lite eval not complete'}
    if delta_pdms < 0.02:
        return {'decision': 'cut', 'reason': f'C2: delta_pdms={delta_pdms:.3f} < 0.02'}

    # Upgrade gate (U1-U5)
    u1 = delta_pdms >= 0.06
    u2 = check_remaining_budget() >= 4  # days
    u3 = verify_step_score_stable()

    # U4 前置: 轻量 preview k-means（只用 train split 20% 子集）
    # 仅用于 gate 判定，不作为正式 anchor vocab
    preview_anchors = preview_kmeans(
        cache_dir='cache/', K=256, sample_ratio=0.2, seed=42)
    u4_mse = compute_val_incluster_mse(preview_anchors, 'cache/', split='val')
    u4 = u4_mse < 0.3
    # 若 gate 通过进入 C-lite，正式 anchor 在 anchor_builder.py 中用全量数据重建

    state_per_sec_K32 = cost_profile['state_per_sec_K32']
    state_per_sec_K256 = state_per_sec_K32 / (256 / 32)
    T_clite = 30000 / state_per_sec_K256 / 86400
    u5 = T_clite <= 2.5

    if all([u1, u2, u3, u4, u5]):
        return {'decision': 'upgrade_clite', 'reason': 'U1-U5 all passed',
                'details': {'delta_pdms': delta_pdms, 'T_clite_days': T_clite}}

    # Default gate
    g1 = delta_pdms >= 0.03
    g2 = True  # already checked above
    g3 = check_remaining_budget() >= 2

    if all([g1, g2, g3]):
        return {'decision': 'default_elite', 'reason': 'G1-G3 passed'}

    return {'decision': 'none', 'reason': 'No gate satisfied, only VAD+ablation'}
```

输出 `results/phase4_decision.json`。

---

## 2. Default 路径: E-lite（冻结感知的低维 Offline IQL）

### 2.1 设计概要

- **冻结**: backbone + BEV encoder + perception head
- **动作空间**: 2-D `(acc, steer_rate)`（直接来自 infos.pkl）
- **状态空间**: BEV-pooled(256) + ego_state(10) + command(3) = **269-d**
- **算法**: IQL (Kostrikov et al., ICLR 2022)

### 2.2 Replay Buffer（`posttrain/offline_rl_E/replay_buffer.py` ~200 行）

```python
class OfflineReplayBuffer:
    def __init__(self, cache_dir, split='train', ad_model='uniad'):
        self.transitions = []  # (s_t, a_t, r_t, s_{t+1}, done_t)

    def build(self):
        for episode in self.train_episodes:
            cache = torch.load(episode_path)
            for t in range(n_frames - 1):
                s_t = self._build_state(cache, t)      # 269-d
                a_t = cache['ego_state'][t, 8:10]       # (acc, steer_rate)
                r_t = self._compute_reward(cache, t)    # normalized + clipped
                s_next = self._build_state(cache, t+1)
                done = (t == cache['collision_step']) or (t == n_frames - 2)
                self.transitions.append((s_t, a_t, r_t, s_next, done))

    def _build_state(self, cache, t):
        bev_all = cache.get('bev_pooled', None)
        bev_t = bev_all[t] if bev_all is not None else torch.zeros(256)  # 256-d
        ego = cache['ego_state'][t]  # 10-d
        cmd = F.one_hot(cache['command'][t], 3).float()  # 3-d
        return torch.cat([bev_t, ego, cmd], dim=0)  # 269-d
```

### 2.3 Reward（`posttrain/offline_rl_E/reward.py` ~80 行）

**关键**: terminal -100 → -20, running-normalize + clip +/-10。

```python
class RewardNormalizer:
    def __init__(self, clip_range=10.0, terminal_penalty=-20.0):
        self.clip_range = clip_range
        self.terminal_penalty = terminal_penalty
        self.mean = 0.0
        self.std = 1.0

    def compute_raw_reward(self, metrics, is_collision):
        nc, dac, ttc, c, _ = metrics
        delta_rc = ...  # from episode
        r_raw = 10*nc + 5*dac + 3*ttc + 2*c + 1*delta_rc
        if is_collision:
            r_raw += self.terminal_penalty  # -20 而非 -100
        return r_raw

    def fit(self, all_raw_rewards):
        """离线预计算全 buffer 统计量（一次性遍历），消除遍历顺序依赖。"""
        all_r = np.array(all_raw_rewards)
        self.mean = float(all_r.mean())
        self.std = float(all_r.std()) + 1e-6

    def normalize(self, r_raw):
        r_norm = (r_raw - self.mean) / self.std
        return max(min(r_norm, self.clip_range), -self.clip_range)
```

**Ablation（必做）**: w/o clip / clip only / norm + clip

### 2.4 IQL Trainer（`posttrain/offline_rl_E/iql_trainer.py` ~350 行）

参考 [tinkoff-ai/CORL](https://github.com/tinkoff-ai/CORL) 的 IQL 单文件版本。

```python
class IQLTrainer:
    def __init__(self, state_dim=269, action_dim=2,
                 tau=0.7, beta=3.0, gamma=0.98,
                 q_hidden=256, pi_hidden=256):
        # Q networks (双 Q)
        self.q1 = MLP(state_dim + action_dim, q_hidden, 1)
        self.q2 = MLP(state_dim + action_dim, q_hidden, 1)
        # Value network
        self.v = MLP(state_dim, q_hidden, 1)
        # Policy (Gaussian)
        self.pi = GaussianPolicy(state_dim, pi_hidden, action_dim)

        self.tau = tau      # expectile
        self.beta = beta    # advantage temperature
        self.gamma = gamma

    def train_step(self, batch):
        s, a, r, s_next, done = batch

        # Value update (expectile regression)
        with torch.no_grad():
            q_val = torch.min(self.q1(s, a), self.q2(s, a))
        v_pred = self.v(s)
        advantage = q_val - v_pred
        weight = torch.where(advantage > 0, self.tau, 1 - self.tau)
        v_loss = (weight * (advantage ** 2)).mean()

        # Q update
        with torch.no_grad():
            v_next = self.v(s_next)
            target_q = r + self.gamma * (1 - done) * v_next
        q1_loss = F.mse_loss(self.q1(s, a), target_q)
        q2_loss = F.mse_loss(self.q2(s, a), target_q)

        # Policy update (AWR-style)
        with torch.no_grad():
            advantage = torch.min(self.q1(s, a), self.q2(s, a)) - self.v(s)
            exp_adv = torch.exp(self.beta * advantage).clamp(max=100)
        log_prob = self.pi.log_prob(s, a)
        pi_loss = -(exp_adv * log_prob).mean()

        return v_loss, q1_loss, q2_loss, pi_loss
```

**训练配置**:
- lr: 3e-4
- Batch size: 256
- Steps: 分 3 档早停检查点 **80k / 120k / 160k**，按 val 闭环结果（collision rate + PDMS）选最优，不盲跑到 200k
- 硬件: 2-4 × A40 × 2-3 天

### 2.5 Inference Hook（`posttrain/offline_rl_E/inference_hook.py` ~100 行）

**两种融合方式**（ablation 选一）:

```python
class ELiteInferenceHook:
    def __init__(self, pi_ckpt, mode='residual', residual_clip=0.2,
                 min_abs_clip_acc=0.05, min_abs_clip_steer=0.02):
        self.pi = GaussianPolicy.load(pi_ckpt)
        self.mode = mode
        self.clip = residual_clip
        self.min_abs_clip = torch.tensor([min_abs_clip_acc, min_abs_clip_steer])

    def __call__(self, base_ctrl, state):
        """
        base_ctrl: (acc, steer_rate) from traj2control(tau0)
        state: 269-d
        """
        if self.mode == 'replace':
            return self.pi.act(state)
        elif self.mode == 'residual':
            delta = self.pi.act(state) - base_ctrl
            clip_bound = torch.max(self.clip * base_ctrl.abs(), self.min_abs_clip)
            delta = delta.clamp(-clip_bound, clip_bound)
            return base_ctrl + delta
```

**`min_abs_clip` 设计理由**：`residual_clip = 0.2` 按 `base_ctrl.abs()` 比例裁剪。当 `base_ctrl` 接近 0（低速直行、弱转向）时，residual 也被压到几乎无修正能力。`min_abs_clip` 保证 acc 至少允许 ±0.05、steer_rate 至少允许 ±0.02 的绝对修正量，使 E-lite 在静止/慢行场景仍有纠偏能力。

---

## 3. Upgrade 路径: C-lite（缩小版 Hydra 多教师蒸馏）

**仅当 U1-U5 全部满足时执行。**

**算力现实性说明**：按当前示例吞吐 `state_per_sec_K32 = 0.065`，线性外推 `state_per_sec_K256 = 0.065 / 8 = 0.008125`，则 `T_clite = 30000 / 0.008125 / 86400 ≈ 42.7 天`，远超 U5 的 2.5 天门槛。这意味着在当前 8×A40 预算下，C-lite 几乎必然被 U5 砍掉。**Roadmap 上应默认将 E-lite 视为唯一现实的 Phase 4 路线，C-lite 仅保留为 benchmark 异常优秀时才触发的 bonus 路径，不作为论文完整性的前提。**

### 3.1 Anchor Vocab（`posttrain/hydra_lite/anchor_builder.py` ~100 行）

```python
def build_anchors(cache_dir, split='train', K=256):
    all_trajs = []  # 收集 train split 的 planned_traj_lidar_6x2
    for episode in train_episodes:
        cache = torch.load(episode_path)
        if cache['planned_traj_lidar_6x2'] is not None:
            all_trajs.append(cache['planned_traj_lidar_6x2'])

    all_trajs = torch.cat(all_trajs).reshape(-1, 12)  # (N, 12)
    kmeans = KMeans(n_clusters=K, random_state=42)
    kmeans.fit(all_trajs.numpy())

    anchors = torch.tensor(kmeans.cluster_centers_).reshape(K, 6, 2)
    # 去重: 余弦相似度 > 0.98 合并
    anchors = deduplicate(anchors, threshold=0.98)
    torch.save(anchors, 'results/phase4_clite/anchors_256.pt')
    return anchors
```

**U4 验证**: val in-cluster MSE < 0.3m。

### 3.2 高风险帧打分（`posttrain/hydra_lite/scorer.py` ~300 行）

- 筛选高风险帧: pdms < 0.5 or collision within 4 steps
- 子集 ~30k states × K=256 anchors = **768 万次评估**
- 打分用 `sim/utils/score_calculator.py:step_score` 2s 前瞻

### 3.3 Multi-head（`posttrain/hydra_lite/hydra_planning_head.py` ~400 行）

在 UniAD planning head 末端加 5 个并行 MLP:

```python
class HydraPlanningHeadLite(nn.Module):
    def __init__(self, planning_head, K=256, feat_dim=256):
        super().__init__()
        self.base_head = planning_head  # 冻结
        self.nc_head = nn.Linear(feat_dim, K)
        self.dac_head = nn.Linear(feat_dim, K)
        self.ttc_head = nn.Linear(feat_dim, K)
        self.c_head = nn.Linear(feat_dim, K)
        self.ep_head = nn.Linear(feat_dim, K)

    def forward(self, feat):
        scores = {
            'nc': torch.sigmoid(self.nc_head(feat)),
            'dac': torch.sigmoid(self.dac_head(feat)),
            'ttc': torch.sigmoid(self.ttc_head(feat)),
            'c': torch.sigmoid(self.c_head(feat)),
            'ep': torch.sigmoid(self.ep_head(feat)),
        }
        return scores

    def select_anchor(self, scores, anchors):
        pdms = scores['nc'] * scores['dac'] * (5*scores['ttc'] + 2*scores['c']) / 7
        return anchors[pdms.argmax()]
```

### 3.4 算力

- **U5 前置**: T_clite <= 2.5 wall-clock days on 8×A40
- Anchor 打分: 2-3 天
- 训练: 2 天
- **总计**: ~4-5 天

---

## 4. 评测 E7

| 情况 | E7 配置 | 论文写法 |
|------|---------|---------|
| default (E-lite) | A + E-lite | "rerank vs offline-RL" 对照 |
| upgrade (C-lite) | A + C-lite | "rerank vs argmax-classification" 对照 |
| cut | E7 不存在 | 主表到 E6，future work 说明 |

---

## 5. 算力预算

| 路径 | 硬件 | 时间 |
|------|------|------|
| Gate 判定 | CPU | 5 分钟 |
| E-lite (default) | 2-4 × A40 | 2-3 天 |
| C-lite (upgrade) | 8 × A40 | 4 天 |
| Cut | 0 | 0（预算转 Phase 5） |

---

## 6. Phase 4 产出物

| 产出 | 路径 |
|------|------|
| Gate 决策 | `results/phase4_decision.json` |
| E-lite checkpoint (if default) | `results/phase4_elite/iql.pth` |
| C-lite checkpoint (if upgrade) | `results/phase4_clite/hydra_lite.pth` |
| C-lite anchors (if upgrade) | `results/phase4_clite/anchors_256.pt` |
| E7 val 评测 | `results/phase4_{elite\|clite}/eval_val.csv` |
