---
name: "PostTrain Phase 0: 数据审计 + Cache + Split"
overview: "强制前置阶段。在 Phase 0 完成并通过 sanity 前，禁止启动任何 trainer。包含 4 个子阶段：Phase 0-Pre（运行时采集）、Phase 0-A（全量审计）、Phase 0-B（Cache 重设计）、Phase 0-C（Scene-based Split）。工期约 1 周。"
todos:
  - id: p0-setup-project
    content: "创建 HUGSIM_PostTrain 项目文件夹、符号链接、pyproject.toml、setup_env.sh"
    status: pending
  - id: p0-pre-hook
    content: "Phase 0-Pre Step 1: 修改 closed_loop.py 添加 runtime dump hook，在 plan_pipe 读出点把 plan_traj 原始 (6,2) pickle 到 _raw_plan_dump/"
    status: pending
  - id: p0-pre-run120
    content: "Phase 0-Pre Step 2: 运行 120 回合采集（20 scene × 3 adv_level × 2 ad_model），生成 raw_62 vs disk_53 对比数据"
    status: pending
  - id: p0-pre-analysis
    content: "Phase 0-Pre Step 3: 离线分析 L2 误差分布，输出 raw_plan_dump_report.json + label_recovery_policy.json，删除未选中的代码分支"
    status: pending
  - id: p0-a-audit-script
    content: "Phase 0-A Step 1: 实现 audit.py 全量审计脚本（~280行），9 项检查清单"
    status: pending
  - id: p0-a-run-audit
    content: "Phase 0-A Step 2: 运行审计，确保 audit_failed.json 清零，生成 adv_level_vocab.json"
    status: pending
  - id: p0-b-cache
    content: "Phase 0-B: 实现 cache 构建脚本，生成 meta_index.parquet + frames/{ad}/{scenario}.pt + teacher_flag_vocab.json"
    status: pending
  - id: p0-c-split
    content: "Phase 0-C: 实现 scene-based split，输出 split_manifest.json，验证不变量"
    status: pending
  - id: p0-infra-runner
    content: "基建: 重构 closed_loop.py → HugsimCloseloopRunner 类（reset/step/close），暴露 reward_components + shield 日志"
    status: pending
  - id: p0-sanity-check
    content: "Phase 0 整体 Sanity Check: 验证所有输出文件可读、trainer 前置条件满足"
    status: pending
isProject: false
---

# PostTrain Phase 0: 数据审计 + Cache 重设计 + Split

**硬约束：在 Phase 0 完成并通过 sanity 前，禁止启动任何 trainer。**

## 0. 项目文件夹初始化

### 0.1 创建目录结构

```bash
mkdir -p /home/huakanghui/code/HUGSIM_PostTrain/{links,modified_src/{adversarial,ad_hooks},configs,scripts/{phase0_pre,phase0_a,phase0_bc,phase1,phase2,phase3,phase4,eval},posttrain/{data,baseline_G,replay_sft_A,mpa_lite,hydra_lite,offline_rl_E,eval},audit,cache,teacher_pool,results}
```

### 0.2 创建符号链接（`scripts/setup_links.sh`）

```bash
HUGSIM_ROOT=/home/huakanghui/code/HUGSIM
POSTTRAIN_ROOT=/home/huakanghui/code/HUGSIM_PostTrain

ln -sfn "$HUGSIM_ROOT/sim" "$POSTTRAIN_ROOT/links/sim"
ln -sfn "$HUGSIM_ROOT/gaussian_renderer" "$POSTTRAIN_ROOT/links/gaussian_renderer"
ln -sfn "$HUGSIM_ROOT/scene" "$POSTTRAIN_ROOT/links/scene"
ln -sfn "$HUGSIM_ROOT/utils" "$POSTTRAIN_ROOT/links/utils"
ln -sfn "$HUGSIM_ROOT/eval_render" "$POSTTRAIN_ROOT/links/eval_render"
ln -sfn "$HUGSIM_ROOT/configs/sim" "$POSTTRAIN_ROOT/links/configs_sim"
ln -sfn "$HUGSIM_ROOT/outputs" "$POSTTRAIN_ROOT/links/outputs"
ln -sfn "$HUGSIM_ROOT/data" "$POSTTRAIN_ROOT/links/data"
ln -sfn "$HUGSIM_ROOT/hugsim_deps" "$POSTTRAIN_ROOT/links/hugsim_deps"
ln -sfn "$HUGSIM_ROOT/submodules" "$POSTTRAIN_ROOT/links/submodules"
ln -sfn "$HUGSIM_ROOT/ad_clients" "$POSTTRAIN_ROOT/links/ad_clients"
```

### 0.3 环境设置（`setup_env.sh`）

- 激活 HUGSIM 的 pixi 环境
- 把 HUGSIM 根目录加入 `PYTHONPATH`（使 `import sim`, `import scene`, `import gaussian_renderer` 可用）
- pip install 新增依赖：`wandb`, `faiss-cpu`, `pyarrow`, `decord`

### 0.4 复制需修改的文件

从 HUGSIM 复制到 `modified_src/`：

| 源文件 | 目标 | 修改内容 |
|--------|------|---------|
| `HUGSIM/closed_loop.py` | `modified_src/closed_loop_runner.py` | 重构为 HugsimCloseloopRunner 类 |
| `HUGSIM/workdir/adversarial_impl/plan_adversarial.py` | `modified_src/adversarial/plan_adversarial.py` | 添加 shield action log 写磁盘 |
| `HUGSIM/workdir/adversarial_impl/safety_shield.py` | `modified_src/adversarial/safety_shield.py` | 暴露 shield 修正轨迹 |
| `HUGSIM/workdir/adversarial_impl/hard_constraint_guard.py` | `modified_src/adversarial/hard_constraint_guard.py` | 暴露 guard 日志 |
| `HUGSIM/ad_clients/UniAD_SIM/tools/closeloop/e2e.py` | `modified_src/ad_hooks/uniad_e2e_hooked.py` | Phase 3 时插入 MPA-lite hook |

**验证条件**: 所有符号链接可用，`python -c "import sim; import scene; import gaussian_renderer"` 通过。

---

## 1. Phase 0-Pre: 运行时采集（解决坐标系审计硬伤）

**目的**: 判定磁盘上 `(5,3) global` 轨迹能否可靠回退到 `(6,2) ego/LiDAR` 系。

### 1.1 实现 `scripts/phase0_pre/runtime_dump.py`（~180 行）

**功能**: 在 HUGSIM 上做小规模运行时采集。

**实现要点**:

1. **场景采样**: 从 153 个 scene 中随机抽 20 个（seed=42）
2. **回合构造**: 20 scene × 3 adv_level={attack, standard, mild} × 2 ad_model={uniad, vad} = **120 回合**
   - 排除 idm（对 label recovery 价值不大）
   - 排除 ltf（减少采集量，uniad+vad 足够代表性）
3. **Hook 机制**: 修改 `closed_loop.py` 的 plan_pipe 读出点（line ~61），在 `plan_traj = pickle.loads(pipe.read())` 之后：
   ```python
   if raw_dump_enabled:
       raw_dump_path = f"{output}/_raw_plan_dump/{frame_idx:04d}.pkl"
       pickle.dump(plan_traj, open(raw_dump_path, 'wb'))  # (6,2) ego/LiDAR
   ```
4. **同时保留**: 常规落盘的 `data.pkl`（含 `(5,3) global` 轨迹）

**关键代码引用**:
- `closed_loop.py` line 61-76: plan_traj 读取与 traj2control 调用
- `sim/utils/sim_utils.py` line 53-124: `traj_transform_to_global` 实现

### 1.2 运行 120 回合采集

```bash
python scripts/phase0_pre/runtime_dump.py \
    --hugsim_root /home/huakanghui/code/HUGSIM \
    --n_scenes 20 \
    --adv_levels attack,standard,mild \
    --ad_models uniad,vad \
    --seed 42 \
    --output_dir audit/raw_plan_dump/
```

**硬件**: 1 GPU（推理），预计 ~4-6 小时（120 回合 × ~3min/回合）

### 1.3 实现离线分析脚本 `scripts/phase0_pre/analyze_label_recovery.py`（~120 行）

**功能**: 对 120 回合做真值 pair 分析。

```python
for each episode:
    for each frame:
        raw_62 = pickle.load(f"_raw_plan_dump/{frame}.pkl")       # (6,2) 真值
        disk_53 = data_pkl.frames[frame].planned_traj.traj        # (5,3) global
        ego_box = infos_pkl[frame].ego_box                        # 用于逆变换
        recovered_62 = inverse_transform(disk_53, ego_box)         # (5,3) → (6,2)
        # 注意: 5→6 需要插值补 1 个点
        l2_error = np.linalg.norm(raw_62[:5] - recovered_62, axis=-1)  # per-point L2
```

**统计输出**:
- 全局 p50 / p90 / p95 / p99 误差
- **分时间步 p95 误差（第 1 / 3 / 5 步各自 p95）** — 5→6 插值误差在后几步放大，不可只看全局
- 全局 p99 误差
- 分场景误差
- 分 adv_level 误差

**判定逻辑**（三件套：全局 p95 + step-5 p95 + 全局 p99）:
```python
global_p95 = np.percentile(all_l2_errors, 95)
global_p99 = np.percentile(all_l2_errors, 99)
step5_p95 = np.percentile(step5_l2_errors, 95)

if global_p95 < 0.10 and step5_p95 < 0.15 and global_p99 < 0.20:
    mode = "disk_recover"
elif global_p95 < 0.20 and step5_p95 < 0.30 and global_p99 < 0.40:
    mode = "down_weight"  # loss weight × 0.7
else:
    mode = "teacher_rerun_only"
```

**输出文件**:
- `audit/raw_plan_dump_report.json` — 误差分布详情（含分时间步统计）
- `audit/label_recovery_per_step.png` — **必做可视化**：第 1 / 3 / 5 步的 L2 误差分布箱线图（不只给 aggregate JSON），以便后续 reviewer 质疑"插值误差是不是后几步才爆炸"时有图直接回应
- `audit/label_recovery_policy.json` — `{"mode": "disk_recover|down_weight|teacher_rerun_only", "p95_error": float, "step5_p95_error": float, "p99_error": float, "timestamp": str}`

### 1.4 分支清理

判定后**立即删除**未选中的代码路径。例如若 mode=`teacher_rerun_only`：
- 删除 `posttrain/data/` 中的 `disk_recover` 分支实现
- 删除 `down_weight` 分支实现
- 只保留 teacher rerun 路径

---

## 2. Phase 0-A: 全量数据审计

### 2.1 实现 `scripts/phase0_a/audit.py`（~280 行）

**9 项检查清单**（全量扫 7030 回合）:

| # | 检查项 | 通过条件 | 失败处理 |
|---|--------|---------|---------|
| 1 | 文件完整性 | data.pkl + infos.pkl + eval.json + video.mp4 + scene.ply + ground.ply 存在且非空 | 记入 audit_failed.json |
| 2 | 帧数一致性 | len(data.frames) == len(infos) == len(eval.details) == episode_meta.total_sim_steps | 记入 audit_failed.json |
| 3 | planned_traj shape | n_steps in {5,6}, dim in {2,3} | 记入 audit_failed.json + histogram |
| 4 | 坐标系可逆性 | 复核 Phase 0-Pre 的 label_recovery_policy.json | 仅报告 |
| 5 | eval.details 完整度 | nc/dac/ttc/c/pdms 非空比例 >= 99% | 标记但不阻断 |
| 6 | cam_params 合法性 | 6 相机 intrinsic/l2c/v2c 为 4x4 或 3x3 且非奇异 | 记入 audit_failed.json |
| 7 | 帧率一致性 | dt 约 0.25s, 抖动 < 5% | 标记异常 |
| 8 | adv_level 词表统计 | 自动统计频次, whitelist = 频次 >= 10 | 生成 adv_level_vocab.json |
| 9 | adv_level × risk_bucket 交叉表 | 统计组合回合数与碰撞率 | 标记稀疏组合 |

**adv_level 词表生成逻辑**:
```python
from collections import Counter
adv_counter = Counter()
for episode_dir in all_episodes:
    adv_level = extract_adv_level(episode_dir.name)  # 从目录名提取
    adv_counter[adv_level] += 1

whitelist = [k for k, v in adv_counter.items() if v >= 10]
blacklist = [k for k, v in adv_counter.items() if v < 10]
# 预期: whitelist = ["idm", "attack", "standard", "mild"]
# blacklist = ["aggressive", "none", "agg", "uniad", "test", "vad", "singlecarback", ...]
```

**risk_bucket 计算（v1 简化版 4 桶）**:
```python
def compute_risk_bucket(infos_frame):
    ego_pos = infos_frame['ego_pos'][:2]
    npc_count = sum(1 for obj in infos_frame['obj_boxes']
                    if np.linalg.norm(obj[:2] - ego_pos) < 5.0)
    npc_density = "0-1" if npc_count <= 1 else "2+"
    ttc = infos_frame.get('ttc', float('inf'))
    ttc_bucket = "<1.5s" if ttc < 1.5 else ">=1.5s"
    return f"{npc_density}_{ttc_bucket}"
```

### 2.2 运行审计

```bash
python scripts/phase0_a/audit.py \
    --simulation_root links/outputs/simulation/ \
    --ad_models uniad,vad,ltf \
    --output_dir audit/
```

**硬件**: CPU，预计 ~2-4 小时（主要是 7030 次 pickle 加载）

### 2.3 输出文件清单

| 文件 | 内容 |
|------|------|
| `audit/meta_index.csv` | 一行一回合: scene_id, ad_model, adv_level, n_frames, termination_reason, pdms, rc, has_collision, pass_audit |
| `audit/frame_alignment_report.json` | 帧数一致性统计 |
| `audit/audit_failed.json` | 失败回合明细（**必须清零才能继续**） |
| `audit/planned_traj_shape_histogram.png` | shape 分布可视化 |
| `audit/adv_level_vocab.json` | `{"whitelist": ["idm","attack","standard","mild"], "blacklist": [...], "counts": {...}}` |
| `audit/risk_bucket_cross_table.json` | adv_level × risk_bucket 交叉统计 |

**Go 条件**: `audit_failed.json` 中记录数 = 0（或全部标记为已知可忽略）。

---

## 3. Phase 0-B: Cache 重设计

### 3.1 实现 `scripts/phase0_bc/build_cache.py`（~350 行）

**核心原则**: 永远不缓存原图。

**每回合生成 `cache/frames/{ad}/{scenario}.pt`**:

```python
cache_entry = {
    'can_bus': Tensor[T, 18],           # 从 infos.pkl 构造
    'lidar2img': Tensor[T, 6, 4, 4],    # intrinsic @ v2c
    'intrinsics': Tensor[T, 6, 4, 4],
    'l2g_r_mat': Tensor[T, 3, 3],       # lidar to global rotation
    'l2g_t': Tensor[T, 3],              # lidar to global translation
    'command': Tensor[T],                # int: left/right/straight
    'ego_state': Tensor[T, 10],          # pos(3)+rot(3)+velo+steer+accel+steer_rate
    'planned_traj_global_5x3': Tensor[T, 5, 3],   # 磁盘原始
    'planned_traj_lidar_6x2': Tensor[T, 6, 2] | None,  # 仅 disk_recover 模式
    'per_step_metrics': Tensor[T, 5],    # nc, dac, ttc, c, pdms
    'collision_step': int,
    'termination_reason': str,
    'ego_shield_corrected_flag': Tensor[T],  # bool, 初始全 False；Phase 2 EgoSafetyShield replay 后更新
    'ego_shield_corrected_traj_6x2': Tensor[T, 6, 2] | None,  # 初始 None；Phase 2 EgoSafetyShield replay 后填充
    'video_path': str,                   # 相对路径
    'episode_hdscore': float,
    'teacher_quality_flag': LongTensor[T],  # 初始全为 NONE_ID
    'risk_bucket': LongTensor[T],          # 4 桶编码 (0-3)，由 compute_risk_bucket() 在 cache 构建时计算
    'bev_pooled': Tensor[T, 256] | None,   # 可选；仅执行 BEV 预提时填充，否则 None
}
```

**`risk_bucket` 计算**：在 cache 构建时调用 `compute_risk_bucket()`（见 Phase 0-A §2.1 第 9 项），结果直接存入 cache，供 Phase 3 memory bank 使用。

**`bev_pooled` 依赖说明**：`bev_pooled` 是 Phase 3 memory bank 构建的硬依赖（264-d key 中 256 维来自 BEV pooled feature）。Phase 0 构建 cache 时可选择不预提（设为 None），但 **Phase 3 启动前必须补跑一次 BEV 特征提取脚本**，将 `bev_pooled` 填充到 cache 中。若 Phase 3 memory bank `build()` 检测到 `bev_pooled is None`，应跳过该样本并记录警告。

**can_bus 构造**（参考 `ad_clients/UniAD_SIM/tools/closeloop/dataparser.py`）:
```python
can_bus = np.zeros(18)
can_bus[:3] = info['ego_pos']     # x, y, z
can_bus[3:7] = euler_to_quat(info['ego_rot'])  # quaternion
can_bus[7] = info['ego_velo']
can_bus[8] = info['ego_steer']
can_bus[9] = info['accelerate']
can_bus[10] = info['steer_rate']
# ... remaining fields
```

**同时生成**:
- `cache/meta_index.parquet` — 从 audit/meta_index.csv 转换，增加 split 字段
- `cache/teacher_flag_vocab.json`:
  ```json
  {"adversarial_survival":0, "cross_model_best":1, "ego_shield_corrected":2,
   "pre_collision_best":3, "disk_recover_success":4, "adaptive_cross_model":5, "none":6}
  ```

### 3.2 label_recovery_policy 联动

```python
policy = json.load(open('audit/label_recovery_policy.json'))
if policy['mode'] == 'disk_recover':
    # 填充 planned_traj_lidar_6x2 via inverse_transform
    cache_entry['planned_traj_lidar_6x2'] = inverse_transform(global_53, ego_box)
elif policy['mode'] == 'down_weight':
    cache_entry['planned_traj_lidar_6x2'] = inverse_transform(global_53, ego_box)
    cache_entry['label_weight'] = 0.7
else:  # teacher_rerun_only
    cache_entry['planned_traj_lidar_6x2'] = None  # Phase 2 replay 后填充
```

### 3.3 运行

```bash
python scripts/phase0_bc/build_cache.py \
    --simulation_root links/outputs/simulation/ \
    --audit_dir audit/ \
    --output_dir cache/ \
    --label_policy audit/label_recovery_policy.json
```

**硬件**: CPU，预计 ~3-5 小时
**体量**: 元数据 ~3.5 GB

---

## 4. Phase 0-C: Scene-based Split

### 4.1 实现 `scripts/phase0_bc/build_split.py`（~80 行）

```python
import json, random
meta_index = pd.read_parquet('cache/meta_index.parquet')
all_scenes = sorted(meta_index['scene_id'].unique())  # 153 个

random.seed(42)
random.shuffle(all_scenes)
n = len(all_scenes)
train_scenes = all_scenes[:int(0.6 * n)]       # 92
val_scenes   = all_scenes[int(0.6*n):int(0.8*n)]  # 31
test_scenes  = all_scenes[int(0.8*n):]           # 30

split_map = {}
for s in train_scenes: split_map[s] = 'train'
for s in val_scenes:   split_map[s] = 'val'
for s in test_scenes:  split_map[s] = 'test'

# 写入 manifest
manifest = {
    'train_scenes': train_scenes,
    'val_scenes': val_scenes,
    'test_scenes': test_scenes,
    'split_map': split_map,
    'seed': 42,
    'n_train': len(train_scenes),
    'n_val': len(val_scenes),
    'n_test': len(test_scenes),
}
json.dump(manifest, open('cache/split_manifest.json', 'w'), indent=2)
```

### 4.2 不变量验证

```python
# 对每个 scene_id, 检查其下所有回合的 split 是否一致
for scene_id in all_scenes:
    episodes = meta_index[meta_index['scene_id'] == scene_id]
    splits = episodes['split'].unique()
    assert len(splits) == 1, f"Scene {scene_id} spans splits: {splits}"
```

### 4.3 统计输出

| 指标 | 值 |
|------|---|
| train scenes | 92 |
| val scenes | 31 |
| test scenes | 30 |
| val 回合数 | 31 × 4 adv × 3 ad = 372（从 vocab + manifest 自动统计） |
| test 回合数 | 30 × 4 adv × 3 ad = 360（自动统计） |

---

## 5. 基建: HugsimCloseloopRunner 重构

### 5.1 `modified_src/closed_loop_runner.py`（~200 行改动）

从 `HUGSIM/closed_loop.py` 重构为类接口：

```python
class HugsimCloseloopRunner:
    def __init__(self, cfg, output_dir, ad_path=None, cuda_id=0):
        """初始化 env + 可选 AD client."""
        self.env = gymnasium.make('hugsim_env/HUGSim-v0', cfg=cfg, output=output_dir)
        self.ad_process = launch(ad_path, cuda_id, output_dir) if ad_path else None
        self.ego_controller_mode = getattr(cfg, 'ego_controller', 'ad')  # 'ad' | 'idm'

    def reset(self, scenario_cfg=None):
        """重置环境到新场景。"""
        if scenario_cfg is not None:
            self.ego_controller_mode = getattr(scenario_cfg, 'ego_controller', 'ad')
        obs, info = self.env.reset()
        return obs, info

    def step(self, plan_traj=None):
        """执行一步; 返回 (obs, reward_components, terminated, truncated, info)."""
        if plan_traj is not None:
            acc, steer_rate = traj2control(plan_traj, self.info)
        elif self.ego_controller_mode == 'idm':
            acc, steer_rate = self.env.get_idm_action(self.info)
        else:
            plan_traj = self._read_plan_from_ad()
            acc, steer_rate = traj2control(plan_traj, self.info)

        action = {'acc': acc, 'steer_rate': steer_rate}
        obs, reward, terminated, truncated, info = self.env.step(action)

        reward_components = self._compute_reward_components(info)

        # shield 日志 + 修正轨迹捕获
        shield_correction = info.get('shield_correction', None)
        if hasattr(self, '_shield_log'):
            self._shield_log.append(shield_correction)
        if shield_correction is not None and plan_traj is not None:
            info['ego_shield_corrected_traj_6x2'] = shield_correction['corrected_traj']
            info['ego_shield_corrected_flag'] = True
        else:
            info['ego_shield_corrected_flag'] = False

        return obs, reward_components, terminated, truncated, info

    def close(self):
        """清理资源。"""
        self.env.close()
        if self.ad_process:
            self.ad_process.terminate()
```

### 5.2 sim/hugsim_env 改动（通过 monkey-patch 或子类）

在 `HUGSimEnv.step()` 的 info 中增加:
```python
info['reward_components'] = {
    'nc': no_collision_score,
    'dac': drivable_area_score,
    'ttc': ttc_score,
    'c': comfort_score,
    'delta_rc': rc_delta,
}
```

---

## 6. Phase 0 整体 Sanity Check

### 完成条件（全部满足才能进入 Phase 1）

| 条件 | 验证方式 |
|------|---------|
| `audit/audit_failed.json` 记录数 = 0 | `jq length audit/audit_failed.json` |
| `audit/adv_level_vocab.json` whitelist = {idm, attack, standard, mild} | 人工确认 |
| `audit/label_recovery_policy.json` mode 已判定 | 文件存在且 mode 非空 |
| `cache/split_manifest.json` 不变量通过 | build_split.py 内置验证 |
| `cache/frames/` 下有 ~7030 个 .pt 文件 | `find cache/frames -name "*.pt" \| wc -l` |
| `cache/meta_index.parquet` 可读 | `python -c "import pandas; print(pandas.read_parquet('cache/meta_index.parquet').shape)"` |
| HugsimCloseloopRunner 可用 | `python -c "from modified_src.closed_loop_runner import HugsimCloseloopRunner"` |

---

## 7. 算力预算

| 子阶段 | 硬件 | 预计时间 |
|--------|------|---------|
| Phase 0-Pre 采集 | 1 GPU (推理) | 4-6 小时 |
| Phase 0-Pre 分析 | CPU | 30 分钟 |
| Phase 0-A 审计 | CPU | 2-4 小时 |
| Phase 0-B Cache | CPU | 3-5 小时 |
| Phase 0-C Split | CPU | 5 分钟 |
| 基建重构 | 无 GPU | 1 天（开发） |
| **总计** | — | **2-3 天** |

---

## 8. 依赖于 HUGSIM 项目的文件清单

| HUGSIM 文件 | 用途 | 引用方式 |
|-------------|------|---------|
| `closed_loop.py` | 重构基础 | 复制 → modified_src/ |
| `sim/utils/sim_utils.py` | traj2control, traj_transform_to_global | symlink import |
| `sim/utils/score_calculator.py` | 指标计算 | symlink import |
| `sim/hugsim_env/envs/hug_sim.py` | Gym 环境 | symlink import |
| `sim/utils/launch_ad.py` | AD 客户端启动 | symlink import |
| `sim/utils/agent_controller.py` | IDM 等控制器 | symlink import |
| `outputs/simulation/{uniad,vad,ltf}/` | 7030 回合数据 | symlink 只读 |
| `configs/sim/*.yaml` | 仿真配置 | symlink 只读 |
| `workdir/adversarial_impl/plan_adversarial.py` | shield 日志 | 复制 → modified_src/ |
