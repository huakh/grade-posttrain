# HUGSIM PostTrain — 项目硬性信息备忘

## 1. 关键路径

| 用途 | 绝对路径 |
|---|---|
| PostTrain 项目根 | `/home/huakanghui/code/HUGSIM_PostTrain` |
| HUGSIM 原项目根 | `/home/huakanghui/code/HUGSIM` |
| Python 解释器（Pixi 环境） | `/home/huakanghui/code/HUGSIM/.pixi/envs/default/bin/python` |
| 3DGS 场景 assets | `/home/huakanghui/code/HUGSIM/assets/scenes/nuscenes/scene-XXXX/` |
| UniAD client 启动脚本 | `/home/huakanghui/code/HUGSIM/ad_clients/UniAD_SIM/tools/e2e.sh` |
| VAD client 启动脚本 | `/home/huakanghui/code/HUGSIM/ad_clients/VAD_SIM/tools/e2e.sh` |
| LTF client 启动脚本 | `/home/huakanghui/code/HUGSIM/ad_clients/NAVSIM/ltf_e2e.sh` |
| 场景 YAML 配置目录 | `/home/huakanghui/code/HUGSIM/workdir/configs/baseline/{scene_id}/` |
| 仿真输出数据（只读 symlink） | `links/outputs/simulation/{uniad,vad,ltf}/` |
| nuScenes HD Map | `/home/huakanghui/code/HUGSIM/assets/nuscenes` |
| 本地 base 配置 | `links/configs_sim/nuscenes_base_local.yaml` |

## 2. 环境激活（三行标准流程）

```bash
cd /home/huakanghui/code/HUGSIM_PostTrain
export PATH="/home/huakanghui/code/HUGSIM/.pixi/envs/default/bin:$PATH"
export PYTHONPATH="/home/huakanghui/code/HUGSIM_PostTrain/links:/home/huakanghui/code/HUGSIM_PostTrain:${PYTHONPATH:-}"
```

或者一步到位：`source setup_env.sh`（已修复：优先用 pixi env bin 目录加 PATH，避免 `pixi shell-hook` 命令未找到）

额外 pip 依赖（安装在 HUGSIM 的 pixi 环境里，不影响 HUGSIM 功能）：
```bash
pip install wandb faiss-cpu pyarrow decord
```

## 3. links/ 目录结构

`links/` 目录包含 **2 个 symlink**（只读大数据）和 **10 个独立拷贝**（可修改的代码）：

| 类型 | 目录名 |
|---|---|
| **symlink** → HUGSIM | `outputs`, `assets` |
| **独立拷贝** | `sim`, `gaussian_renderer`, `scene`, `utils`, `eval_render`, `configs_sim`, `data`, `hugsim_deps`, `submodules`, `ad_clients` |

> **经验教训**：`setup_links.sh` 只应创建 `outputs` 和 `assets` 两个 symlink。绝对不要对独立拷贝目录执行 `ln -sfn`，否则会在目录内部创建嵌套 symlink（例如 `links/sim/sim -> HUGSIM/sim`）。已在 `setup_env.sh` 中修复：条件检查改为 `[ ! -L links/outputs ] || [ ! -L links/assets ]`。

## 4. 数据格式（已验证的硬性事实）

### data.pkl 结构
```
data.pkl → pickle.load → List[Dict]
  data[0] = {
      "type": "closeloop",
      "frames": [
          {
              "time_stamp": float,
              "is_key_frame": bool,
              "ego_box": [...],
              "obj_boxes": [...],
              "obj_names": [...],
              "planned_traj": {"traj": np.ndarray, "timestep": 0.5},
              "collision": bool,
              "rc": float,
          },
          ...
      ]
  }
```

帧数据在 `data[0]['frames']` 内，**不是** `data[i]` 直接就是帧。

### planned_traj 形状（磁盘已验证）

| AD 模型 | 磁盘 planned_traj.traj shape | 说明 |
|---|---|---|
| `uniad` | `(5, 3)` — 5 步 × 3D 全局坐标 | 经 `traj_transform_to_global` 转换后存盘 |
| `vad` | `(5, 3)` | 同上 |
| `ltf` | `(7, 3)` — 7 步 × 3D 全局坐标 | LTF 使用更长的规划域，**这是合法格式** |

AD 模型原生输出是 `(6, 2)` ego/LiDAR 帧（uniad/vad），存盘前经过坐标变换：
```python
imu_plan_traj = plan_traj[:, [1, 0]]   # swap x,y
imu_plan_traj[:, 1] *= -1
global_traj = traj_transform_to_global(imu_plan_traj, info['ego_box'])
# global_traj shape: (5, 3) 或 (7, 3)
```

### 审计 traj_shape 判定规则

```python
CANONICAL_SHAPES = {
    'uniad': {(5, 3)},
    'vad':   {(5, 3)},
    'ltf':   {(7, 3)},
}
TOLERATED_SHAPES = {(5, 3), (6, 2), (6, 3), (7, 3)}
```
- canonical → 通过
- tolerated → 仅 warning，不 hard fail
- 其它 → invalid，hard fail

## 5. HUGSIM 闭环调用链

```
closed_loop.py / run_adversarial.py
  ├── OmegaConf.merge(scenario, base, camera, kinematic)
  ├── OmegaConf.load(model_base/{scene_name}/cfg.yaml) → 加载 3DGS 模型配置
  ├── launch(ad_path, cuda_id, output) → subprocess.Popen 启动 AD client
  ├── gymnasium.make('hugsim_env/HUGSim-v0', cfg=cfg, output=output)
  └── while not done:
        ├── obs_pipe.write(pickle.dumps((obs, info)))
        ├── plan_traj = pickle.loads(plan_pipe.read())  ← 这是 raw (6,2)
        ├── traj2control(plan_traj, info) → acc, steer_rate
        └── env.step(action)
```

`HugsimCloseloopRunner`（`modified_src/closed_loop_runner.py`）是对上述流程的类封装，增加了 `raw_dump_enabled` 钩子。

## 6. SLURM 集群信息

- 分区：`gpujl`（GPU）, 默认分区（CPU）
- sbatch 脚本目录：`sbatch/`
- 日志目录：`logs/`
- 命名约定：`logs/p0_{task}_{job_id}.out/.err`

## 7. Phase 0 执行进度

| 步骤 | 状态 | 输出产物 |
|---|---|---|
| p0-setup-project | ✅ 完成 | 目录骨架、`setup_env.sh`、`configs/phase0.yaml` |
| p0-pre-hook | ✅ 完成 | `modified_src/closed_loop_runner.py` |
| p0-pre-run120 | ✅ 完成(Job 97494) | 120 episodes dump，3541 帧比对数据 |
| p0-pre-analysis | ✅ 完成 | `label_recovery_policy.json` → mode=`disk_recover`（符号 bug + ego_box 时序错配均已修复） |
| p0-a-audit | ✅ 完成 | 7016 episodes，`meta_index.csv` + `adv_level_vocab.json`，5 个已知边缘 case 标记为 ignored |
| p0-b-cache | ✅ 完成(Job 97636) | 6995 个 .pt 文件，`meta_index.parquet`，`teacher_flag_vocab.json` |
| p0-c-split | ✅ 完成 | 90/30/30 场景划分（seed=42），150 unique scenes |
| p0-sanity-check | ✅ 通过 (10/10) | 所有前置条件满足，可进入 Phase 1 |

### Phase 0 最终数据概况

| 指标 | 值 |
|---|---|
| 有效 episodes | 6995（7016 原始 - 5 audit 失败 - 16 blacklist adv_level） |
| Label recovery policy | `disk_recover`（p95=0.159, step_0~4 误差近零, step_5 为插值误差） |
| Train / Val / Test scenes | 90 / 30 / 30 |
| Train / Val / Test episodes | 4221 / 1371 / 1403 |
| AD 模型分布 | uniad / vad / ltf 各 ~2330 |
| adv_level 白名单 | attack(1788) / idm(2685) / mild(1260) / standard(1264) |

## 8. 已踩坑与经验

### 8.1 setup_links.sh 误创建嵌套 symlink
- **现象**：`setup_env.sh` 检查 `[ ! -L links/sim ]`，但 `sim` 是独立拷贝（普通目录），条件恒为 true → 反复执行 `setup_links.sh` → `ln -sfn` 在已有目录内部创建嵌套 symlink `links/sim/sim`
- **修复**：`setup_env.sh` 条件改为只检查 `links/outputs` 和 `links/assets`；`setup_links.sh` 改为只创建这两个 symlink
- **清理**：手动 `rm links/sim/sim` 等 10 个嵌套 symlink

### 8.2 audit.py traj_shape 误判 ltf
- **现象**：ltf 的 `(7, 3)` planned_traj 被 `n_steps not in (5, 6)` 判定为 bad → 2338 个 ltf episode 全部 fail
- **修复**：改为按 ad_model 的 canonical/tolerated/invalid 三级白名单

### 8.3 runtime_dump.py skeleton 假完成
- **现象**：`run_episode_with_dump()` 只打印 `[Requires GPU + AD client]` 就 return True → 日志显示 120/120 completed 但无任何产出
- **修复**：接入真实 HUGSIM 调用链（find scenario config → build cfg → HugsimCloseloopRunner）；增加 dump 文件验证；失败时 fail fast

### 8.4 torch 找不到
- **现象**：默认 `python3` 无 torch → `ModuleNotFoundError`
- **修复**：使用 HUGSIM pixi 环境的 Python：`/home/huakanghui/code/HUGSIM/.pixi/envs/default/bin/python`

### 8.5 pip install 对环境的影响
- `pip install faiss-cpu decord wandb pyarrow` 会写入 HUGSIM 的 pixi 环境
- 这些是独立工具库，与 HUGSIM 核心依赖（torch, mmcv, mmdet3d 等）无冲突
- 如需完全隔离，可创建独立 conda env，但目前共用是安全的

### 8.6 scenario config 覆盖范围
- `workdir/configs/baseline/` 内场景配置覆盖 `attack`/`idm`/`mild` 三种 adv_level
- `standard` 的配置几乎不存在（仅 scene-0167 有一个），但磁盘上有 1264 个 standard episode
- runtime_dump 对找不到精确 adv_level 配置的场景，fallback 到同 scene 的任意可用配置（目的是抓 AD 原生轨迹，NPC 行为差异不影响）

### 8.7 NUMEXPR_MAX_THREADS 警告
- sbatch 运行时 stderr 会出现 `nthreads cannot be larger than environment variable "NUMEXPR_MAX_THREADS"(64)` — 无害警告，不影响结果

### 8.8 setup_env.sh 中 pixi shell-hook 找不到
- **现象**: `setup_env.sh` 执行 `eval "$(cd "$HUGSIM_ROOT" && pixi shell-hook)"` 失败，pixi 不在 PATH 中（exit code 127）
- **修复**: 改为优先检测 pixi env 的 bin 目录是否存在，直接 `export PATH="${PIXI_ENV}/bin:${PATH}"`，仅在 bin 目录不存在时 fallback 到 `pixi shell-hook`

### 8.9 Phase 2 sbatch 脚本使用废弃参数
- **现象**: `phase2_replay_pilot.sh` 和 `phase2_replay_full.sh` 使用 `--teacher_types shield,idm,hybrid` 参数，该参数在代码重构后已不存在（replay_expert.py 仅支持 `--pilot/--full/--disk_only/--build_pool`）
- **修复**: 移除 `--teacher_types`；修正 rollout 数说明（540→180）；checkpoint 路径 `checkpoint.pth`→`checkpoint_last.pth`；移除不再需要的 `--phase1_fallback`

### 8.10 DDP 训练绕过 ReplaySFTSampler（IDM 采样失控）
- **现象**: Full Training (Job 97805) 中 NPC=IDM 数据占比 50.7%，远超设计上限 20%；disk_recover_success 占据训练 batch 的 50.6%
- **根因**: `finetune_A.py` 第 346-358 行，`world_size > 1`（DDP 4 GPU）时直接使用 `DistributedSampler`（均匀采样），完全跳过了 `ReplaySFTSampler`（带 IDM cap + source weighting + failure oversampling）。Smoke test 使用单 GPU 不触发此路径
- **影响**: 训练数据中低质量 IDM 场景（NPC 不对抗，ego 轻松通过）被过度采样，高质量对抗场景（adversarial_survival, ego_shield_corrected）被稀释，模型学到了偏向安全但低挑战度的驾驶策略
- **修复**:
  1. 在 `posttrain/replay_sft_A/sampler.py` 新增 `DistributedWeightedSampler` 类：每个 DDP rank 用独立种子（`seed + epoch * num_replicas + rank`）从全局权重分布中做加权 multinomial 采样，保证跨 rank 不重叠且每个 rank 看到的数据都遵循权重分布
  2. `finetune_A.py` 改为**无论单 GPU 还是 DDP 都先计算 `ReplaySFTSampler` 权重**，DDP 时包装为 `DistributedWeightedSampler`，单 GPU 时继续使用 `WeightedRandomSampler`
  3. 仅在 `ReplaySFTSampler` 初始化失败时，DDP fallback 到无权重的 `DistributedSampler`
- **预期效果**: IDM 采样占比从 50.7% 降至 ≤20%，adversarial_survival + ego_shield_corrected 合计占比从 42.2% 升至 ~60%

## 9. 审计数据统计（Job 97453，修复前）

| 指标 | 值 |
|---|---|
| 总 episodes | 7016 |
| 通过 | 4673 |
| 失败 | 2343（修复后预计降至 ~5） |
| AD 模型分布 | uniad: 2340, vad: 2336, ltf: 2340 |
| adv_level 白名单 | `['attack', 'idm', 'mild', 'standard']`（count ≥ 10） |
| adv_level 黑名单 | `4scene`(4), `aggressive`(3), `none`(3), `agg`(2), 等共 19 个 episode |
| 帧一致性 | 7014/7016（2 个 logreplay 不一致） |
| Traj shape 分布 | `(5, 3)`: 171266 帧, `(7, 3)`: 83599 帧 |

## 10. Runtime Dump 已知问题与修复（Job 97463）

### Bug 1: VAD 的 plan_traj 是 PyTorch Tensor 不是 numpy array
- **表现**: `'Tensor' object has no attribute 'copy'`，所有 VAD episode 全部失败
- **根因**: `closed_loop_runner.py` 第 103 行 `pickle.dump(plan_traj.copy(), f)`，UniAD 返回 numpy array 所以 `.copy()` 正常，VAD 返回 `torch.Tensor`
- **修复**: 检测 `hasattr(plan_traj, 'detach')`，Tensor 走 `.detach().cpu().numpy().copy()`，否则走 `np.array(...).copy()`

### Bug 2: mild/standard 场景配置引用不存在的 AdversarialController
- **表现**: `module 'sim.utils.agent_controller' has no attribute 'AdversarialController'`，所有 mild（以及含 standard.yaml 的场景）episode 失败
- **根因**: `*_mild.yaml` 和 `*_standard.yaml` 的 NPC 使用 `AdversarialController`，该类定义在 `workdir/adversarial_impl/` 中（实际是 `OptimizedAdversarialController` 的别名），原 HUGSIM 通过 `run_adversarial.py` monkey-patch 注入
- **最终修复**（非回退方案）:
  1. 复制 `HUGSIM/workdir` → `links/workdir`（159M，含 `adversarial_impl/` 完整模块）
  2. 在 `links/sim/utils/agent_controller.py` 末尾添加 `from workdir.adversarial_impl import AdversarialController`
  3. 同时添加 `IDMPlanner = IDM` 别名（idm 配置引用 `IDMPlanner`，基础模块只有 `IDM`）
  4. `find_scenario_config()` 恢复为精确匹配所有 adv_level，不再需要白名单回退
- **配置文件中 NPC controller 对照表**:
  - `*_attack.yaml` → `AttackPlanner` (基础模块已有)
  - `*_idm.yaml` → `IDMPlanner` → 别名 `IDM` (基础模块已有)
  - `*_mild.yaml` → `AdversarialController` → 别名 `OptimizedAdversarialController` (从 workdir 导入)
  - `*_standard.yaml` → `AdversarialController` (同上)
- **回退方案的问题**: 用 `attack` 配置替代 `mild/standard` 会让 NPC 行为从"温和对抗"变为"高强度攻击"，AD client 看到的环境完全不同，dumped plan_traj 数据质量受损

### Bug 3: plan.py 不支持 AdversarialController 的 NPC 控制分支 (Job 97476)
- **表现**: mild 场景全部 `ERROR`（empty error message），stderr 显示 `NotImplementedError` from `plan.py:116`
- **根因**: `links/sim/utils/plan.py` 的 `plan_traj()` 方法（第 102-116 行）只处理 4 种 NPC 控制器（`IDM`, `AttackPlanner`, `ConstantPlanner`, `UnicyclePlanner`），遇到 `AdversarialController` / `OptimizedAdversarialController` 时直接 `raise NotImplementedError`。
  - `attack` 场景用 `AttackPlanner` → OK
  - `standard` 场景无原生 `*_standard.yaml` → 回退到 `attack` 配置 → 用 `AttackPlanner` → OK
  - `mild` 场景有原生 `*_mild.yaml` → 用 `AdversarialController` → FAIL
- **修复**: 在 `plan.py` 第 115 行（`else: raise` 之前）添加 duck-typing 分支：
  ```python
  elif hasattr(controller, 'get_phase'):
      next_xyrv = controller.update(
          state=stat[[0, 1, 3, 4]],
          dt=self.dt,
          ego_state=ego_stats,
          ego_future=future_states[0],
          neighbors=neighbors,
          timestamp=t,
          path=self.route.get(iid),
          unified_map=self.unified_map
      )
  ```
  - 使用 `hasattr(controller, 'get_phase')` 而非 `isinstance` 或 `type()` — 这样同时匹配 `AdversarialController`、`OptimizedAdversarialController` 和未来的任何对抗控制器变体
  - 调用签名完全对齐 `plan_adversarial.py` 第 840-848 行
  - 所有参数（`ego_stats`, `future_states[0]`, `neighbors`, `t`, `self.route.get(iid)`, `self.unified_map`）在 `plan_traj` 作用域内均可用
  - 使用 `self.route.get(iid)` 而非 `self.route[iid]` 以安全处理路径缺失场景
- **影响范围**: 此修复同时解决了未来可能出现的 `standard` 场景精确匹配问题（若有场景新增了 `*_standard.yaml`）
- **注意**: 此修复不包含 `plan_adversarial.py` 中的 `GlobalSafetyShield` 和 `GlobalHardConstraintGuard` 模块，NPC 安全保护由控制器内部 `OptimizedAdversarialController` 自行处理

### Bug 3 相关数据：workdir/configs/baseline/ 配置覆盖情况
- 20 个采样场景中，**0 个**有原生 `*_standard.yaml` — `standard` 全部安全回退到 `attack`
- 20 个采样场景中，**全部**有原生 `*_mild.yaml` — `mild` 全部命中 `AdversarialController` 分支
- 预期修复后: 120 episodes 中 40 mild 从 FAIL → OK

## 11. Label Recovery 坐标逆变换符号 Bug（影响 analyze + cache_builder）

### 现象
`analyze_label_recovery.py` 输出 L2 误差高达 12-36 m，policy 判定为 `teacher_rerun_only`。误差随步骤线性增长（step_0: 6.26m → step_5: 35.96m），量级恰好是轨迹点到 ego 原点距离的 2 倍。

### 根因
`inverse_transform_global_to_ego` 中 IMU→ego 坐标映射的符号写反。

**正向变换链路**（AD 输出 → 磁盘）：
```
raw (rx, ry) → swap+negate → IMU (ry, -rx) → 旋转+平移 → global (gx, gy, yaw)
```

**逆变换**应恢复 `(rx, ry) = (-local_y, local_x)`，但代码写成了 `(local_y, -local_x)` = `(-rx, -ry)`。

**数学证明**：误差 = `||(rx,ry) - (-rx,-ry)|| = 2*||(rx,ry)||`，与观测完全吻合。

### 影响范围
同一 bug 存在于两处：
- `scripts/phase0_pre/analyze_label_recovery.py` 第 52 行 — 影响 policy 判定
- `posttrain/data/cache_builder.py` 第 117 行 — 影响 cache 中 `planned_traj_lidar_6x2` 数据

### 修复 1：符号映射
两处均从 `[local_y, -local_x]` 改为 `[-local_y, local_x]`。

修复后误差从 12-36m 降至 ~1.3m（均匀分布于所有 step），但仍超出 `disk_recover` 阈值。

### Bug 11b：ego_box PRE/POST-step 时序错配（修复符号后残留 ~1m 误差）
- **现象**：修复符号 bug 后，全 step 误差均匀 ~1.35m，不随步骤增长
- **根因**：`closed_loop_runner.py` 中 `_infos_save.append(self._info)` 在 `env.step()` **之前**，保存的是 PRE-step ego_box；而 `traj_transform_to_global` 使用 `env.step()` **之后**的 POST-step `info['ego_box']`。分析代码优先使用 `infos[t]`（PRE-step），导致逆变换参考系与正向不一致
- **数学证明**：正向用 POST-step ego_box 做旋转+平移，逆向用 PRE-step ego_box 做逆旋转+逆平移，两者差了一步 ego 运动量（~1m），误差 ≈ `||ego_post - ego_pre||` 且对所有 step 恒定

### 修复 2：ego_box 选取优先级
- `analyze_label_recovery.py`：改为优先使用 `frame_data['ego_box']`（POST-step，与正向变换一致）
- `cache_builder.py`：改为 `frame.get('ego_box', info.get('ego_box'))`（同理优先 frame 内的 POST-step ego_box）

### 预期效果
- step_0~step_4 误差降至近零（正向+逆向使用同一 ego_box，数学上精确）
- step_5 仅有线性外推误差（量级厘米级）
- policy 变为 `disk_recover`，免去昂贵的 teacher 重跑
- cache 中 `planned_traj_lidar_6x2` 字段将直接包含正确的 ego 帧轨迹

## 12. 计划文件体系（v2.5 errata-synced）

所有实现必须遵守以下计划文件（已完成 ego/NPC 主体审计统一，详见 `plans/ego_npc_audit_errata.md`）：

1. `plans/hugsim_后训练方案_73a4b517.plan.md` — 总体方案（v2.5 errata-synced）
2. `plans/posttrain_phase0_数据审计与基建_a1.plan.md` — Phase 0 详细规划
3. `plans/hugsim_posttrain_project_setup_702d3c5e.plan.md` — 项目目录结构设计
4. `plans/ego_npc_audit_errata.md` — Ego-NPC 对象主体审计勘误表（最高优先级权威定义源）
5. `.cursor/plans/dataset_expansion_re-pipeline_0266ee56.plan.md` — 数据集扩展 re-pipeline（含 MOSAIC 集成任务）
6. `.cursor/plans/mosaic论文分析与借鉴方案_aa57dbf2.plan.md` — MOSAIC 论文分析与集成方案 v2
7. `.cursor/plans/olor_integration_analysis_be1912ba.plan.md` — OLOR weight rollback 集成方案（含执行依赖图与超参建议）

**硬边界**：Phase 0 未通过 sanity check 前，不允许进入 Phase 1 及后续阶段。

## 13. Phase 1 执行进度

| 步骤 | 状态 | 输出产物 |
|---|---|---|
| p1-label-selector | ✅ 完成 | `posttrain/baseline_G/label_selector.py` — SafeLabelSelector |
| p1-dataset | ✅ 完成 | `posttrain/data/replay_dataset.py` — HugsimReplayDataset |
| p1-trainer | ✅ 完成 | `posttrain/baseline_G/trainer.py` — Phase1PlanningModel + Phase1Criterion |
| p1-weighted-sft | ✅ 完成 | `scripts/phase1/weighted_sft.py` — 训练入口 (DDP/torchrun) |
| p1-eval | ✅ 完成 | `scripts/eval/evaluate_all.py` — 评测入口 |
| p1-smoke-test | ✅ 通过 | import/dataset/train/eval 四项验证全部通过 |
| p1-train-run | ✅ 完成 (Job 97708) | `results/phase1_g_revised/checkpoint.pth` + `train_log.csv` + `train_config.json` |
| p1-eval-run | ✅ 完成 (Job 97709) | `results/phase1_g_revised/eval_val.csv` + `eval_val_summary.json` |
| p1-weight-fix | ✅ 修复 | checkpoint prefix `planning_head.` (非 `pts_bbox_head.planning_head.`) |

### Phase 1 数据概况

| 指标 | 值 |
|---|---|
| AD model | uniad |
| Train episodes | 1409 |
| Train frames | 31217 |
| Val episodes | 457 |
| Val frames | 9920 |
| 标签来源分布 (train) | disk_recover: 11747 (37.6%), idm_replay[已废弃标签名]: 19066 (61.1%), hybrid[已废弃标签名]: 404 (1.3%) |
| 标签来源分布 (val) | disk_recover: 4912, idm_replay[已废弃标签名]: 5005, hybrid[已废弃标签名]: 3 |
| IDM index 覆盖 | 52 scenes (uniad + idm + route_complete) |
| 模型参数量 | 275,212 |

### Phase 1 架构决策

由于 Phase 0 cache 未缓存 BEV 特征（`bev_pooled=None`），Phase 1 使用独立轻量 planning MLP 而非完整 UniAD 前向。模型架构：
- input_proj: (can_bus[18] + ego_state[10]) → 256
- navi_embed: command(3) → 256
- fuser: concat → 256
- reg_branch: 256 → 12 (6×2 trajectory, cumsum)

与 UniAD 的 reg_branch 同构，支持部分权重迁移。这是 Phase 1 作为 smoke-test sanity baseline 的合理选择。

### Phase 1 文档与磁盘不一致记录

1. **meta_index 无 `pass_audit` 列**：所有 6995 行已在 cache building 时过滤为有效 episode，无需再筛选
2. **ego_shield_corrected_traj_6x2 全部为 None**：Phase 0 未填充此字段（预期在 Phase 2 EgoSafetyShield replay 后补全）
3. **IDM index 仅覆盖 52/90 train scenes**：部分 scene 无 uniad+idm+route_complete 的成功回合，对应 failed episodes 若无 IDM 参考则通过 hybrid 补充或跳过
4. **UniAD checkpoint prefix**：实际 key 为 `planning_head.xxx`，非 `pts_bbox_head.planning_head.xxx`。Job 97708 因此未能迁移权重（0/15），已修复为尝试两种 prefix

### Phase 1 训练结果

| 指标 | Job 97708 (无权重迁移) | Job 97710 (权重迁移修复后) |
|---|---|---|
| 硬件 | 4×A40 (DDP) | 同左 |
| batch_size (effective) | 128 | 128 |
| steps / epoch | 243 | 243 |
| UniAD 权重迁移 | 0/15 (prefix bug) | 5/15 (navi_embed + reg_branch) |
| loss @step50 | 10.10 | 3.37 |
| loss @step100 | 9.16 | 2.36 |
| loss @step200 | 7.22 | 1.83 |
| loss @epoch_avg | 6.49 | **1.73** |
| loss @final | ~2.5 | **~1.2** |

权重迁移使 epoch 平均 loss 降低 3.8 倍（6.49 → 1.73），验证了 UniAD reg_branch 预训练权重的价值。

### Phase 1 评测结果

| 指标 | Job 97709 (97708 ckpt) | 新 eval (97710 ckpt) | 提升 |
|---|---|---|---|
| ADE 全局 (m) | 1.642 | **1.014** | -38% |
| FDE 全局 (m) | 4.087 | **1.970** | -52% |
| idm_replay ADE | 1.601 | **0.938** | -41% |
| disk_recover ADE | 1.684 | **1.090** | -35% |

注意：此为离线轨迹预测指标，非闭环 PDMS。Phase 1 模型为独立 MLP（无 BEV），与完整 UniAD 架构不同，不能直接做 E3 vs E1 闭环对比。

### Phase 1 Sanity Gate 判定

| 维度 | 判定 | 说明 |
|---|---|---|
| 管道可用性 | ✅ 通过 | 数据→训练→评测 端到端无错误 |
| 训练收敛 | ✅ 通过 | loss 单调下降，epoch_avg=1.73 |
| 标签安全性 | ✅ 通过 | 0 个 failed episode 自身 traj 被用作 GT |
| 权重迁移 | ✅ 通过 | 5/15 params 成功迁移 (Job 97710) |
| 离线指标 | ✅ 合理 | ADE=1.01m, FDE=1.97m (轻量模型无 BEV) |
| 闭环 PDMS 对比 | ⏳ 不适用 | Phase 1 standalone MLP 无法直接对比 E1；正式 E3 需 BEV 或推迟到 Phase 2 |

**结论**：Phase 1 作为 pipeline sanity check 已完成使命，可进入 Phase 2。

## 14. Phase 2 执行进度

| 步骤 | 状态 | 输出产物 |
|---|---|---|
| p2-teacher-pool | ✅ 完成 | `posttrain/replay_sft_A/teacher_pool.py` — TeacherPool（新体系：adversarial_survival / cross_model_best / ego_shield_corrected / pre_collision_best / disk_recover_success） |
| p2-replay-expert | ✅ 完成(代码) | `scripts/phase2/replay_expert.py` — ReplayExpert（仅 EgoSafetyShield replay，原 IDM/Hybrid replay 已废弃） |
| p2-adaptive-fill | ✅ 完成 | `posttrain/replay_sft_A/adaptive_fill.py` — AdaptiveFiller + 覆盖分析 |
| p2-sampler | ✅ 完成 | `posttrain/replay_sft_A/sampler.py` — ReplaySFTSampler |
| p2-dataset-extend | ✅ 完成 | `posttrain/data/replay_dataset.py` 扩展支持 teacher_pool |
| p2-finetune-a | ✅ 完成(代码) | `scripts/phase2/finetune_A.py` — Phase2PlanningModel + Phase2Criterion |
| p2-sbatch | ✅ 完成 | `sbatch/phase2_replay_{pilot,full}.sh` + `phase2_train_{smoke,full}.sh` |
| p2-sbatch-fix | ✅ 修复 | 移除废弃 `--teacher_types shield,idm,hybrid` 参数; checkpoint 路径 `checkpoint.pth`→`checkpoint_last.pth`; 移除 `--phase1_fallback` |
| p2-import-test | ✅ 通过 | 所有 6 个模块 import/语法检查通过 |
| p2-idm-direct-test | ✅ 通过 | 339 episodes, 22161 frames, 65/90 scenes |
| p2-dataset-test | ✅ 通过 | Phase 1/2/Combined 三种模式均正常 |
| p2-sampler-test | ✅ 通过 | 权重分配和 source 统计正常 |
| p2-coverage-test | ✅ 通过 | 3 keys needs_fill, 0 label_starved |
| p2-model-smoke | ✅ 通过 | forward/loss/backward/checkpoint 全部通过 (CPU) |
| p2-disk-extract | ✅ 通过 | `teacher_pool/manifest.json` + `stats.json` 已生成（12,879 帧, 172 episodes, 48/90 scenes） |
| p2-train-smoke | ✅ 通过 (Job 97786) | 5 步训练完成; `checkpoint_last.pth`(6.5MB) + `train_stats.json` + `dataset_summary.json` + `train_log.csv` + `train_config.json` |
| p2-replay-pilot | ✅ 完成 (Job 97787) | 5 scenes × 2 adv_levels = 10 rollouts, 10/10 success, 340 frames |
| p2-replay-full | ✅ 完成 (Job 97788) | 90 scenes × 2 adv_levels = 180 rollouts, 180/180 success, 5851 frames, 4.2h |
| p2-rebuild-pool | ✅ 完成 | `--build_pool` 手动执行成功，`teacher_pool/manifest.json` + `stats.json` 已更新（18,730 帧, 352 episodes, 90/90 scenes） |
| p2-train-full-v1 | ❌ 有缺陷 (Job 97805) | 2 epochs, loss 2.97→2.61, **DDP 绕过了 ReplaySFTSampler，IDM 占比 50.7% 应为 ≤20%** |
| p2-ddp-sampler-fix | ✅ 修复 | 新增 `DistributedWeightedSampler`；`finetune_A.py` 在 DDP 模式下使用加权采样 |
| p2-train-full-v2 | ✅ 完成 (Job 97819) | 2 epochs, loss 4.65→4.16, IDM 采样 9.3% (修复有效), 对抗场景占比 90.7% |

### Phase 2 Teacher Pool 实际产出（2026-04-22 验证，含 ego_shield replay）

| Teacher | Episodes | Frames | 占比 |
|---|---|---|---|
| adversarial_survival | 38 | 2,847 | 15.2% |
| cross_model_best | 34 | 1,960 | 10.5% |
| pre_collision_best | 0 | 0 | 0%（严格条件下无合格片段） |
| disk_recover_success | 100 | 8,072 | 43.1% |
| ego_shield_corrected | 180 | 5,851 | 31.2% |
| **总计** | **352** | **18,730** | 100% |

- 覆盖 **90/90** train scenes (100%)，ego_shield_corrected 补齐了原先的 42 个无覆盖场景
- IDM 来源帧：8,072 / 18,730 (43.1%)，全部来自 disk_recover_success
- per-scene 来源：ego_shield_corrected 覆盖 90 scenes，adversarial_survival 覆盖 23 scenes，cross_model_best 覆盖 20 scenes，disk_recover_success 覆盖 32 scenes
- 实际训练集：23,288 帧（含 ego_shield 与 cache episode 合并后的帧）

### Phase 2 Smoke Test 训练结果 (Job 97786)

| 指标 | 值 |
|---|---|
| 硬件 | 1×A40 (node08), FP16, BEV surrogate |
| 训练帧数 | 16,826 frames (1,409 episodes) |
| 训练步数 | 5 steps (smoke test) |
| batch_size | 8 |
| final_avg_loss | 1.339 |
| 模型参数 | 539,148 |
| 运行时长 | ~20 秒 |

**Loss 分解 (5 步)**:

| Step | loss_total | loss_traj | loss_ctrl | loss_col | weight_mean |
|---|---|---|---|---|---|
| 1 | 1.552 | 0.416 | 3.785 | 0.0 | 4.35 |
| 2 | 1.662 | 0.581 | 3.602 | 0.0 | 5.65 |
| 3 | 1.663 | 0.599 | 3.544 | 0.0 | 4.60 |
| 4 | 1.466 | 0.446 | 3.400 | 0.0 | 4.10 |
| 5 | 1.690 | 0.669 | 3.404 | 0.0 | 4.65 |

**训练数据集分布 (实际)**:

| 维度 | 分布 |
|---|---|
| Teacher 来源 | disk_recover_success: 11,801 (70.1%), adversarial_survival: 3,331 (19.8%), cross_model_best: 1,694 (10.1%) |
| adv_level | idm: 11,801 (70.1%), attack: 3,350 (19.9%), mild: 1,543 (9.2%), standard: 132 (0.8%) |
| IDM 原始帧占比 | 70.1%（采样权重上限压至 ~20%） |

**注意**: 原始帧计数中 NPC=IDM 占 70.1%，但 sampler 的 `_enforce_caps()` 将 IDM 采样权重上限压至 20%，实际训练时 IDM 帧的有效采样概率远低于 70%。

### Phase 2 Coverage 分析（实际）

| 指标 | 值 |
|---|---|
| 总帧数 | 64,925 |
| 已标注帧 | 16,826 (25.9%) |
| 总 coverage keys (scenario_key, cmd, risk_bucket) | 174 |
| sufficient (N_safe ≥ 5) | 165 |
| coverage_weak (3 ≤ N_safe < 5) | 5 |
| needs_fill (N_safe < 3) | 4 |
| label_starved (N_safe = 0) | 0 |
| 补齐 deficit | 6 帧 |

### Phase 2 模型架构

| 组件 | 规格 |
|---|---|
| Phase2PlanningModel | 539,148 参数 |
| BEV 模式 | surrogate (can_bus+ego_state → embed_dims) |
| cross_attn | 8-head MultiheadAttention |
| navi_embed | Embedding(3, 256) |
| reg_branch | Linear(256→256→12) + cumsum |
| Loss | traj(SmoothL1) + 0.3×ctrl(SmoothL1) + 0.5×collision |

### Phase 2 Full Training v1 结果 (Job 97805, 有缺陷)

| 指标 | 值 |
|---|---|
| 硬件 | 4×A40 (DDP), FP16, BEV surrogate |
| 训练帧数 | 23,288 frames (1,409 episodes, 90/90 scenes) |
| Epochs | 2 (362 global steps) |
| batch_size (effective) | 128 (32 per GPU × 4) |
| Epoch 0 avg_loss | 2.9731 |
| Epoch 1 avg_loss | 2.6128 |
| 运行时长 | ~49 秒 |

**缺陷分析**：

| 维度 | 实际值 | 期望值 | 差距 |
|---|---|---|---|
| IDM 采样占比 | 50.7% | ≤20% (sampler cap) | +30.7pp |
| disk_recover_success 占比 | 50.6% | ~20% (downweighted) | +30.6pp |
| ego_shield_corrected 占比 | 27.9% | ~35% (upweighted) | -7.1pp |
| adversarial_survival 占比 | 14.3% | ~30% (upweighted) | -15.7pp |

模型过多地从低质量 IDM 数据学习，高质量对抗场景数据被稀释。

### Phase 2 Full Training v2 结果 (Job 97819, DDP sampler 修复后)

| 指标 | 值 |
|---|---|
| 硬件 | 4×A40 (DDP), FP16, BEV surrogate |
| 训练帧数 | 23,288 frames (1,409 episodes, 90/90 scenes) |
| Epochs | 2 (362 global steps) |
| batch_size (effective) | 128 (32 per GPU × 4) |
| Epoch 0 avg_loss | 4.6538 |
| Epoch 1 avg_loss | 4.1565 |
| 运行时长 | ~44 秒 |

**采样分布 (修复验证)**:

| Source | v1 实际 (broken) | v2 实际 (fixed) | 变化 |
|---|---|---|---|
| disk_recover_success (IDM) | 50.6% | **9.3%** | -41.3pp |
| ego_shield_corrected | 27.9% | **44.5%** | +16.6pp |
| adversarial_survival | 14.3% | **29.3%** | +15.0pp |
| cross_model_best | 7.2% | **17.0%** | +9.8pp |

**分析**:
- IDM 从 50.6% 降至 9.3%，远低于 20% 上限，`DistributedWeightedSampler` 完全生效
- 高质量对抗数据合计从 49.4% 升至 90.7%
- loss 比 v1 高（4.16 vs 2.61）是预期行为：v1 主要学简单 IDM 场景（低 loss 但低训练价值），v2 学高难度对抗场景
- weight_mean ~4.3-5.5（v1 为 ~2.5-3.4），反映 sampler 正确上调了高难度帧权重

### Phase 2 已知缺口

1. **bev_pooled**: 🔄 T7.1 BEV 提取已启动（Job 97966 train, Job 97967 val），预计 ~8h/~3h 完成。完成后将 merge 到 cache 中。
2. **ego_shield_corrected**: ✅ 已完成。180 episodes, 5851 frames, 90/90 scenes 全覆盖。
3. **pre_collision_best = 0 帧**: 严格条件（碰撞前连续 PDMS>0.5 且 ≥3 帧）下数据集中无合格片段。属数据本身限制，非代码 bug。
4. **manifest.json**: ✅ 已通过 `--build_pool` 重建，包含全部 5 类 teacher 数据（18,730 帧, 352 episodes）。

### Phase 2 任务依赖链

```
磁盘 Teacher 提取 (✅) ──→ Replay Pilot (✅ Job 97787)
                                  ↓
                            Replay Full (✅ Job 97788, 180/180 success)
                                  ↓
           Train Smoke (✅ Job 97786)     Train Full v1 (❌ Job 97805, DDP sampler bug)
                                                ↓
                                          DDP Sampler Fix (✅)
                                                ↓
                                          Train Full v2 (✅ Job 97819, IDM 9.3%)
```

## 16. MOSAIC 缩放感知数据选择集成（2026-05-07）

### 16.1 概述

MOSAIC (Mixture Optimization via Scaling-Aware Iterative Collection) 将数据驱动的缩放定律应用于训练数据选择，替代手工启发式权重。参考论文: arXiv:2604.08366。

**核心思路**: 将训练数据按 `(adv_level, teacher_source_group)` 划分为多个域，对每个域拟合质量-数据量缩放定律 `G(n) = c - a·n^(-b)`，然后贪心迭代优化域间数据混合比例以最大化 PDMS utility。

### 16.2 代码实现（✅ 全部完成，已验证）

| 文件 | 职责 |
|---|---|
| `posttrain/mosaic/__init__.py` | 包初始化 |
| `posttrain/mosaic/domain_partitioner.py` | Step 1: 按 `adv_level × SOURCE_GROUP` 划分域，域内按 `sample_weight` 降序，小域自动合并 |
| `posttrain/mosaic/pilot_runner.py` | Step 2: 每域 × 5 个数据分位做 1-epoch 短训练，评估 val set nc/dac/ttc/c |
| `posttrain/mosaic/scaling_law.py` | Step 3: 拟合 `G(n) = c - a·n^(-b)` 递增质量缩放定律 (scipy curve_fit) |
| `posttrain/mosaic/mixture_optimizer.py` | Step 4: 贪心迭代最大化 PDMS = nc·dac·(5·ttc+2·c)/7 |
| `posttrain/mosaic/mosaic_sampler.py` | 产出 `weights` tensor (float64, len=N)，兼容 `DistributedWeightedSampler` |
| `scripts/mosaic/run_mosaic_pipeline.py` | 端到端 pipeline 入口（串联 4 步 → `mosaic_weights.pt`） |
| `scripts/mosaic/evaluate_submetrics.py` | Val set 子指标评测（独立脚本） |
| `sbatch/mosaic_pilot.sh` | SLURM: MOSAIC pipeline (1x GPU, ~15-20h) |
| `sbatch/phase2_train_mosaic.sh` | SLURM: Phase 2 训练 with MOSAIC weights (4x GPU) |

### 16.3 finetune_A.py 集成

新增 CLI 参数:
- `--use_mosaic`: 启用 MOSAIC 权重
- `--mosaic_weights PATH`: 指向 `mosaic_weights.pt`

采样器创建逻辑: 若启用 MOSAIC 则用 `MOSAICSampler` 产出 weights tensor，否则 fallback 到 `ReplaySFTSampler`（手工权重）。两者都通过同一 `DistributedWeightedSampler` / `WeightedRandomSampler` 消费。

### 16.4 域划分设计

SOURCE_GROUP 映射:
- `high`: adversarial_survival, cross_model_best
- `medium`: ego_shield_corrected, pre_collision_best
- `low`: disk_recover_success, adaptive_cross_model

域 ID 格式: `"{adv_level}_{source_group}"` (如 `attack_high`, `idm_low`)。帧数 < 200 的域自动合并到同 adv_level 下最大的域。

### 16.5 缩放定律

使用 `G(n) = c - a·n^(-b)` （递增质量模型，非原论文的递减误差模型），因为我们的子指标 (nc/dac/ttc/c) 是质量分数而非误差。合成测试验证 R² = 0.76-0.99，单调递增性已确认。

### 16.6 依赖与运行时序

MOSAIC 代码无数据依赖（✅ 已完成）。运行依赖:
- Phase 0 audit/cache/split → Phase 2 teacher pool → MOSAIC pipeline → MOSAIC 训练
- 详见 `.cursor/plans/dataset_expansion_re-pipeline_0266ee56.plan.md` Stage 4.5

### 16.7 实验矩阵

| 实验 | 配置 | 预期贡献 |
|---|---|---|
| E4 baseline | Phase 2 + 手工权重 | 基准 |
| E4-MOSAIC-70 | Phase 2 + MOSAIC (budget=70%) | PDMS +5-10%, 数据效率验证 |
| E4-MOSAIC-50 | Phase 2 + MOSAIC (budget=50%) | 数据效率极限 |
| E4-MOSAIC-100 | Phase 2 + MOSAIC (budget=100%) | MOSAIC vs 手工权重（同数据量） |

## 17. Phase 2 收尾 — T5/T7/T8 进度（2026-04-23）

### 已完成任务（Phase 2 completion plan）

| 任务 | 状态 | 产物 |
|---|---|---|
| TCB: can_bus 坐标桥接 | ✅ 完成 | `posttrain/utils/canbus_bridge.py`（转换器 A/B/C）+ `results/TCB_verification.md` |
| T1: Checkpoint 恢复 | ✅ 完成 | `results/phase2_replay_sft/checkpoint_last.pth` |
| T2: collision loss 修复 | ✅ 完成 | `finetune_A.py` Phase2Criterion 修复 |
| T3: per_step_metrics 排查 | ✅ 完成 | key 匹配问题确认 + 多格式 fallback |
| T4: 5 epochs 扩展训练 | ✅ 完成 | per-epoch checkpoint |
| T5.0: 闭环挂接可行性验证 | ✅ 完成 | ckpt 结构 + forward smoke + 输出坐标系 |
| T5.1: thin pipe client | ✅ 完成 | `scripts/eval/phase2_e2e.py` |
| T5.2: full val 闭环评测 | ✅ 完成 | Go/NoGo 判定 |
| T6: train_stats 修正 | ✅ 完成 | sampled_source_distribution 增加 |
| T7.0a: video 切 6 cam | ✅ 完成 | `posttrain/utils/video_split.py` |
| T7.0b: img_metas 构造 | ✅ 完成 | `posttrain/utils/img_metas_builder.py` |
| T7.3: Phase 3 gate 复核 | ✅ 完成 | memory bank < 30k → structured-only 先行 |
| T8: step_score 重构 | ✅ 完成 | `posttrain/utils/step_score.py` |

### T7.1: BEV 提取 sidecar — 进行中

**状态**: 🔄 Job 97966 (train, 1409 episodes) + Job 97967 (val, 457 episodes) 已提交

**架构**:
- 使用冻结的 UniAD (ResNet-101 + FPN + BEVFormer) 提取 BEV 特征
- UniAD checkpoint: `links/ad_clients/UniAD_SIM/ckpts/uniad_base_e2e.pth` (996MB)
- 运行环境: `uniad` conda env (torch 1.9.1+cu111, mmcv 1.4.0, mmdet3d 0.17.1)
- 输出: `cache/bev_pooled_sidecar/uniad/{scenario}.pt`，每文件含 `{'bev_pooled': Tensor[T, 256], 'scenario': str}`

**关键脚本**:
- `scripts/phase3/extract_bev_sidecar.py` — 提取入口
- `scripts/phase3/run_bev_extract.sh` — conda 环境切换 wrapper（剥离 pixi PATH，激活 uniad env）
- `sbatch/bev_extract_train.sh` / `bev_extract_val.sh` — SLURM 提交

**Smoke test 结果 (Job 97965)**:
- 2 episodes 提取成功：`[39, 256]` (20.9s), `[42, 256]` (22.2s)
- 平均 ~0.52s/frame (含视频解码 + ResNet-101 + BEVFormer forward)

**已修复的 Bug**:
1. `find_episode_data()` 路径错误: `video.mp4` 在 `{episode}/uniad/video.mp4`，不在 `{episode}/video.mp4`
2. Parquet fallback 未过滤 split: 改用 `cache/split_manifest.json` 按 scene 过滤
3. `weights_only=False` 不兼容 torch 1.9: 移除该参数

**数据布局（已验证）**:
```
links/outputs/simulation/uniad/{scenario}/
  ├── infos.pkl        # episode root
  ├── data.pkl
  └── uniad/
      └── video.mp4    # AD 模型子目录内
```

**预估时间**: train ~8-12h, val ~3-4h (单 GPU A40, ~0.52s/frame)

### T7.2: Sidecar 验收 + Merge — 待 T7.1 完成

**脚本**: `scripts/phase3/verify_merge_bev_sidecar.py`
**sbatch**: `sbatch/bev_verify_merge.sh`

**验收指标**:
1. Shape: `bev_pooled.shape == [T, 256]`
2. Coverage: `sidecar_files / cache_files >= 50%`（因部分 episode 可能无视频）
3. Non-zero: `nonzero_ratio >= 99%`
4. NaN-free: `nan_ratio < 1%`
5. Temporal smoothness: 相邻帧 cosine sim >= 0.85（抽样 20 episodes）

### T7.1 → T7.2 后续操作清单

T7.1 BEV 提取 Job 完成后，执行以下步骤：

1. 检查 Job 输出日志：
   ```bash
   tail -20 logs/bev_extract_train_97966.out
   tail -20 logs/bev_extract_val_97967.out
   ```
2. 确认 sidecar 文件数（预期 train ~1409 + val ~457 = ~1866）：
   ```bash
   ls cache/bev_pooled_sidecar/uniad/*.pt | wc -l
   ```
3. 提交 T7.2 验证+合并：
   ```bash
   sbatch sbatch/bev_verify_merge.sh
   ```
4. 验证合并结果（查看报告 `results/T7.2_bev_sidecar_verification.md`）
5. 若验证通过，标记 T7.1 和 T7.2 为 completed

### 8.11 BEV 提取环境切换
- **现象**: `uniad` conda env 被 pixi env 覆盖（`which python` 返回 pixi python，mmcv 不可用）
- **原因**: `setup_env.sh` 将 pixi bin 目录加入 PATH 首位，后续 `conda activate uniad` 的 python 优先级低于 pixi
- **修复**: `run_bev_extract.sh` 首行剥离 pixi PATH：`export PATH=$(echo $PATH | tr ':' '\n' | grep -v ".pixi" | tr '\n' ':' | sed 's/:$//')`，然后再 `conda activate uniad`
- **影响**: 仅影响需要 uniad env 的脚本（BEV 提取、闭环评测）；PostTrain 代码使用 pixi env 不受影响

### 8.12 infos.pkl 中 video.mp4 路径
- **现象**: `extract_bev_sidecar.py` 在 episode 目录找不到 video.mp4
- **原因**: video.mp4 存在 AD 模型子目录（`{episode}/uniad/video.mp4`），而非 episode 根目录；`infos.pkl` 在 episode 根目录
- **修复**: `find_episode_data()` 改为在 `{episode}/uniad/video.mp4` 查找视频
- **影响**: 同样适用于 iteropt 数据（`{scene}/{scenario}/{iter_XX}/uniad/video.mp4`）

## 15. Ego-NPC 对象主体审计结论（2026-04-21）

**审计原则**：凡是从原项目 adversarial_impl / agent_controller / 场景 YAML / 防护机制直接借来的概念，默认服务 NPC 而非 ego，需代码级证据反证。

### 15.1 核心发现

| 模块 | 对象主体 | 说明 |
|---|---|---|
| `modified_src/adversarial/safety_shield.py` GlobalSafetyShield | **NPC** | 只修改 NPC，永不改 ego |
| `modified_src/adversarial/hard_constraint_guard.py` GlobalHardConstraintGuard | **NPC** | ego 跳过保护 |
| `modified_src/adversarial/plan_adversarial.py` | **NPC** | 从解析结果中删除 ego |
| `modified_src/adversarial/optimized_adversarial_controller.py` | **NPC** | ego_state 仅作对抗目标输入 |
| `links/sim/utils/agent_controller.py` IDM/AttackPlanner 等 | **NPC** | plan.py 中只对 NPC 调用 |
| `links/sim/utils/score_calculator.py` | **ego 评价** | 安全，可用于训练目标 |
| `links/sim/utils/sim_utils.py` traj2control | **ego 控制** | 安全 |
| `scripts/phase2/replay_expert.py` EgoSafetyShield | **ego 修正** | 独立实现，与 NPC GlobalSafetyShield 无关 |

### 15.2 废弃的概念

| 概念 | 废弃原因 |
|---|---|
| Shield-Replay (原定义) | 引用 NPC GlobalSafetyShield，对象主体错误 |
| IDM-Replay (原定义) | 引用 NPC IDMPlanner，命名混淆 |
| Hybrid-Replay | 建立在两个已错概念之上 |
| A-idm-direct | NPC=IDM 是低挑战度条件，非好 teacher |
| 四层防护 / 可行性防护 | 全部服务 NPC 行为合理性，非 ego |
| idm_weight_floor >= 40% | 基于已废弃概念 |

### 15.3 修正后的 Teacher 体系

| 优先级 | Teacher | 来源 | flag_id |
|---|---|---|---|
| P0 | adversarial_survival | 磁盘：NPC 对抗条件下 ego 成功回合 | 0 |
| P1 | cross_model_best | 磁盘：同场景下 PDMS 最高的 AD 模型 | 1 |
| P2 | ego_shield_corrected | Replay：EgoSafetyShield（ego 侧） | 2 |
| P3 | pre_collision_best | 磁盘：碰撞前 PDMS>0.5 的好片段 | 3 |
| P4 | disk_recover_success | 磁盘：成功回合 ego 轨迹（IDM 降权） | 4 |

### 15.4 对已完成阶段的影响

- **Phase 0**: 底层 cache 数据安全（ego_state/l2g_t/planned_traj 均为 ego 数据）。`ego_shield_corrected_flag` 字段全部为 None（未填充），不受影响。
- **Phase 1**: 已定位为历史 sanity check 阶段。61.1% 训练标签来自 NPC=IDM 条件下 AD 轨迹（低质量 teacher），但管道通路验证仍有效。Phase 1 checkpoint 不用于 Phase 2+ 初始化。
- **Phase 2**: 采用修正后的 ego-centric teacher 体系（adversarial_survival / cross_model_best / ego_shield_corrected / pre_collision_best / disk_recover_success）。
- **Phase 3**: memory bank 基于修正后的 teacher flag 体系构建。
- **Phase 4**: E-lite reward 已确认安全（nc/dac/ttc/c 全部 ego-centric，排除 npc_metrics）。
- **Phase 5**: 评测与 ablation 全部使用新 teacher 命名。

### 15.5 永久规则

1. `modified_src/adversarial/` 全部模块控制 NPC。禁止将其产出当作 ego teacher。
2. `EgoSafetyShield` 是唯一的 ego 侧安全修正，禁止简称为 "Shield"。
3. `adv_level` = NPC 行为等级，不是 ego 驾驶模式。
4. 新增代码引用原项目模块时，必须注释标注对象主体（ego / NPC / scene-level）。
5. 详细审计记录：`plans/ego_npc_audit_errata.md`。

## 18. OLOR Weight Rollback 集成（2026-05-08）

### 18.1 概述

OLOR (One step Learning, One step Review) 是一种结合优化器的微调方法，通过 weight rollback 将每步权重更新朝预训练权重方向回滚，缓解知识遗忘。参考论文: Huang et al., AAAI 2024 ([GitHub](https://github.com/rainbow-xiao/OLOR-AAAI-2024))。

核心公式: `theta_t = (1 - lambda) * (theta_{t-1} - eta_t * g_t) + lambda * theta_0`

与标准 weight decay（推向 0）和 L2-SP（有延迟缺陷）不同，OLOR 直接在更新步中回滚至预训练权重，无延迟缺陷，与 Adam/SGD 天然兼容。

**Layer-wise Penalty**: `lambda_i = iota_2 + (1 - i/n)^gamma * (iota_1 - iota_2)`，浅层强回滚（保留通用特征），深层弱回滚（适配下游任务）。

### 18.2 实现：AdamW-OLOR 自定义优化器

在 OLOR 原始 AdamB 基础上做了三个关键改动:
1. **保留 AdamW 的 decoupled weight decay**（原始 AdamB 没有 weight decay）
2. **区分 pretrained/non-pretrained 参数组**：仅对从 UniAD checkpoint 加载的参数施加 weight rollback
3. **向后兼容**：non-pretrained 组（如 Phase 2 的 `bev_surrogate`）退化为标准 AdamW

通过 `D_value` (discrepancy tensor) 追踪累积偏离量，关键实现:
```python
back_level = bl_min + ((1 - p_idx/n_layers)**bp) * (bl_max - bl_min)
update.mul_(1 - lr * back_level)    # 缩放 Adam 更新
update.add_(d_val, alpha=back_level) # 添加回滚项
p.add_(update, alpha=-lr)           # 更新权重
d_val.add_(update, alpha=-lr)       # 更新 discrepancy
```

注意: `back_level_max` 使用前除以 `lr` 做尺度归一化（与原始 OLOR 一致）。

### 18.3 代码实现

| 文件 | 操作 | 说明 |
|---|---|---|
| `posttrain/optimizers/__init__.py` | 新建 | 优化器包入口，导出 `AdamWOLOR` |
| `posttrain/optimizers/adamw_olor.py` | 新建 | AdamW-OLOR 优化器实现 (~150 行) |
| `scripts/phase1/weighted_sft.py` | 修改 | 添加 `--use_olor` 等 4 个 CLI 参数，条件替换优化器 |
| `scripts/phase2/finetune_A.py` | 修改 | 同上，额外处理 bev_surrogate 始终为 `pretrained=False` |
| `posttrain/mosaic/pilot_runner.py` | 修改 | `run_pilots()` 增加 `use_olor/olor_kwargs` 参数 |
| `sbatch/phase1_train_olor.sh` | 新建 | Phase 1 + OLOR 训练任务脚本 |
| `sbatch/phase2_train_olor.sh` | 新建 | Phase 2 + OLOR 训练任务脚本 |
| `sbatch/phase2_train_mosaic_olor.sh` | 新建 | Phase 2 + MOSAIC + OLOR 训练任务脚本 |

### 18.4 CLI 参数

所有训练脚本新增以下参数（不传 `--use_olor` 时行为与原代码完全一致）:

| 参数 | 说明 | 默认值 |
|---|---|---|
| `--use_olor` | 启用 OLOR weight rollback | False |
| `--olor_max_rollback` | iota_1: 浅层回滚强度 | 5e-3 |
| `--olor_min_rollback` | iota_2: 深层回滚强度 | 0.0 |
| `--olor_power` | gamma: 层间衰减速率 | 2.0 |

### 18.5 参数组策略

**Phase 1 (Phase1PlanningModel)**: `load_uniad_planning_weights()` 返回的 `loaded_keys`（如 `navi_embed.weight`, `reg_branch.0.weight` 等）标记为 `pretrained=True`（有回滚），其余标记为 `pretrained=False`（无回滚）。

**Phase 2 (Phase2PlanningModel)**: 同上，但 `bev_surrogate` 模块始终为 `pretrained=False`（新增模块，无 UniAD 预训练权重）。

**层索引分配**: 按 parameter 注册顺序（而非 module 层级），每个可训练 tensor 为一个"层"。Phase 1 约 15 个参数，Phase 2 约 25 个参数，比 ViT 的 150+ 层少得多，但按参数粒度可获得足够的细粒度衰减。

### 18.6 超参建议

| 参数 | 推荐值 | 搜索范围 | 说明 |
|---|---|---|---|
| iota_1 (max rollback) | 5e-3 | {1e-3, 5e-3, 1e-2} | 下游任务与上游高度相关 → 中等 |
| iota_2 (min rollback) | 0 | 固定 | 深层无约束 |
| gamma (decay power) | 2 | {1, 2} | 模型层数少 → gamma=2 让深层快速衰减 |
| weight_decay | 0.01 或 0.001 | - | 使用 OLOR 后可降至 0.001 |

Phase 间渐进策略: Phase 1 用 iota_1=1e-2（保守），Phase 2 用 iota_1=5e-3（适配）。

### 18.7 集成策略与实验矩阵

OLOR 代码修改**向后兼容**，不影响已提交的 baseline pipeline。OLOR 实验作为独立 sbatch 任务输出到独立 results 目录。OLOR 仅改变优化器，**复用 baseline 产生的 cache / teacher_pool / mosaic_weights**。

| 实验 | 配置 | results 目录 | 依赖 |
|---|---|---|---|
| Phase 1 Baseline | AdamW | `results/phase1_g_revised/` | Phase 0 |
| Phase 1 + OLOR | AdamW-OLOR | `results/phase1_g_revised_olor/` | Phase 0 |
| Phase 2 Baseline | AdamW | `results/phase2_replay_sft/` | teacher_pool |
| Phase 2 + OLOR | AdamW-OLOR | `results/phase2_replay_sft_olor/` | teacher_pool |
| Phase 2 + MOSAIC | AdamW + MOSAIC | `results/phase2_mosaic/` | mosaic_weights.pt |
| Phase 2 + MOSAIC + OLOR | AdamW-OLOR + MOSAIC | `results/phase2_mosaic_olor/` | mosaic_weights.pt |

评估指标: train_loss 曲线、val ADE/FDE、子指标 (nc/dac/ttc/c/pdms)。

### 18.8 执行进度

| 步骤 | 状态 | 说明 |
|---|---|---|
| AdamW-OLOR 优化器 | ✅ 完成 | `posttrain/optimizers/adamw_olor.py`，import + 2-step 训练测试通过 |
| Phase 1 脚本修改 | ✅ 完成 | `--use_olor` flag, pretrained/new 参数组分离 |
| Phase 2 脚本修改 | ✅ 完成 | 同上 + bev_surrogate 处理 |
| MOSAIC pilot 修改 | ✅ 完成 | `run_pilots()` 可选 OLOR |
| sbatch 脚本 | ✅ 完成 | 3 个新 sbatch 文件 |
| Phase 1 + OLOR 训练 | 🔄 Job 99657 PENDING | 等 GPU 资源 |
| Phase 2 + OLOR 训练 | ⏳ 阻塞 | 等 teacher_pool 完整重建 |
| Phase 2 + MOSAIC + OLOR | ⏳ 阻塞 | 等 mosaic_weights.pt |

### 18.9 OLOR + MOSAIC 协同

MOSAIC 优化"用什么数据训练"（域间数据混合比例），OLOR 优化"如何保留预训练知识"（权重更新方向）——两者正交互补。在 `pilot_runner.py` 中使用 OLOR 可以让 scaling law 拟合更稳定（可选，非必需）。

### 18.10 创新扩展方向（后续）

**Safety-Aware Dynamic Rollback**: 根据帧的碰撞风险动态调整回滚强度——高风险帧减弱回滚（学新的防御行为），安全帧增强回滚（保留通用驾驶能力）。这需要在 loss backward 后、optimizer step 前动态调整 `back_level`，属于 OLOR 在自动驾驶安全领域的原创扩展。

## 19. 数据集扩展 Re-pipeline 进度（2026-05-08）

数据集从 ~7k 扩展至 ~11k episodes（150 → 372 unique scenes），需完整重跑 Phase 0/1/2/BEV pipeline。详细计划见 `.cursor/plans/dataset_expansion_re-pipeline_0266ee56.plan.md`。

### 19.1 扩展数据概况

| 指标 | 扩展前 | 扩展后 |
|---|---|---|
| Total episodes | ~7,016 | **11,001** (+57%) |
| Unique scenes | 150 | **372** (+148%) |
| uniad / vad / ltf | ~2,340 各 | 3,669 / 3,661 / 3,671 |
| Workdir baseline configs | 151 scenes | **151 (不变)** |
| 无 config 的新 scenes | ~0 | **222** |

**关键约束**: 222 个无 workdir config 的新 scene 无法进行 EgoSafetyShield replay（需要 scenario YAML 启动仿真），但这些 scene 仍有完整的 disk teacher（adversarial_survival, cross_model_best, disk_recover_success）。Pipeline 不会崩溃，仅 ego_shield 覆盖率降级。

### 19.2 代码修复（6 项，✅ 全部完成）

| Fix | 文件 | 说明 |
|---|---|---|
| 1. logreplay 跳过 | `scripts/phase0_a/audit.py` | `_logreplay_` 子串检查 |
| 2. sanity check 白名单 | `scripts/phase0_sanity_check.py` | 精确相等 → superset 检查 |
| 3. teacher 优先级 | `posttrain/replay_sft_A/teacher_pool.py` | ego_shield 移至最后写入（最高优先级） |
| 4. scenario key regex | `posttrain/replay_sft_A/teacher_pool.py` | 扩展 regex 支持 aggressive/extreme |
| 5. ego_box None 守卫 | `posttrain/data/cache_builder.py` | `np.stack` 前过滤 None |
| 6. sbatch 脚本更新 | `sbatch/*.sh` | 时间限制、episode 计数注释 |

### 19.3 Phase 0 Re-pipeline（✅ 全部完成）

| 步骤 | 状态 | Job | 结果 |
|---|---|---|---|
| 0-A Audit | ✅ 完成 | Job 99454 | 10,983 scanned, 10,973 passed, 10 failed (empty dirs) |
| 0-B Cache | ✅ 完成 | Job 99491 | 10,957 episodes cached, 0 errors |
| 0-C Split | ✅ 完成 | 手动 | 372 scenes → 223 train / 74 val / 75 test (seed=42) |
| 0-Sanity | ✅ 完成 | 手动 | 10/10 PASS |

### 19.4 Phase 1 Re-run（✅ baseline 完成，OLOR 等待中）

| 步骤 | 状态 | Job | 说明 |
|---|---|---|---|
| Phase 1 Train (baseline) | ✅ 完成 | Job 99612 (node07, 56s) | 1 epoch, loss 0.338→0.180, checkpoint: `results/phase1_g_revised/checkpoint.pth` |
| Phase 1 Eval | ⏳ 待提交 | - | `sbatch/phase1_eval.sh`，依赖 99612 checkpoint（已就绪） |
| Phase 1 Train + OLOR | 🔄 | Job 99657 PD(Priority) | OLOR 变体，等 GPU 资源 |

**Phase 1 Train (Job 99612) 结果**:
- 数据: 2163 episodes, 32941 frames, sources: idm_replay 15869, disk_recover 16678, hybrid 394
- 模型: 从 UniAD checkpoint 迁移 5/15 params (navi_embed + reg_branch)
- 训练: 1 epoch (257 steps), loss 0.338→0.180, avg_loss=0.180
- 产出: `results/phase1_g_revised/checkpoint.pth` + `train_log.csv`

**collate_fn 修复内容**: `weighted_sft.py` 和 `finetune_A.py` 的 `collate_fn` 增加 `isinstance` 检查，对 `int`/`float` 类型值使用 `torch.tensor()` 包装而非直接 `torch.stack`。

### 19.5 Phase 2 Re-run（🔄 部分进行中）

| 步骤 | 状态 | Job | 说明 |
|---|---|---|---|
| Disk teacher 提取 | ✅ 完成 | CPU 手动 | replay_expert.py --disk_only |
| Pilot replay | ✅ 完成 | Job 99550 | 10/10 success, 0 failures, 919s |
| Full replay | 🔄 运行中 | Job 99615 R (node10) | 223 scenes × 2 adv_levels = 446 rollouts, [11/446] (~2.5%), 每 rollout ~1.5min, 预计还需 ~10-11h |
| Build teacher pool | ⏳ 阻塞 | - | 等 full replay 完成 |
| Phase 2 Train (baseline) | ⏳ 阻塞 | - | 等 teacher pool 重建 |
| Phase 2 Train + OLOR | ⏳ 阻塞 | - | 等 teacher pool 重建，提交 `sbatch/phase2_train_olor.sh` |
| MOSAIC pipeline | ⏳ 阻塞 | - | 等 teacher pool 重建 |
| MOSAIC + OLOR | ⏳ 阻塞 | - | 等 mosaic_weights.pt |

### 19.6 BEV 提取 Re-run（🔄 进行中）

| 步骤 | 状态 | Job | 说明 |
|---|---|---|---|
| BEV Extract Val | ✅ 完成 | Job 99549 (node10) | 738 episodes，318 extracted, 420 skipped (missing video), 2493 sidecar files |
| BEV Extract Train | 🔄 运行中 | Job 99548 (node12) | 2163 episodes，[1744]/2163 done (~80.6%)，已运行 ~6.5h，预计还需 ~1-2h |
| BEV Verify + Merge | ⏳ 阻塞 | - | 等 Train 提取完成 |

**注**: 420 个 val episodes 跳过是因为对应的 `{scenario}/uniad/video.mp4` 不存在（vad/ltf episodes 无 uniad 视频）。这是预期行为——BEV 提取仅针对 uniad AD 模型的 episodes。

### 19.7 SLURM 队列快照（2026-05-08 22:44 CST）

| Job ID | 名称 | 状态 | 时间 | 节点 | 说明 |
|---|---|---|---|---|---|
| 99548 | bev_ext_ (train) | R | ~6.5h | node12 | BEV 提取 train split，[1744]/2163 (~80.6%) |
| 99612 | p1_g_rev | ✅ COMPLETED | 56s | node07 | Phase 1 baseline, exit 0, loss=0.180 |
| 99615 | p2_repla (full) | R | ~17min | node10 | Phase 2 full replay, [11/446] (~2.5%) |
| 99657 | p1_olor | PD | - | (Priority) | Phase 1 + OLOR 训练 |

### 19.8 任务依赖图

```
Phase 0 (✅ 完成) ──→ Phase 1 baseline (✅ Job 99612)
                  │         → Phase 1 Eval (⏳ 待提交)
                  ├──→ Phase 1 + OLOR (🔄 Job 99657 PD)
                  ├──→ Disk Teachers (✅) → Pilot Replay (✅)
                  │         → Full Replay (🔄 Job 99615 R, 11/446)
                  │              → Build Pool (⏳)
                  │                  → Phase 2 baseline (⏳)
                  │                  → Phase 2 + OLOR (⏳)
                  │                  → MOSAIC pipeline (⏳)
                  │                      → MOSAIC train (⏳)
                  │                      → MOSAIC + OLOR (⏳)
                  └──→ BEV Val (✅ Job 99549) ──→ BEV Verify+Merge (⏳)
                  └──→ BEV Train (🔄 Job 99548 ~81%) ──↗
```
